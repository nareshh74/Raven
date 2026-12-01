//! Marker-bounded, idempotent, atomic-write sync helper for external harnesses.

use crate::router::load_release_manifest;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const MARKER_BEGIN: &str = "<!-- BEGIN RAVEN-SKILLPACK-MANAGED -->";
pub const MARKER_END: &str = "<!-- END RAVEN-SKILLPACK-MANAGED -->";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncAction {
    pub target: String,
    pub path: String,
    pub kind: String,
    pub status: String,
    pub bytes_before: usize,
    pub bytes_after: usize,
    pub applied: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncReport {
    pub release_pack_digest: String,
    pub dry_run: bool,
    pub home_dir: String,
    pub actions: Vec<SyncAction>,
}

pub fn default_home_dir() -> PathBuf {
    if let Ok(p) = std::env::var("USERPROFILE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(p) = std::env::var("HOME") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from(".")
}

pub fn default_skillpack_dir() -> PathBuf {
    default_home_dir().join(".raven").join("skillpack")
}

#[cfg(windows)]
fn replace_file_atomic(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }

    let src_w: Vec<u16> = tmp
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let dst_w: Vec<u16> = dest
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let ok = unsafe {
        MoveFileExW(
            src_w.as_ptr(),
            dst_w.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn replace_file_atomic(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    fs::rename(tmp, dest)
}

pub fn atomic_write_string(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent dir {}", parent.display()))?;
        }
    }
    let tmp = path.with_extension(format!(
        "tmp.{}",
        uuid::Uuid::new_v4().simple()
    ));
    let write_res: Result<()> = (|| {
        let mut f = File::create(&tmp)
            .with_context(|| format!("creating temp file {}", tmp.display()))?;
        f.write_all(content.as_bytes())
            .with_context(|| format!("writing temp file {}", tmp.display()))?;
        f.sync_all()
            .with_context(|| format!("syncing temp file {}", tmp.display()))?;
        drop(f);
        replace_file_atomic(&tmp, path)
            .with_context(|| format!("replacing {} -> {}", tmp.display(), path.display()))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

pub fn upsert_managed_block(
    existing: &str,
    block_body: &str,
    pack_digest: &str,
) -> Result<String> {
    let managed = format!(
        "{}\n<!-- raven-skillpack-digest: {} -->\n{}\n{}",
        MARKER_BEGIN,
        pack_digest,
        block_body.trim_end(),
        MARKER_END
    );
    match (existing.find(MARKER_BEGIN), existing.find(MARKER_END)) {
        (Some(start), Some(end_idx)) => {
            if end_idx < start {
                bail!("corrupted raven-skillpack markers: END marker precedes BEGIN marker");
            }
            let after_end = end_idx + MARKER_END.len();
            let mut out = String::with_capacity(existing.len() + managed.len());
            out.push_str(&existing[..start]);
            out.push_str(&managed);
            out.push_str(&existing[after_end..]);
            Ok(out)
        }
        (Some(_), None) => {
            bail!("corrupted raven-skillpack markers: BEGIN marker found without matching END marker")
        }
        (None, Some(_)) => {
            bail!("corrupted raven-skillpack markers: END marker found without matching BEGIN marker")
        }
        (None, None) => {
            if existing.trim().is_empty() {
                Ok(format!("{}\n", managed))
            } else if existing.ends_with('\n') {
                Ok(format!("{}\n{}\n", existing, managed))
            } else {
                Ok(format!("{}\n\n{}\n", existing, managed))
            }
        }
    }
}

fn render_markdown_target(
    target: &str,
    path: &Path,
    block_body: &str,
    pack_digest: &str,
    apply: bool,
) -> Result<SyncAction> {
    let existing = if path.exists() {
        fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
    } else {
        String::new()
    };
    let next = upsert_managed_block(&existing, block_body, pack_digest)
        .with_context(|| format!("updating managed block in {}", path.display()))?;
    let unchanged = existing == next;
    let status = if unchanged {
        "unchanged".to_string()
    } else if apply {
        atomic_write_string(path, &next)?;
        "updated".to_string()
    } else {
        "would_update".to_string()
    };
    Ok(SyncAction {
        target: target.to_string(),
        path: path.to_string_lossy().to_string(),
        kind: "markdown_block".to_string(),
        status,
        bytes_before: existing.len(),
        bytes_after: next.len(),
        applied: apply && !unchanged,
    })
}

fn quote_binary(binary: &str) -> String {
    let trimmed = binary.trim().trim_matches('"');
    format!("\"{}\"", trimmed)
}

fn format_hook_command(
    harness: &str,
    event: &str,
    binary: &str,
    rel_str: &str,
    db_str: &str,
    powershell_prefix: bool,
) -> String {
    let quoted_bin = quote_binary(binary);
    if powershell_prefix {
        format!(
            "& {} hook {} {} --release \"{}\" --db \"{}\"",
            quoted_bin, harness, event, rel_str, db_str
        )
    } else {
        format!(
            "{} hook {} {} --release \"{}\" --db \"{}\"",
            quoted_bin, harness, event, rel_str, db_str
        )
    }
}

fn render_copilot_hooks_json(
    path: &Path,
    binary: &str,
    release_dir: &Path,
    db_path: &Path,
    pack_digest: &str,
    apply: bool,
) -> Result<SyncAction> {
    let existing = if path.exists() {
        fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
    } else {
        String::new()
    };
    let rel_str = release_dir.to_string_lossy();
    let db_str = db_path.to_string_lossy();
    let make_entry = |ev: &str| {
        let bash_cmd = format_hook_command("copilot", ev, binary, &rel_str, &db_str, false);
        let ps_cmd = format_hook_command("copilot", ev, binary, &rel_str, &db_str, true);
        json!({
            "type": "command",
            "bash": bash_cmd,
            "powershell": ps_cmd,
            "command": bash_cmd
        })
    };
    let doc = json!({
        "version": 1,
        "managedBy": "raven-skillpack",
        "packDigest": pack_digest,
        "hooks": {
            "sessionStart": [make_entry("sessionStart")],
            "userPromptSubmitted": [make_entry("userPromptSubmitted")],
            "preToolUse": [make_entry("preToolUse")],
            "PreCompact": [make_entry("PreCompact")]
        }
    });
    let next = format!("{}\n", serde_json::to_string_pretty(&doc)?);
    let unchanged = existing == next;
    let status = if unchanged {
        "unchanged".to_string()
    } else if apply {
        atomic_write_string(path, &next)?;
        "updated".to_string()
    } else {
        "would_update".to_string()
    };
    Ok(SyncAction {
        target: "copilot-hooks".to_string(),
        path: path.to_string_lossy().to_string(),
        kind: "hook_config".to_string(),
        status,
        bytes_before: existing.len(),
        bytes_after: next.len(),
        applied: apply && !unchanged,
    })
}

fn upsert_claude_style_hooks_json(
    target: &str,
    harness: &str,
    path: &Path,
    binary: &str,
    release_dir: &Path,
    db_path: &Path,
    events: &[&str],
    apply: bool,
) -> Result<SyncAction> {
    let existing = if path.exists() {
        fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
    } else {
        String::new()
    };
    let mut root: Value = if existing.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(&existing)
            .with_context(|| format!("parsing existing JSON {}", path.display()))?
    };
    if !root.is_object() {
        bail!("expected JSON object root in {}", path.display());
    }
    let hooks_obj = root
        .as_object_mut()
        .unwrap()
        .entry("hooks")
        .or_insert_with(|| json!({}));
    if !hooks_obj.is_object() {
        bail!("expected JSON object for 'hooks' in {}", path.display());
    }

    let rel_str = release_dir.to_string_lossy();
    let db_str = db_path.to_string_lossy();
    let use_ps_prefix = cfg!(windows) && harness == "dsh";

    for ev in events {
        let cmd = format_hook_command(harness, ev, binary, &rel_str, &db_str, use_ps_prefix);
        let matcher_val = if *ev == "SessionStart" { "compact" } else { "" };
        let event_needle = format!("hook {} {}", harness, ev);
        let arr = hooks_obj
            .as_object_mut()
            .unwrap()
            .entry((*ev).to_string())
            .or_insert_with(|| json!([]));
        if !arr.is_array() {
            bail!(
                "expected JSON array for 'hooks.{}' in {}",
                ev,
                path.display()
            );
        }
        let entries = arr.as_array_mut().unwrap();
        let mut updated_existing = false;
        for entry in entries.iter_mut() {
            let mut matched_entry = false;
            if let Some(inner_hooks) = entry.get_mut("hooks").and_then(|v| v.as_array_mut()) {
                for h in inner_hooks.iter_mut() {
                    if let Some(c) = h.get("command").and_then(|v| v.as_str()) {
                        if c.contains(&event_needle) || c.contains("raven-skillpack") {
                            h["command"] = json!(cmd);
                            matched_entry = true;
                            updated_existing = true;
                        }
                    }
                }
            }
            if matched_entry {
                if let Some(obj) = entry.as_object_mut() {
                    obj.insert("matcher".to_string(), json!(matcher_val));
                }
            }
        }
        if !updated_existing {
            entries.push(json!({
                "matcher": matcher_val,
                "hooks": [{
                    "type": "command",
                    "command": cmd
                }]
            }));
        }
    }

    let next = format!("{}\n", serde_json::to_string_pretty(&root)?);
    let unchanged = existing == next;
    let status = if unchanged {
        "unchanged".to_string()
    } else if apply {
        atomic_write_string(path, &next)?;
        "updated".to_string()
    } else {
        "would_update".to_string()
    };
    Ok(SyncAction {
        target: target.to_string(),
        path: path.to_string_lossy().to_string(),
        kind: "hook_config".to_string(),
        status,
        bytes_before: existing.len(),
        bytes_after: next.len(),
        applied: apply && !unchanged,
    })
}

pub fn run_sync(
    release_dir: &Path,
    home_dir: &Path,
    db_path: &Path,
    binary_cmd: &str,
    targets: &[String],
    apply: bool,
) -> Result<SyncReport> {
    let rel = load_release_manifest(release_dir)?;
    let coding_block = fs::read_to_string(release_dir.join("startup_coding.md"))
        .context("reading startup_coding.md from release")?;
    let univ_block = fs::read_to_string(release_dir.join("startup_universal.md"))
        .context("reading startup_universal.md from release")?;

    let all_targets = ["claude", "codex", "copilot", "dsh", "hermes"];
    let selected: Vec<String> = if targets.is_empty() {
        all_targets.iter().map(|s| s.to_string()).collect()
    } else {
        targets.iter().map(|s| s.trim().to_lowercase()).collect()
    };

    let mut actions = Vec::new();
    for t in &selected {
        match t.as_str() {
            "claude" => {
                actions.push(render_markdown_target(
                    "claude-md",
                    &home_dir.join(".claude").join("CLAUDE.md"),
                    &coding_block,
                    &rel.pack_digest,
                    apply,
                )?);
                actions.push(upsert_claude_style_hooks_json(
                    "claude-hooks",
                    "claude",
                    &home_dir.join(".claude").join("settings.json"),
                    binary_cmd,
                    release_dir,
                    db_path,
                    &["SessionStart", "UserPromptSubmit", "PreCompact", "PreToolUse"],
                    apply,
                )?);
            }
            "codex" => {
                actions.push(render_markdown_target(
                    "codex-agents",
                    &home_dir.join(".codex").join("AGENTS.md"),
                    &coding_block,
                    &rel.pack_digest,
                    apply,
                )?);
                actions.push(upsert_claude_style_hooks_json(
                    "codex-hooks",
                    "codex",
                    &home_dir.join(".codex").join("hooks.json"),
                    binary_cmd,
                    release_dir,
                    db_path,
                    &["SessionStart", "UserPromptSubmit", "PreToolUse"],
                    apply,
                )?);
            }
            "copilot" => {
                actions.push(render_markdown_target(
                    "copilot-instructions",
                    &home_dir.join(".copilot").join("copilot-instructions.md"),
                    &coding_block,
                    &rel.pack_digest,
                    apply,
                )?);
                actions.push(render_copilot_hooks_json(
                    &home_dir
                        .join(".copilot")
                        .join("hooks")
                        .join("raven-skillpack.json"),
                    binary_cmd,
                    release_dir,
                    db_path,
                    &rel.pack_digest,
                    apply,
                )?);
            }
            "dsh" => {
                actions.push(render_markdown_target(
                    "dsh-agents",
                    &home_dir.join(".dsh").join("AGENTS.md"),
                    &coding_block,
                    &rel.pack_digest,
                    apply,
                )?);
                actions.push(upsert_claude_style_hooks_json(
                    "dsh-hooks",
                    "dsh",
                    &home_dir.join(".dsh").join("raven-skillpack-hooks.json"),
                    binary_cmd,
                    release_dir,
                    db_path,
                    &["SessionStart", "UserPromptSubmit", "PreCompact", "PreToolUse"],
                    apply,
                )?);
            }
            "hermes" => {
                actions.push(render_markdown_target(
                    "hermes-soul",
                    &home_dir.join(".hermes").join("SOUL.md"),
                    &univ_block,
                    &rel.pack_digest,
                    apply,
                )?);
            }
            other => {
                actions.push(SyncAction {
                    target: other.to_string(),
                    path: String::new(),
                    kind: "unknown".to_string(),
                    status: "skipped_unknown_target".to_string(),
                    bytes_before: 0,
                    bytes_after: 0,
                    applied: false,
                });
            }
        }
    }

    Ok(SyncReport {
        release_pack_digest: rel.pack_digest,
        dry_run: !apply,
        home_dir: home_dir.to_string_lossy().to_string(),
        actions,
    })
}
