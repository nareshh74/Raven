//! Marker-bounded, idempotent, atomic-write sync helper for external harnesses.

use crate::install::{hook_entries, owned_command, patch_json, write_backed_up, InstallEntry};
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
        write_backed_up(path, &next)?;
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
    extra_dirs: &[String],
) -> String {
    let trimmed_bin = binary.trim().trim_matches('"');
    let quoted_bin = quote_binary(binary);
    let mut command = if powershell_prefix {
        format!(
            "& {} hook {} {} --release \"{}\" --db \"{}\"",
            quoted_bin, harness, event, rel_str, db_str
        )
    } else if cfg!(windows) && harness == "codex" {
        // Codex invokes Windows hooks via PowerShell (-NoProfile -Command) or cmd /C;
        // a leading quoted path is a PowerShell ParserError.
        if trimmed_bin.chars().any(char::is_whitespace) {
            format!(
                "cmd /d /c call {} hook {} {} --release \"{}\" --db \"{}\"",
                quoted_bin, harness, event, rel_str, db_str
            )
        } else {
            format!(
                "{} hook {} {} --release \"{}\" --db \"{}\"",
                trimmed_bin, harness, event, rel_str, db_str
            )
        }
    } else {
        format!(
            "{} hook {} {} --release \"{}\" --db \"{}\"",
            quoted_bin, harness, event, rel_str, db_str
        )
    };
    for dir in extra_dirs {
        command.push_str(&format!(" --extra-dir \"{}\"", dir.replace('"', "\\\"")));
    }
    command
}

fn render_copilot_hooks_json(
    path: &Path,
    binary: &str,
    release_dir: &Path,
    db_path: &Path,
    pack_digest: &str,
    apply: bool,
    extra_dirs: &[String],
) -> Result<SyncAction> {
    let existing = if path.exists() {
        fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
    } else {
        String::new()
    };
    let rel_str = release_dir.to_string_lossy();
    let db_str = db_path.to_string_lossy();
    let make_entry = |ev: &str| {
        let bash_cmd =
            format_hook_command("copilot", ev, binary, &rel_str, &db_str, false, extra_dirs);
        let ps_cmd =
            format_hook_command("copilot", ev, binary, &rel_str, &db_str, true, extra_dirs);
        json!({
            "type": "command",
            "bash": bash_cmd,
            "powershell": ps_cmd,
            "command": bash_cmd,
            "timeoutSec": 5
        })
    };
    let mut doc = if existing.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str::<Value>(&existing)?
    };
    if !doc.is_object() {
        bail!("Copilot hook config must be an object");
    }
    if doc
        .get("managedBy")
        .and_then(Value::as_str)
        .is_some_and(|s| s != "raven-skillpack")
    {
        bail!("refusing to overwrite an unowned Copilot hook file");
    }
    if doc.get("hooks").is_some_and(|h| !h.is_object()) {
        bail!("invalid Copilot hooks");
    }
    let desired = json!({
        "version": 1,
        "managedBy": "raven-skillpack",
        "packDigest": pack_digest,
        "hooks": {
            "sessionStart": [make_entry("sessionStart")],
            "userPromptSubmitted": [make_entry("userPromptSubmitted")],
            "preToolUse": [make_entry("preToolUse")],
            "postToolUse": [make_entry("postToolUse")],
            "preCompact": [make_entry("preCompact")]
        }
    });
    for (key, value) in desired.as_object().unwrap() {
        if key != "hooks" {
            doc[key] = value.clone();
        }
    }
    if doc.get("hooks").is_none() {
        doc["hooks"] = json!({});
    }
    if let Some(old) = doc["hooks"]
        .get_mut("PreCompact")
        .and_then(Value::as_array_mut)
    {
        old.retain(|entry| {
            !["command", "powershell", "bash"].iter().any(|k| {
                entry
                    .get(*k)
                    .and_then(Value::as_str)
                    .is_some_and(owned_command)
            })
        });
        if old.is_empty() {
            doc["hooks"].as_object_mut().unwrap().remove("PreCompact");
        }
    }
    for (event, desired_entries) in desired["hooks"].as_object().unwrap() {
        let arr = doc["hooks"]
            .as_object_mut()
            .unwrap()
            .entry(event.clone())
            .or_insert(json!([]))
            .as_array_mut()
            .context("Copilot hook event must be an array")?;
        if let Some(index) = arr.iter().position(|entry| {
            ["command", "powershell", "bash"].iter().any(|k| {
                entry
                    .get(*k)
                    .and_then(Value::as_str)
                    .is_some_and(owned_command)
            })
        }) {
            arr[index] = desired_entries[0].clone();
        } else {
            arr.push(desired_entries[0].clone());
        }
    }
    let next = if existing.trim().is_empty() {
        format!("{}\n", serde_json::to_string_pretty(&doc)?)
    } else {
        patch_json(&existing, &doc)?
    };
    let unchanged = existing == next;
    let status = if unchanged {
        "unchanged".to_string()
    } else if apply {
        write_backed_up(path, &next)?;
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
    extra_dirs: &[String],
) -> Result<(SyncAction, Value)> {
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
        let cmd = format_hook_command(
            harness,
            ev,
            binary,
            &rel_str,
            &db_str,
            use_ps_prefix,
            extra_dirs,
        );
        let matcher_val = if *ev == "SessionStart" { "compact" } else { "" };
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
            let shared = entry
                .get("hooks")
                .and_then(Value::as_array)
                .is_some_and(|hooks| {
                    hooks.iter().any(|h| {
                        !h.get("command")
                            .and_then(Value::as_str)
                            .is_some_and(owned_command)
                    })
                });
            if let Some(inner_hooks) = entry.get_mut("hooks").and_then(|v| v.as_array_mut()) {
                for h in inner_hooks.iter_mut() {
                    if let Some(c) = h.get("command").and_then(|v| v.as_str()) {
                        if owned_command(c) {
                            h["command"] = json!(cmd);
                            h["timeout"] = json!(5);
                            if harness == "codex" {
                                h["async"] = json!(false);
                            }
                            h.as_object_mut().unwrap().remove("commandWindows");
                            matched_entry = true;
                            updated_existing = true;
                        }
                    }
                }
            }
            if matched_entry && !shared {
                if let Some(obj) = entry.as_object_mut() {
                    if *ev == "UserPromptSubmit" {
                        obj.remove("matcher");
                    } else {
                        obj.insert("matcher".to_string(), json!(matcher_val));
                    }
                }
            }
        }
        if !updated_existing {
            let mut group = json!({
                "hooks": [{
                    "type": "command",
                    "command": cmd,
                    "timeout": 5
                }]
            });
            if harness == "codex" {
                group["hooks"][0]["async"] = json!(false);
            }
            if *ev != "UserPromptSubmit" {
                group["matcher"] = json!(matcher_val);
            }
            entries.push(group);
        }
    }

    let next = if existing.trim().is_empty() {
        format!("{}\n", serde_json::to_string_pretty(&root)?)
    } else {
        patch_json(&existing, &root)?
    };
    let unchanged = existing == next;
    let status = if unchanged {
        "unchanged".to_string()
    } else if apply {
        write_backed_up(path, &next)?;
        "updated".to_string()
    } else {
        "would_update".to_string()
    };
    Ok((
        SyncAction {
            target: target.to_string(),
            path: path.to_string_lossy().to_string(),
            kind: "hook_config".to_string(),
            status,
            bytes_before: existing.len(),
            bytes_after: next.len(),
            applied: apply && !unchanged,
        },
        root,
    ))
}

pub fn run_sync(
    release_dir: &Path,
    home_dir: &Path,
    db_path: &Path,
    binary_cmd: &str,
    targets: &[String],
    apply: bool,
) -> Result<SyncReport> {
    run_sync_with_options(
        release_dir,
        home_dir,
        db_path,
        binary_cmd,
        targets,
        apply,
        false,
        &[],
    )
}

pub fn run_sync_with_options(
    release_dir: &Path,
    home_dir: &Path,
    db_path: &Path,
    binary_cmd: &str,
    targets: &[String],
    apply: bool,
    trust_codex: bool,
    extra_dirs: &[String],
) -> Result<SyncReport> {
    let workspace = std::env::current_dir()?;
    let normalized_dirs: Vec<String> = extra_dirs
        .iter()
        .map(|dir| {
            let path = PathBuf::from(dir);
            if path.is_absolute() {
                path
            } else {
                workspace.join(path)
            }
            .to_string_lossy()
            .into()
        })
        .collect();
    let extra_dirs = normalized_dirs.as_slice();
    for argument in std::iter::once(binary_cmd.trim_matches('"').to_string())
        .chain([
            release_dir.to_string_lossy().into_owned(),
            db_path.to_string_lossy().into_owned(),
        ])
        .chain(extra_dirs.iter().cloned())
    {
        if argument
            .chars()
            .any(|c| matches!(c, '"' | '\r' | '\n' | '\0' | '$' | '%' | '`'))
        {
            bail!("hook command paths must not contain shell expansion or quote characters");
        }
    }
    let _writer = if apply {
        Some(crate::catalog::WriterLock::acquire(db_path)?)
    } else {
        None
    };
    if apply {
        // Validate every target before the first installation write.
        run_sync_with_options(
            release_dir,
            home_dir,
            db_path,
            binary_cmd,
            targets,
            false,
            trust_codex,
            extra_dirs,
        )?;
    }
    let resolved = crate::builder::resolve_release_dir(release_dir)?;
    let release_dir = resolved.as_path();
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

    let install_path = db_path
        .parent()
        .context("db path needs a parent")?
        .join("install_manifest.json");
    let mut ownership: Vec<InstallEntry> = if install_path.exists() {
        serde_json::from_str(&fs::read_to_string(&install_path)?)?
    } else {
        Vec::new()
    };
    for entry in &ownership {
        if !selected.contains(&entry.harness) {
            continue;
        }
        let path = Path::new(&entry.target_path);
        if !path.exists() {
            bail!(
                "owned hook drift at {} {}: tracked file is missing on disk; refusing to repair",
                path.display(),
                entry.entry_locator
            );
        }
        let content = fs::read_to_string(path)?;
        let actual = if entry.harness == "hermes" {
            crate::hermes_yaml::owned_entries(path, &content)?
        } else {
            let doc: Value = serde_json::from_str(&content)?;
            hook_entries(&entry.harness, path, &doc)?
        };
        if !actual.iter().any(|a| {
            a.entry_locator.split(':').next() == entry.entry_locator.split(':').next()
                && a.last_written_sha256 == entry.last_written_sha256
        }) {
            bail!(
                "owned hook drift at {} {}; refusing to repair",
                path.display(),
                entry.entry_locator
            );
        }
    }
    if apply {
        let roots =
            crate::catalog::default_roots(home_dir, &std::env::current_dir()?, "", extra_dirs);
        crate::catalog::reindex_locked(db_path, &roots)?;
    }
    let stable_release = if apply {
        crate::builder::update_current_pointer(release_dir)?
    } else {
        release_dir
            .parent()
            .context("release needs a parent")?
            .join("current")
    };
    let hook_release = stable_release.as_path();
    let mut actions = Vec::new();
    let mut planned_codex_hooks: Option<Value> = None;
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
                actions.push(
                    upsert_claude_style_hooks_json(
                        "claude-hooks",
                        "claude",
                        &home_dir.join(".claude").join("settings.json"),
                        binary_cmd,
                        hook_release,
                        db_path,
                        &[
                            "SessionStart",
                            "UserPromptSubmit",
                            "PreCompact",
                            "PreToolUse",
                            "PostToolUse",
                        ],
                        apply,
                        extra_dirs,
                    )?
                    .0,
                );
            }
            "codex" => {
                actions.push(render_markdown_target(
                    "codex-agents",
                    &home_dir.join(".codex").join("AGENTS.md"),
                    &coding_block,
                    &rel.pack_digest,
                    apply,
                )?);
                let (action, hooks_doc) = upsert_claude_style_hooks_json(
                    "codex-hooks",
                    "codex",
                    &home_dir.join(".codex").join("hooks.json"),
                    binary_cmd,
                    hook_release,
                    db_path,
                    &[
                        "SessionStart",
                        "UserPromptSubmit",
                        "PreToolUse",
                        "PostToolUse",
                    ],
                    apply,
                    extra_dirs,
                )?;
                planned_codex_hooks = Some(hooks_doc);
                actions.push(action);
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
                    hook_release,
                    db_path,
                    &rel.pack_digest,
                    apply,
                    extra_dirs,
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
                actions.push(
                    upsert_claude_style_hooks_json(
                        "dsh-hooks",
                        "dsh",
                        &home_dir.join(".dsh").join("raven-skillpack-hooks.json"),
                        binary_cmd,
                        hook_release,
                        db_path,
                        &[
                            "SessionStart",
                            "UserPromptSubmit",
                            "PreCompact",
                            "PreToolUse",
                            "PostToolUse",
                        ],
                        apply,
                        extra_dirs,
                    )?
                    .0,
                );
            }
            "hermes" => {
                actions.push(render_markdown_target(
                    "hermes-soul",
                    &home_dir.join(".hermes").join("SOUL.md"),
                    &univ_block,
                    &rel.pack_digest,
                    apply,
                )?);
                let path = home_dir.join(".hermes").join("config.yaml");
                let existing = if path.exists() {
                    fs::read_to_string(&path)?
                } else {
                    String::new()
                };
                let commands = [
                    "pre_llm_call",
                    "pre_tool_call",
                    "post_tool_call",
                    "post_compaction",
                ]
                .iter()
                .map(|event| {
                    (
                        (*event).to_string(),
                        format_hook_command(
                            "hermes",
                            event,
                            binary_cmd,
                            &hook_release.to_string_lossy(),
                            &db_path.to_string_lossy(),
                            false,
                            extra_dirs,
                        ),
                    )
                })
                .collect();
                let next = crate::hermes_yaml::patch(&existing, &commands)?;
                let changed = next != existing;
                if apply && changed {
                    write_backed_up(&path, &next)?;
                }
                actions.push(SyncAction {
                    target: "hermes-hooks".into(),
                    path: path.to_string_lossy().into(),
                    kind: "hook_config".into(),
                    status: if !changed {
                        "unchanged"
                    } else if apply {
                        "updated"
                    } else {
                        "would_update"
                    }
                    .into(),
                    bytes_before: existing.len(),
                    bytes_after: next.len(),
                    applied: apply && changed,
                });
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

    if selected.iter().any(|t| t == "codex") {
        let hooks_path = home_dir.join(".codex").join("hooks.json");
        let config_path = home_dir.join(".codex").join("config.toml");
        let hooks_doc = if let Some(planned) = planned_codex_hooks {
            Some(planned)
        } else if hooks_path.exists() {
            Some(serde_json::from_str(&fs::read_to_string(&hooks_path)?)?)
        } else {
            None
        };
        if let Some(hooks) = hooks_doc {
            let config = if config_path.exists() {
                fs::read_to_string(&config_path)?
            } else {
                String::new()
            };
            let drift = crate::install::codex_trust_drift(&config, &hooks_path, &hooks)?;
            let mut status = if drift.is_empty() {
                "trusted".to_string()
            } else {
                format!("pending: {}", drift.join(", "))
            };
            let mut after = config.len();
            if trust_codex && !drift.is_empty() {
                let (next, _) = crate::install::patch_codex_trust(&config, &hooks_path, &hooks)?;
                after = next.len();
                if apply {
                    write_backed_up(&config_path, &next)?;
                    status = "trusted".into();
                }
            }
            actions.push(SyncAction {
                target: "codex-trust".into(),
                path: config_path.to_string_lossy().into(),
                kind: "trust".into(),
                status,
                bytes_before: config.len(),
                bytes_after: after,
                applied: apply && trust_codex && !drift.is_empty(),
            });
        }
    }
    if apply {
        for (harness, path) in [
            ("claude", home_dir.join(".claude").join("settings.json")),
            ("codex", home_dir.join(".codex").join("hooks.json")),
            (
                "copilot",
                home_dir
                    .join(".copilot")
                    .join("hooks")
                    .join("raven-skillpack.json"),
            ),
            (
                "dsh",
                home_dir.join(".dsh").join("raven-skillpack-hooks.json"),
            ),
        ] {
            if !selected.iter().any(|t| t == harness) {
                continue;
            }
            let doc: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
            ownership.retain(|r| r.harness != harness);
            ownership.extend(hook_entries(harness, &path, &doc)?);
        }
        if selected.iter().any(|t| t == "hermes") {
            let path = home_dir.join(".hermes").join("config.yaml");
            ownership.retain(|r| r.harness != "hermes");
            ownership.extend(crate::hermes_yaml::owned_entries(
                &path,
                &fs::read_to_string(&path)?,
            )?);
        }
        write_backed_up(&install_path, &serde_json::to_string_pretty(&ownership)?)?;
    }
    Ok(SyncReport {
        release_pack_digest: rel.pack_digest,
        dry_run: !apply,
        home_dir: home_dir.to_string_lossy().to_string(),
        actions,
    })
}
