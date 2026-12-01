//! Native 5-harness hook adapter (claude, codex, copilot, dsh, hermes).

use crate::ledger::Ledger;
use crate::router::{load_release_manifest, route_turn};
use crate::types::{ReleaseManifest, RouteRequest};
use anyhow::{bail, Result};
use regex::Regex;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct HookOptions {
    pub profile: String,
    pub live_stage_c: bool,
    pub stage_c_endpoint: Option<String>,
    pub stage_c_timeout_ms: Option<u64>,
    pub extra_dirs: Vec<String>,
}

impl Default for HookOptions {
    fn default() -> Self {
        Self {
            profile: "coding".to_string(),
            live_stage_c: false,
            stage_c_endpoint: None,
            stage_c_timeout_ms: None,
            extra_dirs: Vec::new(),
        }
    }
}

pub fn handle_hook(
    harness: &str,
    event: &str,
    stdin_raw: &str,
    release_dir: &Path,
    db_path: &Path,
    opts: &HookOptions,
) -> Result<Value> {
    let payload: Value = if stdin_raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(stdin_raw).unwrap_or_else(|_| json!({}))
    };

    let h = harness.trim().to_lowercase();
    let ev = event.trim();
    match h.as_str() {
        "claude" | "claude-code" | "claude_code" => {
            handle_claude_family("claude", ev, &payload, release_dir, db_path, opts, false)
        }
        "dsh" => handle_claude_family("dsh", ev, &payload, release_dir, db_path, opts, false),
        "codex" => handle_claude_family("codex", ev, &payload, release_dir, db_path, opts, true),
        "copilot" | "github-copilot" | "github_copilot" => {
            handle_copilot(ev, &payload, release_dir, db_path, opts)
        }
        "hermes" | "hermes-agent" | "hermes_agent" => {
            handle_hermes(ev, &payload, release_dir, db_path, opts)
        }
        other => bail!("unsupported harness '{}'", other),
    }
}

fn extract_str(v: &Value, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(s) = v.get(*k).and_then(|x| x.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn extract_session_id(harness: &str, v: &Value) -> String {
    if let Some(s) = extract_str(v, &["session_id", "sessionId", "thread_id", "conversation_id"]) {
        return s;
    }
    if harness == "codex" {
        if let Ok(env_id) = std::env::var("CODEX_THREAD_ID") {
            let t = env_id.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    format!("{}-default", harness)
}

fn extract_turn_id(v: &Value) -> String {
    extract_str(v, &["prompt_id", "turn_id", "turnId", "request_id"]).unwrap_or_default()
}

fn parse_tool_input(v: Option<&Value>) -> Option<Value> {
    match v? {
        Value::String(s) => {
            if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                Some(parsed)
            } else {
                Some(Value::String(s.clone()))
            }
        }
        other => Some(other.clone()),
    }
}

fn extract_shell_command(tool_input: Option<&Value>) -> String {
    let Some(v) = tool_input else {
        return String::new();
    };
    match v {
        Value::String(s) => s.clone(),
        Value::Object(_) => extract_str(v, &["command", "cmd", "script"]).unwrap_or_default(),
        _ => String::new(),
    }
}

fn strip_quoted_literals(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut escape = false;
    let chars: Vec<char> = s.chars().collect();
    let mut idx = 0;
    while idx < chars.len() {
        let ch = chars[idx];
        if escape {
            escape = false;
            idx += 1;
            continue;
        }
        if ch == '\\' && in_double {
            escape = true;
            idx += 1;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            if in_single {
                out.push_str("__Q__");
            }
            idx += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            if in_double {
                out.push_str("__Q__");
            }
            idx += 1;
            continue;
        }
        if !in_single && !in_double {
            out.push(ch);
        }
        idx += 1;
    }
    out
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let stripped = strip_quoted_literals(cmd);
    let re = shell_seg_re();
    re.split(&stripped)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn shell_seg_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:&&|\|\||[;\r\n|])+").unwrap())
}

fn git_push_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:&\s+)?(?:[\w./:\\-]*[/\\])?git(?:\.exe)?(?:\s+(?:-(?:C|c)\s+\S+|--(?:git-dir|work-tree|namespace|super-prefix)(?:=|\s+)\S+|-[A-Za-z]+|--[a-z-]+(?:=\S+)?))*\s+push(?:\s|$)",
        )
        .unwrap()
    })
}

fn git_worktree_add_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:&\s+)?(?:[\w./:\\-]*[/\\])?git(?:\.exe)?(?:\s+(?:-(?:C|c)\s+\S+|--(?:git-dir|work-tree)(?:=|\s+)\S+|-[A-Za-z]+|--[a-z-]+(?:=\S+)?))*\s+worktree\s+add(?:\s|$)",
        )
        .unwrap()
    })
}

fn gh_pr_create_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:&\s+)?(?:[\w./:\\-]*[/\\])?gh(?:\.exe)?(?:\s+(?:-R\s+\S+|--repo(?:=|\s+)\S+|-[A-Za-z]+|--[a-z-]+(?:=\S+)?))*\s+pr\s+create(?:\s|$)",
        )
        .unwrap()
    })
}

fn gh_pr_merge_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:&\s+)?(?:[\w./:\\-]*[/\\])?gh(?:\.exe)?(?:\s+(?:-R\s+\S+|--repo(?:=|\s+)\S+|-[A-Za-z]+|--[a-z-]+(?:=\S+)?))*\s+pr\s+merge(?:\s|$)",
        )
        .unwrap()
    })
}

fn wt_switch_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:&\s+)?(?:[\w./:\\-]*[/\\])?wt(?:\.exe)?\s+switch(?:\s|$)").unwrap()
    })
}

fn desloppify_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:&\s+)?(?:(?:uv\s+run|npx|python3?(?:\.exe)?\s+-m)\s+)?(?:[\w./:\\-]*[/\\])?desloppify(?:\.exe)?(?:\s|$)",
        )
        .unwrap()
    })
}

fn diagram_export_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?i)\bexport_png\.py(?:["'\s]|$)"#).unwrap())
}

fn extract_prompt(v: &Value) -> String {
    if let Some(s) = extract_str(v, &["prompt", "user_message", "userPrompt", "message"]) {
        return s;
    }
    if let Some(extra) = v.get("extra") {
        if let Some(s) = extract_str(extra, &["user_message", "prompt", "message"]) {
            return s;
        }
    }
    String::new()
}

fn infer_tool_classes(tool_name: &str, tool_input: Option<&Value>) -> Vec<String> {
    let mut classes = Vec::new();
    let tn = tool_name.trim().to_lowercase();

    let is_shell = matches!(
        tn.as_str(),
        "bash"
            | "shell"
            | "exec"
            | "terminal"
            | "run_command"
            | "run_in_terminal"
            | "execute_command"
            | "powershell"
            | "pwsh"
            | "cmd"
    ) || tn.contains("bash")
        || tn.contains("shell")
        || tn.contains("exec")
        || tn.contains("terminal");

    if is_shell {
        let raw_cmd = extract_shell_command(tool_input);
        if !raw_cmd.is_empty() {
            if diagram_export_re().is_match(&raw_cmd) {
                classes.push("diagram_export".to_string());
            }
            for seg in split_shell_segments(&raw_cmd) {
                if git_push_re().is_match(&seg) && !classes.iter().any(|c| c == "git push") {
                    classes.push("git push".to_string());
                }
                if gh_pr_create_re().is_match(&seg) && !classes.iter().any(|c| c == "gh pr create")
                {
                    classes.push("gh pr create".to_string());
                }
                if gh_pr_merge_re().is_match(&seg) && !classes.iter().any(|c| c == "gh pr merge") {
                    classes.push("gh pr merge".to_string());
                }
                if git_worktree_add_re().is_match(&seg)
                    && !classes.iter().any(|c| c == "git worktree add")
                {
                    classes.push("git worktree add".to_string());
                }
                if wt_switch_re().is_match(&seg) && !classes.iter().any(|c| c == "wt switch") {
                    classes.push("wt switch".to_string());
                }
                if desloppify_re().is_match(&seg) && !classes.iter().any(|c| c == "desloppify") {
                    classes.push("desloppify".to_string());
                }
            }
        }
    }

    if tn == "read" || tn == "read_file" || tn == "view" {
        classes.push("read_file".to_string());
    }
    if !tn.is_empty() && !classes.iter().any(|c| c == &tn) {
        classes.push(tn);
    }
    classes
}

fn check_gate_for_tool(
    runtime: &str,
    session_id: &str,
    tool_name: &str,
    tool_input: Option<&Value>,
    rel: &ReleaseManifest,
    db_path: &Path,
) -> Result<Option<String>> {
    if tool_name.trim().is_empty() {
        return Ok(None);
    }
    let classes = infer_tool_classes(tool_name, tool_input);
    let ledger = Ledger::open(db_path)?;

    for cls in classes {
        let req_skills: Vec<String> = rel
            .skills
            .iter()
            .filter(|s| {
                s.gated_tool_classes
                    .iter()
                    .any(|g| g.eq_ignore_ascii_case(&cls))
            })
            .map(|s| s.id.clone())
            .collect();
        if req_skills.is_empty() {
            continue;
        }
        let res = ledger.check_tool_gate_scoped(
            runtime,
            session_id,
            Some(rel.pack_digest.as_str()),
            &cls,
            &req_skills,
        )?;
        if !res.allowed {
            return Ok(Some(res.reason));
        }
    }
    Ok(None)
}

fn normalize_path_for_match(p: &str) -> String {
    let replaced = p.trim().replace('\\', "/");
    if cfg!(windows) {
        replaced.to_lowercase()
    } else {
        replaced
    }
}

fn maybe_mark_ref_read_from_tool(
    runtime: &str,
    session_id: &str,
    tool_name: &str,
    tool_input: Option<&Value>,
    rel: &ReleaseManifest,
    db_path: &Path,
) -> Result<()> {
    let tn = tool_name.trim().to_lowercase();
    if !matches!(tn.as_str(), "read" | "read_file" | "view" | "read_skill") {
        return Ok(());
    }
    let Some(inp) = tool_input else {
        return Ok(());
    };
    let path_str = normalize_path_for_match(
        &extract_str(inp, &["file_path", "path", "target"]).unwrap_or_default(),
    );
    if path_str.is_empty() {
        return Ok(());
    }
    let mut ledger = Ledger::open(db_path)?;
    for skill in &rel.skills {
        for r in &skill.references {
            let norm_abs = normalize_path_for_match(&r.abs_path);
            let norm_rel = normalize_path_for_match(&r.rel_path);
            let scoped_suffix = format!("/{}/{}", normalize_path_for_match(&skill.id), norm_rel);
            let scoped_exact = format!("{}/{}", normalize_path_for_match(&skill.id), norm_rel);
            if path_str == norm_abs
                || path_str == scoped_exact
                || path_str.ends_with(&scoped_suffix)
            {
                let _ = ledger.mark_ref_read(
                    runtime,
                    session_id,
                    &skill.id,
                    &r.rel_path,
                    Some(rel.pack_digest.as_str()),
                );
            }
        }
    }
    Ok(())
}

fn claude_context_envelope(event_name: &str, ctx: &str, include_continue: bool) -> Value {
    if ctx.trim().is_empty() {
        return if include_continue {
            json!({ "continue": true })
        } else {
            json!({})
        };
    }
    if include_continue {
        json!({
            "continue": true,
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": ctx
            }
        })
    } else {
        json!({
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": ctx
            }
        })
    }
}

fn combine_restore_and_routed(pending_restore: Option<String>, routed_block: &str) -> String {
    match (pending_restore, routed_block.trim().is_empty()) {
        (Some(p), true) => p,
        (Some(p), false) => format!("{}\n\n{}", p, routed_block),
        (None, true) => String::new(),
        (None, false) => routed_block.to_string(),
    }
}

fn handle_claude_family(
    runtime: &str,
    event: &str,
    payload: &Value,
    release_dir: &Path,
    db_path: &Path,
    opts: &HookOptions,
    include_continue: bool,
) -> Result<Value> {
    let session_id = extract_session_id(runtime, payload);

    match event {
        "SessionStart" => {
            let source = extract_str(payload, &["source"]).unwrap_or_default();
            if source.eq_ignore_ascii_case("compact") {
                let rel = load_release_manifest(release_dir)?;
                let mut ledger = Ledger::open(db_path)?;
                if let Some((_ep, pending)) = ledger.drain_pending_restore(runtime, &session_id)? {
                    return Ok(claude_context_envelope(
                        "SessionStart",
                        &pending,
                        include_continue,
                    ));
                }
                let out = ledger.compact_for_pack(
                    runtime,
                    &session_id,
                    Some(rel.pack_digest.as_str()),
                    false,
                )?;
                if out.restored_skills.is_empty() {
                    return Ok(claude_context_envelope("SessionStart", "", include_continue));
                }
                return Ok(claude_context_envelope(
                    "SessionStart",
                    &out.recovery_payload,
                    include_continue,
                ));
            }
            Ok(claude_context_envelope("SessionStart", "", include_continue))
        }
        "PreCompact" => {
            let rel = load_release_manifest(release_dir)?;
            let mut ledger = Ledger::open(db_path)?;
            let _ = ledger.compact_checkpoint(
                runtime,
                &session_id,
                Some(rel.pack_digest.as_str()),
            )?;
            Ok(json!({}))
        }
        "UserPromptSubmit" => {
            let mut ledger = Ledger::open(db_path)?;
            let pending_restore = ledger
                .drain_pending_restore(runtime, &session_id)?
                .map(|(_, p)| p);
            let prompt = extract_prompt(payload);
            if prompt.is_empty() {
                let combined = combine_restore_and_routed(pending_restore, "");
                return Ok(claude_context_envelope(
                    "UserPromptSubmit",
                    &combined,
                    include_continue,
                ));
            }
            let req = RouteRequest {
                runtime: runtime.to_string(),
                session_id,
                turn_id: extract_turn_id(payload),
                prompt,
                profile: opts.profile.clone(),
                pack_digest: String::new(),
                context_epoch: 0,
                origin: "USER".to_string(),
                explicit_ids: Vec::new(),
                extra_catalog_dirs: opts.extra_dirs.clone(),
                confidence_threshold: None,
            };
            let resp = route_turn(
                release_dir,
                db_path,
                &req,
                opts.live_stage_c,
                opts.stage_c_endpoint.as_deref(),
                opts.stage_c_timeout_ms,
            )?;
            let combined = combine_restore_and_routed(pending_restore, &resp.rendered_block);
            Ok(claude_context_envelope(
                "UserPromptSubmit",
                &combined,
                include_continue,
            ))
        }
        "PreToolUse" => {
            let rel = load_release_manifest(release_dir)?;
            let tool_name = extract_str(payload, &["tool_name", "toolName"]).unwrap_or_default();
            let parsed_input =
                parse_tool_input(payload.get("tool_input").or_else(|| payload.get("toolArgs")));
            let tool_input = parsed_input.as_ref();
            maybe_mark_ref_read_from_tool(
                runtime,
                &session_id,
                &tool_name,
                tool_input,
                &rel,
                db_path,
            )?;
            if let Some(reason) =
                check_gate_for_tool(runtime, &session_id, &tool_name, tool_input, &rel, db_path)?
            {
                return Ok(json!({
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": reason
                    }
                }));
            }
            Ok(if include_continue {
                json!({ "continue": true })
            } else {
                json!({})
            })
        }
        other => bail!("unsupported {} hook event '{}'", runtime, other),
    }
}

fn handle_copilot(
    event: &str,
    payload: &Value,
    release_dir: &Path,
    db_path: &Path,
    opts: &HookOptions,
) -> Result<Value> {
    let runtime = "copilot";
    let session_id = extract_session_id(runtime, payload);

    match event {
        "sessionStart" | "SessionStart" => {
            let source = extract_str(payload, &["source"]).unwrap_or_default();
            if source.eq_ignore_ascii_case("compact") {
                let rel = load_release_manifest(release_dir)?;
                let mut ledger = Ledger::open(db_path)?;
                let recovery = if let Some((_ep, pending)) =
                    ledger.drain_pending_restore(runtime, &session_id)?
                {
                    Some(pending)
                } else {
                    let out = ledger.compact_for_pack(
                        runtime,
                        &session_id,
                        Some(rel.pack_digest.as_str()),
                        false,
                    )?;
                    if out.restored_skills.is_empty() {
                        None
                    } else {
                        Some(out.recovery_payload)
                    }
                };
                if let Some(recovery_payload) = recovery {
                    return Ok(json!({
                        "additionalContext": recovery_payload,
                        "hookSpecificOutput": {
                            "hookEventName": event,
                            "additionalContext": recovery_payload
                        }
                    }));
                }
            }
            Ok(json!({}))
        }
        "PreCompact" | "preCompact" => {
            let rel = load_release_manifest(release_dir)?;
            let mut ledger = Ledger::open(db_path)?;
            let _ = ledger.compact_checkpoint(
                runtime,
                &session_id,
                Some(rel.pack_digest.as_str()),
            )?;
            Ok(json!({}))
        }
        "userPromptSubmitted" | "UserPromptSubmit" => {
            let mut ledger = Ledger::open(db_path)?;
            let pending_restore = ledger
                .drain_pending_restore(runtime, &session_id)?
                .map(|(_, p)| p);
            let prompt = extract_prompt(payload);
            if prompt.is_empty() {
                if let Some(p) = pending_restore {
                    return Ok(json!({
                        "additionalContext": p,
                        "hookSpecificOutput": {
                            "hookEventName": event,
                            "additionalContext": p
                        }
                    }));
                }
                return Ok(json!({}));
            }
            let req = RouteRequest {
                runtime: runtime.to_string(),
                session_id,
                turn_id: extract_turn_id(payload),
                prompt,
                profile: opts.profile.clone(),
                pack_digest: String::new(),
                context_epoch: 0,
                origin: "USER".to_string(),
                explicit_ids: Vec::new(),
                extra_catalog_dirs: opts.extra_dirs.clone(),
                confidence_threshold: None,
            };
            let resp = route_turn(
                release_dir,
                db_path,
                &req,
                opts.live_stage_c,
                opts.stage_c_endpoint.as_deref(),
                opts.stage_c_timeout_ms,
            )?;
            let combined = combine_restore_and_routed(pending_restore, &resp.rendered_block);
            if combined.trim().is_empty() {
                return Ok(json!({}));
            }
            Ok(json!({
                "additionalContext": combined,
                "hookSpecificOutput": {
                    "hookEventName": event,
                    "additionalContext": combined
                }
            }))
        }
        "preToolUse" | "PreToolUse" => {
            let rel = load_release_manifest(release_dir)?;
            let tool_name = extract_str(payload, &["toolName", "tool_name"]).unwrap_or_default();
            let parsed_input =
                parse_tool_input(payload.get("toolArgs").or_else(|| payload.get("tool_input")));
            let tool_input = parsed_input.as_ref();
            maybe_mark_ref_read_from_tool(
                runtime,
                &session_id,
                &tool_name,
                tool_input,
                &rel,
                db_path,
            )?;
            if let Some(reason) =
                check_gate_for_tool(runtime, &session_id, &tool_name, tool_input, &rel, db_path)?
            {
                return Ok(json!({
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                    "hookSpecificOutput": {
                        "hookEventName": event,
                        "permissionDecision": "deny",
                        "permissionDecisionReason": reason
                    }
                }));
            }
            Ok(json!({}))
        }
        other => bail!("unsupported copilot hook event '{}'", other),
    }
}

fn handle_hermes(
    event: &str,
    payload: &Value,
    release_dir: &Path,
    db_path: &Path,
    opts: &HookOptions,
) -> Result<Value> {
    let runtime = "hermes";
    let session_id = extract_session_id(runtime, payload);

    match event {
        "pre_llm_call" => {
            let mut ledger = Ledger::open(db_path)?;
            let pending_restore = ledger
                .drain_pending_restore(runtime, &session_id)?
                .map(|(_, p)| p);
            let prompt = extract_prompt(payload);
            if prompt.is_empty() {
                if let Some(p) = pending_restore {
                    return Ok(json!({ "context": p }));
                }
                return Ok(json!({}));
            }
            let req = RouteRequest {
                runtime: runtime.to_string(),
                session_id,
                turn_id: extract_turn_id(payload),
                prompt,
                profile: opts.profile.clone(),
                pack_digest: String::new(),
                context_epoch: 0,
                origin: "USER".to_string(),
                explicit_ids: Vec::new(),
                extra_catalog_dirs: opts.extra_dirs.clone(),
                confidence_threshold: None,
            };
            let resp = route_turn(
                release_dir,
                db_path,
                &req,
                opts.live_stage_c,
                opts.stage_c_endpoint.as_deref(),
                opts.stage_c_timeout_ms,
            )?;
            let combined = combine_restore_and_routed(pending_restore, &resp.rendered_block);
            if combined.trim().is_empty() {
                return Ok(json!({}));
            }
            Ok(json!({
                "context": combined
            }))
        }
        "pre_tool_call" => {
            let rel = load_release_manifest(release_dir)?;
            let tool_name = extract_str(payload, &["tool_name", "toolName"]).unwrap_or_default();
            let parsed_input =
                parse_tool_input(payload.get("tool_input").or_else(|| payload.get("toolArgs")));
            let tool_input = parsed_input.as_ref();
            maybe_mark_ref_read_from_tool(
                runtime,
                &session_id,
                &tool_name,
                tool_input,
                &rel,
                db_path,
            )?;
            if let Some(reason) =
                check_gate_for_tool(runtime, &session_id, &tool_name, tool_input, &rel, db_path)?
            {
                return Ok(json!({
                    "action": "block",
                    "message": reason
                }));
            }
            Ok(json!({}))
        }
        "post_compaction" => {
            let rel = load_release_manifest(release_dir)?;
            let mut ledger = Ledger::open(db_path)?;
            if let Some((_ep, pending)) = ledger.drain_pending_restore(runtime, &session_id)? {
                return Ok(json!({ "context": pending }));
            }
            let out = ledger.compact_for_pack(
                runtime,
                &session_id,
                Some(rel.pack_digest.as_str()),
                false,
            )?;
            if out.restored_skills.is_empty() {
                return Ok(json!({}));
            }
            Ok(json!({
                "context": out.recovery_payload
            }))
        }
        other => bail!("unsupported hermes hook event '{}'", other),
    }
}
