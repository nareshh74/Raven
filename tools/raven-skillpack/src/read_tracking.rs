//! Conservative post-execution read evidence; never evaluates a shell command.

use crate::catalog::{contained, default_roots, path_key, search, search_read_candidates};
use crate::ledger::Ledger;
use crate::sync::default_home_dir;
use crate::types::ReleaseManifest;
use anyhow::Result;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn nonempty(v: Option<&Value>) -> bool {
    v.is_some_and(|v| !v.is_null() && v != &Value::Bool(false) && v.as_str() != Some(""))
}

fn has_failure(value: &Value) -> bool {
    has_failure_with_status(value, true)
}

fn has_failure_with_status(value: &Value, strict_status: bool) -> bool {
    match value {
        Value::Object(map) => {
            nonempty(map.get("error"))
                || map.get("is_error") == Some(&Value::Bool(true))
                || map.get("isError") == Some(&Value::Bool(true))
                || map.get("success") == Some(&Value::Bool(false))
                || map.get("ok") == Some(&Value::Bool(false))
                || map.get("interrupted") == Some(&Value::Bool(true))
                || map.get("truncated") == Some(&Value::Bool(true))
                || ["exit", "exit_code", "exitCode"]
                    .iter()
                    .any(|k| map.get(*k).is_some_and(|v| v.as_i64() != Some(0)))
                || ["status", "resultType", "result_type"].iter().any(|k| {
                    map.get(*k)
                        .and_then(Value::as_str)
                        .is_some_and(|s| {
                            if strict_status || *k != "status" {
                                !matches!(s, "ok" | "success" | "completed")
                            } else {
                                matches!(s, "error" | "failure" | "failed" | "interrupted" | "timeout" | "rejected" | "denied")
                            }
                        })
                })
        }
        _ => false,
    }
}

pub fn succeeded(runtime: &str, event: &str, payload: &Value) -> bool {
    if event.to_lowercase().contains("failure") || has_failure(payload) {
        return false;
    }
    if runtime == "hermes" {
        let Some(extra) = payload.get("extra") else {
            return false;
        };
        if extra.get("status").and_then(Value::as_str) != Some("ok") {
            return false;
        }
        if has_failure(extra) {
            return false;
        }
        return extra.get("result").is_some_and(|r| {
            let parsed = r
                .as_str()
                .and_then(|s| serde_json::from_str::<Value>(s).ok());
            nonempty(Some(r)) && !has_failure(parsed.as_ref().unwrap_or(r))
        });
    }
    let result = payload
        .get("toolResult")
        .or_else(|| payload.get("tool_result"))
        .or_else(|| payload.get("tool_response"))
        .or_else(|| {
            (runtime == "opencode")
                .then(|| payload.get("output"))
                .flatten()
        });
    let Some(result) = result else {
        return false;
    };
    if has_failure(result) {
        return false;
    }
    if runtime == "copilot" {
        return result
            .get("resultType")
            .or_else(|| result.get("result_type"))
            .and_then(Value::as_str)
            == Some("success");
    }
    if runtime == "opencode" && event == "tool.execute.after" {
        // Fail closed: failure indicators veto first; success needs an explicit positive
        // signal (a bare `truncated` or `directory` flag proves nothing).
        let ok_meta = result.get("metadata").is_some_and(|m| {
            !has_failure(m)
                && (m.get("exit").or_else(|| m.get("exitCode")).and_then(Value::as_i64) == Some(0)
                    || m.get("ok") == Some(&Value::Bool(true))
                    || m.get("success") == Some(&Value::Bool(true))
                    || m.get("status").and_then(Value::as_str) == Some("ok"))
        });
        return ok_meta && nonempty(result.get("output"));
    }
    if runtime == "codex" && event == "PostToolUse" {
        let tool = payload
            .get("tool_name")
            .and_then(Value::as_str)
            .unwrap_or("");
        if matches!(tool, "Bash" | "exec_command" | "shell_command") {
            return result.get("exit_code").and_then(Value::as_i64) == Some(0)
                || result.get("exitCode").and_then(Value::as_i64) == Some(0)
                || result.as_str().is_some_and(|text| {
                    text.lines()
                        .take(6)
                        .map(str::trim)
                        .take_while(|line| !matches!(*line, "Output:" | "Final output:"))
                        .find_map(|line| {
                            line.strip_prefix("Process exited with code ")
                                .or_else(|| line.strip_prefix("Exit code: "))
                        })
                        == Some("0")
                });
        }
        if result.as_str().is_some_and(|text| !text.trim().is_empty()) {
            return true;
        }
    }
    result.get("success") == Some(&Value::Bool(true))
        || result
            .get("exit_code")
            .or_else(|| result.get("exitCode"))
            .and_then(Value::as_i64)
            == Some(0)
        || result
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|s| matches!(s, "ok" | "success"))
        || result.get("file").is_some_and(Value::is_object)
}

#[derive(Debug)]
struct Word {
    text: String,
    literal: bool,
}

fn words(command: &str) -> Option<Vec<Word>> {
    let mut out = Vec::new();
    let mut text = String::new();
    let mut quote = None;
    let mut literal = false;
    let mut chars = command.chars().peekable();
    while let Some(c) = chars.next() {
        if quote != Some('\'') && c == '`' {
            let next = chars.next()?;
            if !matches!(next, '\'' | '"' | '`' | ' ') {
                return None;
            }
            text.push(next);
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                if q == '\'' && chars.peek() == Some(&'\'') {
                    chars.next();
                    text.push('\'');
                } else {
                    quote = None;
                }
            } else {
                if matches!(c, '\n' | '\r') {
                    return None;
                }
                text.push(c);
            }
        } else if c == '\'' || c == '"' {
            if !text.is_empty() {
                return None;
            }
            literal = c == '\'';
            quote = Some(c);
        } else if c.is_whitespace() {
            if !text.is_empty() {
                out.push(Word {
                    text: std::mem::take(&mut text),
                    literal,
                });
                literal = false;
            }
        } else if matches!(
            c,
            '|' | '&' | ';' | '<' | '>' | '(' | ')' | '{' | '}' | '\n' | '\r'
        ) {
            return None;
        } else {
            text.push(c);
        }
    }
    if quote.is_some() {
        return None;
    }
    if !text.is_empty() {
        out.push(Word { text, literal });
    }
    Some(out)
}

fn expand_path(text: &str, literal: bool, shell: &str, home: &Path) -> Option<PathBuf> {
    let mut path = text.to_string();
    if let Some(local) = path.strip_prefix("\\\\?\\") {
        let bytes = local.as_bytes();
        if bytes.len() < 3
            || !bytes[0].is_ascii_alphabetic()
            || bytes[1] != b':'
            || bytes[2] != b'\\'
        {
            return None;
        }
        path = local.to_string();
    }
    if !literal {
        for prefix in [
            "$env:USERPROFILE",
            "${env:USERPROFILE}",
            "%USERPROFILE%",
            "$HOME",
            "${HOME}",
            "~",
        ] {
            if path.eq_ignore_ascii_case(prefix)
                || path
                    .get(..prefix.len())
                    .is_some_and(|s| s.eq_ignore_ascii_case(prefix))
                    && path.get(prefix.len()..)?.starts_with(['/', '\\'])
            {
                path = format!("{}{}", home.display(), &path[prefix.len()..]);
                break;
            }
        }
    } else if matches!(shell, "bash" | "sh") && path.starts_with('~') {
        // Quoted shell tildes are literal.
        return None;
    }
    if path.starts_with('~')
        || path.chars().any(|c| {
            matches!(
                c,
                '$' | '%' | '*' | '?' | '[' | ']' | '\n' | '\r' | '\0' | '`'
            )
        })
    {
        return None;
    }
    if matches!(shell, "bash" | "sh") && path.starts_with('/') {
        let bytes = path.as_bytes();
        if bytes.len() > 3 && bytes[1].is_ascii_alphabetic() && bytes[2] == b'/' {
            path = format!("{}:{}", &path[1..2], &path[2..]);
        }
    }
    if path.starts_with("\\\\") || path.starts_with("//") {
        return None;
    }
    Some(PathBuf::from(path))
}

pub fn shell_read_path(command: &str, shell: &str, home: &Path) -> Option<PathBuf> {
    let words = words(command)?;
    let verb = words.first()?.text.to_lowercase();
    if !matches!(
        verb.as_str(),
        "cat" | "type" | "get-content" | "gc" | "bat"
    ) {
        return None;
    }
    // Partial reads (head/tail/sed ranges, -TotalCount/-First/-Last) are not full-read evidence.
    let mut i = 1;
    while let Some(word) = words.get(i) {
        match word.text.to_lowercase().as_str() {
            "-literalpath" | "-path" | "--" => {
                i += 1;
                break;
            }
            "-raw" => i += 1,
            _ => break,
        }
    }
    if words.len() != i + 1 {
        return None;
    }
    let word = &words[i];
    if word.text.starts_with('-') {
        return None;
    }
    expand_path(&word.text, word.literal, shell, home)
}

fn partial_read(input: &Value) -> bool {
    let start = ["offset", "start_line", "startLine"]
        .iter()
        .any(|k| input.get(*k).and_then(Value::as_i64).is_some_and(|n| n > 1));
    start
        || ["limit", "max_lines", "end_line", "endLine", "view_range"]
            .iter()
            .any(|k| nonempty(input.get(*k)))
}

fn native_read_path(input: &Value, home: &Path) -> Option<PathBuf> {
    ["file_path", "filePath", "path", "target"]
        .iter()
        .find_map(|key| input.get(*key).and_then(Value::as_str))
        .and_then(|path| expand_path(path, false, "", home))
}

fn is_skill_read_path(path: PathBuf, cwd: &Path) -> bool {
    let Ok(path) = cwd.join(path).canonicalize() else {
        return false;
    };
    path.is_file() && path.parent().is_some_and(|parent| {
        parent.ancestors().any(|root| {
            let manual = root.join("SKILL.md");
            manual.is_file() && (path_key(&path) == path_key(&manual)
                || contained(&path, &root.join("references")))
        })
    })
}

/// Directory relative reads resolve against: `input.workdir` (relative to `fallback`), else `payload.cwd`, else `fallback`.
fn effective_cwd(input: &Value, payload: &Value, fallback: &Path) -> PathBuf {
    let base = payload.get("cwd").and_then(Value::as_str).map(PathBuf::from)
        .unwrap_or_else(|| fallback.to_path_buf());
    match input.get("workdir").and_then(Value::as_str) {
        Some(dir) => base.join(dir),
        None => base,
    }
}

/// True when a resolved skill manual or reference read was rejected as partial evidence.
pub fn rejected_partial_read(tool: &str, input: Option<&Value>, payload: &Value, home: &Path) -> bool {
    let Some(input) = input else { return false };
    let cwd = &effective_cwd(input, payload, Path::new("."));
    let tool = tool.to_lowercase();
    if matches!(tool.as_str(), "read" | "read_file" | "view") {
        return partial_read(input) && native_read_path(input, home)
            .is_some_and(|path| is_skill_read_path(path, cwd));
    }
    if !matches!(
        tool.as_str(),
        "bash" | "sh" | "powershell" | "terminal" | "shell" | "exec_command" | "shell_command"
    ) {
        return false;
    }
    let shell = if matches!(tool.as_str(), "terminal" | "exec_command" | "shell_command") {
        input.get("shell").and_then(Value::as_str).unwrap_or("")
    } else {
        &tool
    };
    let Some(command) = ["command", "cmd", "script"]
        .iter()
        .find_map(|k| input.get(*k).and_then(Value::as_str))
    else {
        return false;
    };
    if shell_read_path(command, shell, home).is_some() {
        return false;
    }
    let Some(args) = words(command).or_else(|| words(command.split_once('|')?.0)) else {
        return false;
    };
    args.first().is_some_and(|verb| matches!(verb.text.to_lowercase().as_str(),
        "cat" | "type" | "get-content" | "gc" | "bat" | "head" | "tail" | "sed"
    )) && args.iter().skip(1).filter(|word| !word.text.starts_with('-'))
        .filter_map(|word| expand_path(&word.text, word.literal, shell, home))
        .any(|path| is_skill_read_path(path, cwd))
}

pub fn mark_verified_read(
    runtime: &str,
    session: &str,
    turn: &str,
    call_id: &str,
    tool: &str,
    input: Option<&Value>,
    payload: &Value,
    release: &ReleaseManifest,
    db: &Path,
    extra_dirs: &[String],
) -> Result<()> {
    let home = default_home_dir();
    let cwd = payload
        .get("cwd")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or(std::env::current_dir()?);
    let response = if runtime == "hermes" {
        payload.pointer("/extra/result")
    } else if runtime == "opencode" {
        payload.get("output")
    } else {
        None
    };
    let parsed = response
        .and_then(Value::as_str)
        .and_then(|text| serde_json::from_str::<Value>(text).ok());
    let response = parsed.as_ref().or(response);
    let empty = Value::Null;
    let input = input.unwrap_or(&empty);
    let tool = tool.to_lowercase();
    let native = matches!(tool.as_str(), "skill" | "read_skill" | "skill_view");
    let skill_dir = response.and_then(|result| {
        ["/skill_dir", "/metadata/dir", "/metadata/directory"]
            .iter()
            .find_map(|key| result.pointer(key).and_then(Value::as_str))
    });
    let reference = (tool == "skill_view")
        .then(|| input.get("file_path").and_then(Value::as_str))
        .flatten();
    let mut resolved_dir = None;
    if native && skill_dir.is_none() {
        let Some(raw) = ["skill", "name", "skill_name", "skill_id", "id"]
            .iter()
            .find_map(|k| input.get(*k).and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Ok(());
        };
        let norm = raw.trim_start_matches('/').to_lowercase();
        let short = norm.rsplit([':', '/']).next().unwrap_or(&norm);
        let roots = default_roots(&home, &cwd, runtime, extra_dirs);
        let mut skills = release.skills.clone();
        skills.extend(search_read_candidates(db, &roots, short)?);
        skills.retain(|skill| {
            let dir_match = Path::new(&skill.source_dir)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|f| f.eq_ignore_ascii_case(short));
            dir_match
                || skill.name.eq_ignore_ascii_case(&norm)
                || skill.id.eq_ignore_ascii_case(&norm)
                || skill.id.eq_ignore_ascii_case(short)
                || skill.id.ends_with(&format!("/{short}"))
        });
        let paths: std::collections::HashSet<_> = skills
            .iter()
            .filter_map(|skill| std::fs::canonicalize(&skill.source_dir).ok())
            .collect();
        if paths.len() != 1
            || skills
                .iter()
                .any(|skill| std::fs::canonicalize(&skill.source_dir).is_err())
        {
            return Ok(());
        }
        if reference.is_some_and(|rel| rel != "SKILL.md") {
            resolved_dir = paths.into_iter().next();
        } else {
            let mut ledger = Ledger::open_hook(db)?;
            let residency = ledger.list_residency(runtime, session)?;
            let mut marked = std::collections::HashSet::new();
            for skill in skills {
                let routed_id = residency
                    .iter()
                    .find(|r| {
                        r.pack_digest == release.pack_digest
                            && r.content_digest == skill.sha256
                            && (r.skill_id == skill.id || r.skill_id.ends_with(&format!("/{}", skill.id)))
                    })
                    .map(|r| r.skill_id.as_str())
                    .unwrap_or(&skill.id);
                if !marked.insert(routed_id.to_string()) {
                    continue;
                }
                ledger.mark_ref_read(
                    runtime,
                    session,
                    routed_id,
                    "SKILL.md",
                    Some(&release.pack_digest),
                )?;
                ledger.telemetry_with_ref(
                    runtime,
                    session,
                    turn,
                    "verified_read",
                    routed_id,
                    "skill_tool",
                    None,
                    0.0,
                    "ok",
                    "SKILL.md",
                    call_id,
                )?;
            }
            return Ok(());
        }
    }
    let path = if native {
        skill_dir
            .map(PathBuf::from)
            .or(resolved_dir.clone())
            .map(|dir| dir.join(reference.unwrap_or("SKILL.md")))
    } else if matches!(tool.as_str(), "read" | "read_file" | "view") {
        if partial_read(input) {
            return Ok(());
        }
        native_read_path(input, &home)
    } else if matches!(
        tool.as_str(),
        "bash" | "sh" | "powershell" | "terminal" | "shell" | "exec_command" | "shell_command"
    ) {
        let shell = if matches!(tool.as_str(), "terminal" | "exec_command" | "shell_command") {
            input.get("shell").and_then(Value::as_str).unwrap_or("")
        } else {
            &tool
        };
        ["command", "cmd", "script"]
            .iter()
            .find_map(|k| input.get(*k).and_then(Value::as_str))
            .and_then(|s| shell_read_path(s, shell, &home))
    } else {
        None
    };
    let Some(path) = path else {
        return Ok(());
    };
    let path = if path.is_absolute() {
        path
    } else {
        effective_cwd(input, payload, &cwd).join(path)
    };
    let Ok(path) = std::fs::canonicalize(path) else {
        return Ok(());
    };
    if !path.is_file() {
        return Ok(());
    }
    if native {
        let root = skill_dir.map(PathBuf::from).or(resolved_dir);
        let Some(root) = root.and_then(|dir| std::fs::canonicalize(dir).ok()) else {
            return Ok(());
        };
        if !contained(&path, &root) {
            return Ok(());
        }
    }
    let roots = default_roots(&home, &cwd, runtime, extra_dirs);
    let mut skills = release.skills.clone();
    // The FTS query narrows catalog reads to this skill directory's name.
    let query = path
        .parent()
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if let Ok(found) = search(db, &roots, query) {
        skills.extend(found);
    }
    if let Some(skill_dir) = path.ancestors().find(|p| p.join("SKILL.md").is_file()) {
        if let Some(name) = skill_dir.file_name().and_then(|s| s.to_str()) {
            if let Ok(found) = search(db, &roots, name) {
                skills.extend(found);
            }
        }
    }
    let mut ledger = Ledger::open_hook(db)?;
    let residency = ledger.list_residency(runtime, session)?;
    let mut marked = std::collections::HashSet::new();
    for skill in skills {
        let Ok(root) = std::fs::canonicalize(&skill.source_dir) else {
            continue;
        };
        if !contained(&path, &root) {
            continue;
        }
        let Ok(relative) = path.strip_prefix(&root) else {
            continue;
        };
        let rel = relative.to_string_lossy().replace('\\', "/");
        let is_manual = path_key(&path) == path_key(&root.join("SKILL.md"));
        if !is_manual && !rel.starts_with("references/") {
            continue;
        }
        let routed_id = residency
            .iter()
            .find(|r| {
                r.pack_digest == release.pack_digest
                    && r.content_digest == skill.sha256
                    && (r.skill_id == skill.id || r.skill_id.ends_with(&format!("/{}", skill.id)))
            })
            .map(|r| r.skill_id.as_str())
            .unwrap_or(&skill.id);
        if !marked.insert((routed_id.to_string(), rel.clone())) {
            continue;
        }
        if runtime == "hermes" && is_manual && skill.id == "worktrunk"
            && release.skills.iter().any(|pinned| {
                pinned.id == skill.id && pinned.sha256 == skill.sha256
                    && Path::new(&pinned.skill_md_path).canonicalize().ok().as_ref() == Some(&path)
            })
        {
            if crate::types::sha256_file(&path).map(|(digest, _)| digest).ok().as_deref()
                != Some(skill.sha256.as_str())
            {
                continue;
            }
            ledger.record_verified_manifest_manual(
                runtime, session, &release.pack_digest, routed_id, &skill, turn,
            )?;
        } else {
            ledger.mark_ref_read(runtime, session, routed_id, &rel, Some(&release.pack_digest))?;
        }
        ledger.telemetry_with_ref(
            runtime,
            session,
            turn,
            "verified_read",
            routed_id,
            if !is_manual {
                "read_ref"
            } else if native {
                "skill_tool"
            } else {
                "read"
            },
            None,
            0.0,
            "ok",
            &rel,
            call_id,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_parser_only_accepts_literal_reads() {
        let home = Path::new("C:\\Users\\fixture");
        for command in [
            "Get-Content \"$env:USERPROFILE\\skills\\a\\SKILL.md\"",
            "gc %USERPROFILE%\\skills\\a\\SKILL.md",
            "Get-Content -LiteralPath \"C:\\Users\\fixture\\skills\\a\\SKILL.md\"",
        ] {
            assert!(
                shell_read_path(command, "powershell", home).is_some(),
                "{command}"
            );
        }
        for command in [
            "head -n 20 C:\\Users\\fixture\\skills\\a\\SKILL.md",
            "sed -n '1,20p' C:\\Users\\fixture\\skills\\a\\SKILL.md",
            "Get-Content -TotalCount 20 C:\\Users\\fixture\\skills\\a\\SKILL.md",
            "cat file | other",
            "cat $(whoami)",
            "cat `whoami`",
            "cat *.md",
            "cat \"$unknown/file\"",
            "gc '$env:USERPROFILE\\skill.md'",
            "type \\\\server\\share\\SKILL.md",
            "cat file; other",
            "sed -n '1e touch file' file",
            "cat <(other)",
        ] {
            assert!(
                shell_read_path(command, "powershell", home).is_none(),
                "{command}"
            );
        }
        assert_eq!(
            shell_read_path("cat /c/Users/fixture/SKILL.md", "bash", home).unwrap(),
            PathBuf::from("c:/Users/fixture/SKILL.md")
        );
        assert_eq!(
            shell_read_path("cat '/c/Users/fixture/SKILL.md'", "bash", home).unwrap(),
            PathBuf::from("c:/Users/fixture/SKILL.md")
        );
    }

    #[test]
    fn errors_and_unknown_results_never_count_as_read_evidence() {
        for result in [
            json_value(r#"{"resultType":"failure"}"#),
            json_value(r#"{"resultType":"rejected"}"#),
            json_value(r#"{"resultType":"denied"}"#),
            json_value(r#"{"resultType":"timeout"}"#),
            json_value(r#"{"resultType":"success","error":"failed"}"#),
            json_value(r#"{"resultType":"success","exit_code":1}"#),
            json_value(r#"{"resultType":"success","is_error":true}"#),
            Value::Null,
        ] {
            let payload = serde_json::json!({"toolResult":result});
            assert!(!succeeded("copilot", "postToolUse", &payload));
        }
        assert!(!succeeded(
            "copilot",
            "postToolUseFailure",
            &serde_json::json!({"toolResult":{"resultType":"success"}})
        ));
        assert!(!succeeded(
            "hermes",
            "post_tool_call",
            &serde_json::json!({"extra":{"status":"ok","result":"{\"exit_code\":3}"}})
        ));
        assert!(!succeeded(
            "codex",
            "PostToolUse",
            &serde_json::json!({
                "tool_name":"exec_command",
                "tool_response":"Process exited with code 1\nOutput:\nExit code: 0"
            })
        ));
    }

    #[test]
    fn successful_read_content_is_not_a_failure_envelope() {
        for content in ["Error: example error message", r#"{"status":"draft"}"#] {
            for (runtime, event, result) in [
                ("claude", "PostToolUse", serde_json::json!({
                    "tool_response":{"exit_code":0,"output":content}
                })),
                ("codex", "PostToolUse", serde_json::json!({
                    "tool_response":{"exit_code":0,"output":content}
                })),
                ("copilot", "postToolUse", serde_json::json!({
                    "toolResult":{"resultType":"success","exit_code":0,
                        "textResultForLlm":content,"content":{"status":"draft"}}
                })),
                ("hermes", "post_tool_call", serde_json::json!({
                    "extra":{"status":"ok","result":serde_json::json!({
                        "exit_code":0,"output":content
                    }).to_string()}
                })),
                ("opencode", "tool.execute.after", serde_json::json!({
                    "output":{"metadata":{"exit":0},"output":content}
                })),
            ] {
                let mut payload = serde_json::json!({
                    "tool_name":"Bash","tool_input":{"command":"cat SKILL.md"}
                });
                payload.as_object_mut().unwrap().extend(result.as_object().unwrap().clone());
                assert!(succeeded(runtime, event, &payload), "{runtime}: {content}");
            }
        }
        for failure in [
            serde_json::json!({"exit_code":1,"output":"Error: denied"}),
            serde_json::json!({"exit_code":0,"is_error":true}),
            serde_json::json!({"exit_code":0,"status":"failed"}),
        ] {
            assert!(!succeeded("claude", "PostToolUse", &serde_json::json!({
                "tool_response":failure
            })));
        }
    }

    #[test]
    fn full_and_partial_reads_share_the_effective_workdir() {
        let temp = tempfile::tempdir().unwrap();
        let (cwd, work) = (temp.path().join("cwd"), temp.path().join("cwd/work"));
        std::fs::create_dir_all(work.join("s/references")).unwrap();
        std::fs::write(work.join("s/SKILL.md"), "m").unwrap();
        std::fs::write(work.join("s/references/g.md"), "g").unwrap();
        let payload = serde_json::json!({"cwd": cwd});
        for workdir in [serde_json::json!("work"), serde_json::json!(work)] {
            let input = serde_json::json!({"command": "head -n 3 s/references/g.md", "workdir": workdir});
            assert_eq!(effective_cwd(&input, &payload, Path::new(".")), cwd.join(input["workdir"].as_str().unwrap()));
            assert!(rejected_partial_read("Bash", Some(&input), &payload, temp.path()));
        }
        let none = serde_json::json!({"command": "cat s/SKILL.md"});
        assert_eq!(effective_cwd(&none, &payload, Path::new(".")), cwd);
    }

    #[test]
    fn partial_reads_are_flagged_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path();
        std::fs::create_dir_all(home.join("reader/references")).unwrap();
        std::fs::write(home.join("reader/SKILL.md"), "manual").unwrap();
        std::fs::write(home.join("reader/references/guide.md"), "guide").unwrap();
        std::fs::write(home.join("notes.md"), "notes").unwrap();
        let payload = serde_json::json!({"cwd": home});
        for (tool, input, rejected) in [
            ("Bash", serde_json::json!({"command":"head -n 20 reader/references/guide.md"}), true),
            ("Bash", serde_json::json!({"command":"cat reader/references/guide.md | head -n 20"}), true),
            ("PowerShell", serde_json::json!({"command":"Get-Content 'reader/references/guide.md' -TotalCount 20"}), true),
            ("Read", serde_json::json!({"file_path":"reader/SKILL.md","limit":20}), true),
            ("Read", serde_json::json!({"file_path":"reader/SKILL.md"}), false),
            ("Read", serde_json::json!({"file_path":"notes.md","limit":20}), false),
        ] {
            assert_eq!(rejected_partial_read(tool, Some(&input), &payload, home), rejected, "{input}");
        }
    }

    #[test]
    fn partial_native_reads_are_not_full_evidence() {
        assert!(partial_read(&serde_json::json!({"offset":5})));
        assert!(partial_read(&serde_json::json!({"limit":20})));
        assert!(!partial_read(&serde_json::json!({"file_path":"x","offset":1})));
        assert!(!partial_read(&serde_json::json!({"file_path":"x"})));
    }

    #[test]
    fn json_error_body_in_file_content_is_still_success() {
        let body = r#"{"error":"example"}"#;
        for (runtime, event, payload) in [
            ("codex", "PostToolUse", serde_json::json!({"tool_name":"Read","tool_response":body})),
            ("copilot", "postToolUse", serde_json::json!({"toolResult":{"resultType":"success","textResultForLlm":body}})),
            ("opencode", "tool.execute.after", serde_json::json!({"output":{"metadata":{"exit":0},"output":body}})),
            ("claude", "PostToolUse", serde_json::json!({"tool_response":{"exit_code":0,"output":body}})),
        ] {
            assert!(succeeded(runtime, event, &payload), "{runtime}");
        }
        for (runtime, event, payload) in [
            ("codex", "PostToolUse", serde_json::json!({"tool_response":{"error":"boom"}})),
            ("copilot", "postToolUse", serde_json::json!({"toolResult":{"resultType":"failure"}})),
            ("opencode", "tool.execute.after", serde_json::json!({"output":{"metadata":{"exit":1},"output":"x"}})),
            ("claude", "PostToolUse", serde_json::json!({"tool_response":{"is_error":true}})),
        ] {
            assert!(!succeeded(runtime, event, &payload), "{runtime}");
        }
    }

    #[test]
    fn opencode_without_positive_evidence_is_unverified() {
        for out in [
            serde_json::json!({"metadata":{},"output":"Error: permission denied"}),
            serde_json::json!({"metadata":{},"output":"plain text"}),
        ] {
            let payload = serde_json::json!({"output": out});
            assert!(!succeeded("opencode", "tool.execute.after", &payload), "{payload}");
        }
        let plain = serde_json::json!({"metadata":{},"output":"Error: permission denied"});
        assert!(!succeeded("opencode", "tool.execute.after", &plain));
    }

    #[test]
    fn opencode_requires_explicit_success_and_vetoes_failure() {
        let after = |out: Value| succeeded("opencode", "tool.execute.after", &serde_json::json!({"output": out}));
        assert!(!after(serde_json::json!({"metadata":{"exit":1,"truncated":false},"output":"Error: permission denied"})));
        assert!(!after(serde_json::json!({"metadata":{"truncated":false},"output":"Error: permission denied"})));
        assert!(!after(serde_json::json!({"metadata":{"truncated":false},"output":"content"})));
        assert!(!after(serde_json::json!({"metadata":{"exit":0,"error":"boom"},"output":"content"})));
        assert!(!after(serde_json::json!({"metadata":{"ok":true},"ok":false,"output":"content"})));
        assert!(after(serde_json::json!({"metadata":{"exit":0,"truncated":false},"output":"content"})));
    }

    fn json_value(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }
}
