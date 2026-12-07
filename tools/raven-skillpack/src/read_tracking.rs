//! Conservative post-execution read evidence; never evaluates a shell command.

use crate::catalog::{contained, default_roots, path_key, search};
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
    match value {
        Value::Object(map) => {
            nonempty(map.get("error"))
                || map.get("is_error") == Some(&Value::Bool(true))
                || map.get("isError") == Some(&Value::Bool(true))
                || map.get("success") == Some(&Value::Bool(false))
                || map.get("interrupted") == Some(&Value::Bool(true))
                || ["exit_code", "exitCode"]
                    .iter()
                    .any(|k| map.get(*k).is_some_and(|v| v.as_i64() != Some(0)))
                || ["status", "resultType", "result_type"].iter().any(|k| {
                    map.get(*k)
                        .and_then(Value::as_str)
                        .is_some_and(|s| !matches!(s, "ok" | "success" | "completed"))
                })
                || [
                    "result",
                    "tool_response",
                    "textResultForLlm",
                    "text_result_for_llm",
                ]
                .iter()
                .any(|k| {
                    map.get(*k)
                        .and_then(Value::as_str)
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .is_some_and(|v| has_failure(&v))
                })
                || map
                    .values()
                    .any(|v| matches!(v, Value::Object(_) | Value::Array(_)) && has_failure(v))
        }
        Value::Array(a) => a.iter().any(has_failure),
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
        return extra.get("result").is_some_and(|r| {
            let parsed = r
                .as_str()
                .and_then(|s| serde_json::from_str::<Value>(s).ok());
            !has_failure(parsed.as_ref().unwrap_or(r))
        });
    }
    let result = payload
        .get("toolResult")
        .or_else(|| payload.get("tool_result"))
        .or_else(|| payload.get("tool_response"));
    let Some(result) = result else {
        return false;
    };
    let parsed = result
        .as_str()
        .and_then(|s| serde_json::from_str::<Value>(s).ok());
    let result = parsed.as_ref().unwrap_or(result);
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
        "cat" | "type" | "get-content" | "gc" | "head" | "tail" | "bat" | "sed"
    ) {
        return None;
    }
    let mut i = 1;
    if verb == "sed" {
        if words.get(i)?.text != "-n" {
            return None;
        }
        i += 1;
        let range = &words.get(i)?.text;
        if !range.ends_with('p')
            || !range[..range.len() - 1]
                .chars()
                .all(|c| c.is_ascii_digit() || c == ',')
        {
            return None;
        }
        i += 1;
    } else {
        while let Some(word) = words.get(i) {
            match word.text.to_lowercase().as_str() {
                "-literalpath" | "-path" | "--" => {
                    i += 1;
                    break;
                }
                "-n" | "-totalcount" | "-first" | "-last" => {
                    i += 1;
                    if !words.get(i)?.text.chars().all(|c| c.is_ascii_digit()) {
                        return None;
                    }
                    i += 1;
                }
                "-raw" => i += 1,
                _ => break,
            }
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

pub fn mark_verified_read(
    runtime: &str,
    session: &str,
    turn: &str,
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
    let Some(input) = input else {
        return Ok(());
    };
    let tool = tool.to_lowercase();
    if tool == "skill" {
        let Some(raw) = ["skill", "name", "skill_name", "skill_id", "id"]
            .iter()
            .find_map(|k| input.get(*k).and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Ok(());
        };
        let norm = raw.trim_start_matches('/').to_lowercase();
        let short = norm.rsplit(':').next().unwrap_or(&norm);
        let roots = default_roots(&home, &cwd, runtime, extra_dirs);
        let mut skills = release.skills.clone();
        if let Ok(found) = search(db, &roots, short) {
            skills.extend(found);
        }
        let mut ledger = Ledger::open_hook(db)?;
        let residency = ledger.list_residency(runtime, session)?;
        let mut marked = std::collections::HashSet::new();
        for skill in skills {
            let dir_match = Path::new(&skill.source_dir)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|f| f.eq_ignore_ascii_case(short));
            let id_match = skill.id.eq_ignore_ascii_case(&norm)
                || skill.id.eq_ignore_ascii_case(short)
                || skill.id.ends_with(&format!("/{short}"));
            if !id_match && !dir_match {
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
            ledger.telemetry(
                runtime,
                session,
                turn,
                "verified_read",
                routed_id,
                "skill_tool",
                None,
                0.0,
                "ok",
            )?;
        }
        return Ok(());
    }
    let path = if matches!(tool.as_str(), "read" | "read_file" | "view" | "read_skill") {
        ["file_path", "path", "target"]
            .iter()
            .find_map(|k| input.get(*k).and_then(Value::as_str))
            .and_then(|s| expand_path(s, false, "", &home))
    } else if matches!(
        tool.as_str(),
        "bash" | "sh" | "powershell" | "terminal" | "shell"
    ) {
        let shell = if tool == "terminal" {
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
        cwd.join(path)
    };
    let Ok(path) = std::fs::canonicalize(path) else {
        return Ok(());
    };
    if !path.is_file() {
        return Ok(());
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
        ledger.mark_ref_read(
            runtime,
            session,
            routed_id,
            &rel,
            Some(&release.pack_digest),
        )?;
        ledger.telemetry(
            runtime,
            session,
            turn,
            "verified_read",
            routed_id,
            "read",
            None,
            0.0,
            "ok",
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
            "head -n 20 C:\\Users\\fixture\\skills\\a\\SKILL.md",
            "sed -n '1,20p' C:\\Users\\fixture\\skills\\a\\SKILL.md",
        ] {
            assert!(
                shell_read_path(command, "powershell", home).is_some(),
                "{command}"
            );
        }
        for command in [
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
            json_value(r#"{"resultType":"success","textResultForLlm":"{\"exit_code\":1}"}"#),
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
    }

    fn json_value(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }
}
