//! Lossless configuration patches, Codex trust hashing, and safe binary deployment.

use crate::sync::atomic_write_string;
use crate::types::sha256_bytes;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub fn owned_command(command: &str) -> bool {
    let mut c = command.trim();
    if let Some(rest) = c.strip_prefix("& ") {
        c = rest.trim_start();
    } else if c.len() >= 15 && c[..15].eq_ignore_ascii_case("cmd /d /c call ") {
        c = c[15..].trim_start();
    }
    let (binary, rest) = if let Some(c) = c.strip_prefix('"') {
        let Some(end) = c.find('"') else {
            return false;
        };
        (&c[..end], &c[end + 1..])
    } else {
        let end = c.find(char::is_whitespace).unwrap_or(c.len());
        (&c[..end], &c[end..])
    };
    let name = binary
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    matches!(name.as_str(), "raven-skillpack" | "raven-skillpack.exe")
        && rest.trim_start().starts_with("hook ")
}

pub fn canonical_json(value: &Value) -> Result<String> {
    fn sorted(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let map: BTreeMap<_, _> = map.iter().map(|(k, v)| (k.clone(), sorted(v))).collect();
                Value::Object(map.into_iter().collect())
            }
            Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }
    Ok(serde_json::to_string(&sorted(value))?)
}

pub fn codex_event(event: &str) -> Result<&'static str> {
    Ok(match event {
        "SessionStart" | "session_start" => "session_start",
        "UserPromptSubmit" | "user_prompt_submit" => "user_prompt_submit",
        "PreToolUse" | "pre_tool_use" => "pre_tool_use",
        "PostToolUse" | "post_tool_use" => "post_tool_use",
        "PreCompact" | "pre_compact" => "pre_compact",
        "Stop" | "stop" => "stop",
        _ => bail!("unsupported Codex event {event}"),
    })
}

pub fn codex_hook_trusted_hash(event: &str, group: &Value, handler: &Value) -> Result<String> {
    let event = codex_event(event)?;
    let command = handler
        .get("commandWindows")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| handler.get("command").and_then(Value::as_str))
        .context("Codex command hook has no effective Windows command")?;
    let mut value = json!({
        "event_name":event,
        "hooks":[{
            "async":false,
            "command":command,
            "timeout":handler.get("timeout").and_then(Value::as_u64).unwrap_or(600),
            "type":handler.get("type").and_then(Value::as_str).unwrap_or("command")
        }]
    });
    if !matches!(event, "user_prompt_submit" | "stop") {
        if let Some(matcher) = group.get("matcher") {
            value["matcher"] = matcher.clone();
        }
    }
    Ok(format!(
        "sha256:{}",
        sha256_bytes(canonical_json(&value)?.as_bytes())
    ))
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    i
}

fn value_end(text: &str, start: usize) -> Result<usize> {
    let mut stream = serde_json::Deserializer::from_str(&text[start..]).into_iter::<Value>();
    stream.next().context("missing JSON value")??;
    Ok(start + stream.byte_offset())
}

/// Reuse unchanged JSON slices verbatim, including third-party hook formatting.
pub fn patch_json(text: &str, next: &Value) -> Result<String> {
    let old: Value = serde_json::from_str(text)?;
    if old == *next {
        return Ok(text.to_string());
    }
    let start = skip_ws(text.as_bytes(), 0);
    let end = value_end(text, start)?;
    let patched = patch_value(&text[start..end], &old, next)?;
    Ok(format!("{}{}{}", &text[..start], patched, &text[end..]))
}

fn patch_value(text: &str, old: &Value, next: &Value) -> Result<String> {
    if old == next {
        return Ok(text.to_string());
    }
    let object = old.is_object() && next.is_object();
    let array = old.is_array() && next.is_array();
    if !object && !array {
        return Ok(serde_json::to_string(next)?);
    }
    let bytes = text.as_bytes();
    let mut cursor = 1;
    let mut index = 0;
    let mut entries = Vec::new();
    let mut seen = std::collections::HashSet::new();
    while {
        let pos = skip_ws(bytes, cursor);
        bytes.get(pos).is_some_and(|c| *c != b'}' && *c != b']')
    } {
        let entry_start = cursor;
        cursor = skip_ws(bytes, cursor);
        let key = if object {
            let end = value_end(text, cursor)?;
            let key: String = serde_json::from_str(&text[cursor..end])?;
            cursor = skip_ws(bytes, end);
            if bytes.get(cursor) != Some(&b':') {
                bail!("invalid JSON object");
            }
            cursor = skip_ws(bytes, cursor + 1);
            Some(key)
        } else {
            None
        };
        let start = cursor;
        let end = value_end(text, start)?;
        let pair = if let Some(key) = &key {
            seen.insert(key.clone());
            next.get(key).map(|new| (&old[key], new))
        } else {
            next.get(index).map(|new| (&old[index], new))
        };
        if let Some((old, new)) = pair {
            entries.push(format!(
                "{}{}",
                &text[entry_start..start],
                patch_value(&text[start..end], old, new)?
            ));
        }
        index += 1;
        cursor = skip_ws(bytes, end);
        if bytes.get(cursor) == Some(&b',') {
            cursor += 1;
        } else {
            break;
        }
    }
    let suffix_start = cursor;
    if object {
        for (key, value) in next.as_object().unwrap() {
            if !seen.contains(key) {
                entries.push(format!(
                    "\n  {}: {}",
                    serde_json::to_string(key)?,
                    serde_json::to_string(value)?
                ));
            }
        }
    } else {
        for value in next.as_array().unwrap().iter().skip(index) {
            entries.push(format!("\n  {}", serde_json::to_string(value)?));
        }
    }
    let close = if object { '}' } else { ']' };
    let suffix = &text[suffix_start..text.len() - 1];
    Ok(format!(
        "{}{}{}{}",
        &text[..1],
        entries.join(","),
        suffix,
        close
    ))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstallEntry {
    pub harness: String,
    pub target_path: String,
    pub entry_locator: String,
    pub last_written_sha256: String,
}

pub fn hook_entries(harness: &str, path: &Path, doc: &Value) -> Result<Vec<InstallEntry>> {
    let mut out = Vec::new();
    if let Some(events) = doc.get("hooks").and_then(Value::as_object) {
        for (event, groups) in events {
            for (i, group) in groups
                .as_array()
                .context("hook event must be an array")?
                .iter()
                .enumerate()
            {
                let handlers = group.get("hooks").and_then(Value::as_array);
                for (j, handler) in handlers
                    .map(Vec::as_slice)
                    .unwrap_or(std::slice::from_ref(group))
                    .iter()
                    .enumerate()
                {
                    if ["command", "commandWindows", "powershell", "bash"]
                        .iter()
                        .any(|k| {
                            handler
                                .get(*k)
                                .and_then(Value::as_str)
                                .is_some_and(owned_command)
                        })
                    {
                        let group_owned = handlers.is_some_and(|hooks| {
                            hooks.iter().all(|hook| {
                                hook.get("command")
                                    .and_then(Value::as_str)
                                    .is_some_and(owned_command)
                            })
                        });
                        let fingerprint = if group_owned {
                            json!({"handler":handler,"matcher":group.get("matcher")})
                        } else {
                            handler.clone()
                        };
                        out.push(InstallEntry {
                            harness: harness.into(),
                            target_path: path.to_string_lossy().into(),
                            entry_locator: format!("{event}:{i}:{j}"),
                            last_written_sha256: sha256_bytes(
                                canonical_json(&fingerprint)?.as_bytes(),
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(out)
}

fn trusted_hash<'a>(doc: &'a toml_edit::DocumentMut, key: &str) -> Option<&'a str> {
    doc.get("hooks")?
        .get("state")?
        .get(key)?
        .get("trusted_hash")?
        .as_str()
}

fn handler_command(handler: &Value) -> Option<&str> {
    handler
        .get("commandWindows")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| handler.get("command").and_then(Value::as_str))
}

fn handler_is_owned(handler: &Value) -> bool {
    handler_command(handler).is_some_and(owned_command)
}

fn toml_state_key(key: &str) -> toml_edit::Key {
    if key.contains('\\') && !key.contains('\'') {
        if let Ok(parsed) = format!("'{key}'").parse::<toml_edit::Key>() {
            return parsed;
        }
    }
    toml_edit::Key::new(key)
}

fn ensure_codex_state_entry<'a>(
    doc: &'a mut toml_edit::DocumentMut,
    key: &str,
) -> Result<&'a mut toml_edit::Table> {
    let hooks_table = doc
        .entry("hooks")
        .or_insert_with(|| {
            let mut t = toml_edit::Table::new();
            t.set_implicit(true);
            toml_edit::Item::Table(t)
        })
        .as_table_mut()
        .context("[hooks] in Codex config.toml is not a table")?;
    let state_table = hooks_table
        .entry("state")
        .or_insert_with(|| {
            let mut t = toml_edit::Table::new();
            t.set_implicit(true);
            toml_edit::Item::Table(t)
        })
        .as_table_mut()
        .context("[hooks.state] in Codex config.toml is not a table")?;
    if !state_table.contains_key(key) {
        state_table.insert_formatted(&toml_state_key(key), toml_edit::Item::Table(toml_edit::Table::new()));
    }
    state_table
        .get_mut(key)
        .and_then(toml_edit::Item::as_table_mut)
        .context("Codex [hooks.state.<key>] is not a table")
}

pub fn patch_codex_trust(
    config: &str,
    hooks_path: &Path,
    hooks: &Value,
) -> Result<(String, Vec<String>)> {
    let mut doc = config.parse::<toml_edit::DocumentMut>()?;
    let mut keys = Vec::new();
    for (event, groups) in hooks
        .get("hooks")
        .and_then(Value::as_object)
        .context("missing Codex hooks")?
    {
        for (i, group) in groups
            .as_array()
            .context("invalid Codex groups")?
            .iter()
            .enumerate()
        {
            for (j, handler) in group
                .get("hooks")
                .and_then(Value::as_array)
                .context("invalid Codex handlers")?
                .iter()
                .enumerate()
            {
                if !handler_is_owned(handler) {
                    continue;
                }
                let key = format!("{}:{}:{i}:{j}", hooks_path.display(), codex_event(event)?);
                let hash = codex_hook_trusted_hash(event, group, handler)?;
                if trusted_hash(&doc, &key) != Some(hash.as_str()) {
                    let entry = ensure_codex_state_entry(&mut doc, &key)?;
                    entry["trusted_hash"] = toml_edit::value(hash);
                }
                keys.push(key);
            }
        }
    }
    Ok((doc.to_string(), keys))
}

pub fn codex_trust_drift(config: &str, hooks_path: &Path, hooks: &Value) -> Result<Vec<String>> {
    let doc = config.parse::<toml_edit::DocumentMut>()?;
    let mut drift = Vec::new();
    for (event, groups) in hooks
        .get("hooks")
        .and_then(Value::as_object)
        .context("missing Codex hooks")?
    {
        for (i, group) in groups
            .as_array()
            .context("invalid Codex groups")?
            .iter()
            .enumerate()
        {
            for (j, handler) in group
                .get("hooks")
                .and_then(Value::as_array)
                .context("invalid Codex handlers")?
                .iter()
                .enumerate()
            {
                if !handler_is_owned(handler) {
                    continue;
                }
                let key = format!("{}:{}:{i}:{j}", hooks_path.display(), codex_event(event)?);
                let hash = codex_hook_trusted_hash(event, group, handler)?;
                if trusted_hash(&doc, &key) != Some(hash.as_str()) {
                    drift.push(key);
                }
            }
        }
    }
    Ok(drift)
}

pub fn deploy_binary(source: &Path, dest: &Path) -> Result<()> {
    if source == dest || (dest.exists() && source.canonicalize()? == dest.canonicalize()?) {
        bail!("source and destination binaries must differ");
    }
    let parent = dest.parent().context("binary destination has no parent")?;
    fs::create_dir_all(parent)?;
    let name = dest
        .file_name()
        .context("binary destination has no filename")?
        .to_string_lossy();
    let nonce = uuid::Uuid::new_v4().simple().to_string();
    let new = dest.with_file_name(format!("{name}.new.{nonce}"));
    let old = dest.with_file_name(format!("{name}.old.{}.{nonce}", std::process::id()));
    fs::copy(source, &new)?;
    fs::OpenOptions::new().write(true).open(&new)?.sync_all()?;
    if dest.exists() {
        if let Err(error) = fs::rename(dest, &old) {
            let _ = fs::remove_file(&new);
            return Err(error.into());
        }
    }
    if let Err(error) = fs::rename(&new, dest) {
        if old.exists() {
            fs::rename(&old, dest)
                .context("restoring active executable after deployment failure")?;
        }
        let _ = fs::remove_file(&new);
        return Err(error.into());
    }
    if old.exists() {
        let _ = fs::remove_file(old);
    }
    for entry in fs::read_dir(parent)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with(&format!("{name}.old."))
            && entry.file_type()?.is_file()
        {
            let _ = fs::remove_file(entry.path());
        }
    }
    Ok(())
}

pub fn write_backed_up(path: &Path, next: &str) -> Result<()> {
    if path.exists() {
        let old = fs::read_to_string(path)?;
        if old == next {
            return Ok(());
        }
        let bak_name = format!(
            "{}.bak",
            path.file_name()
                .context("target path has no filename")?
                .to_string_lossy()
        );
        atomic_write_string(&path.with_file_name(bak_name), &old)?;
    }

    atomic_write_string(path, next)
}

pub fn installation_health(home: &Path, db: &Path, release: &Path) -> Result<Value> {
    let fts = crate::catalog::fts_self_test().is_ok();
    let catalog_rows: Result<i64> = (|| {
        let conn = crate::catalog::open_read_only(db)?;
        Ok(conn.query_row("SELECT count(*) FROM skill_catalog", [], |r| r.get(0))?)
    })();
    let hooks_path = home.join(".codex").join("hooks.json");
    let trust: Result<Vec<String>> = (|| {
        let config = fs::read_to_string(home.join(".codex").join("config.toml"))?;
        let hooks = serde_json::from_str(&fs::read_to_string(&hooks_path)?)?;
        codex_trust_drift(&config, &hooks_path, &hooks)
    })();
    let copilot: Result<bool> = (|| {
        let hooks: Value = serde_json::from_str(&fs::read_to_string(
            home.join(".copilot")
                .join("hooks")
                .join("raven-skillpack.json"),
        )?)?;
        Ok(hooks["hooks"]["preCompact"].is_array()
            && hooks["hooks"]["postToolUse"].is_array()
            && hooks["hooks"].get("PreCompact").is_none())
    })();
    let resolved_release = crate::builder::resolve_release_dir(release)?;
    let abs_release = if resolved_release.is_absolute() {
        resolved_release.clone()
    } else {
        fs::canonicalize(&resolved_release).unwrap_or_else(|_| {
            std::env::current_dir()
                .map(|cwd| cwd.join(&resolved_release))
                .unwrap_or(resolved_release.clone())
        })
    };
    let pointer = abs_release
        .parent()
        .context("release has no parent")?
        .join("current");
    let pointer_ok = pointer.join("release_pointer.json").exists()
        && crate::builder::resolve_release_dir(&pointer).ok() == Some(resolved_release);
    let hermes: Result<bool> = (|| {
        let hermes_path = home.join(".hermes").join("config.yaml");
        let yaml = fs::read_to_string(&hermes_path)?;
        let owned = crate::hermes_yaml::owned_entries(&hermes_path, &yaml)?;
        let pointer_norm = pointer.to_string_lossy().replace('\\', "/").to_lowercase();
        let mut commands = BTreeMap::new();
        let mut found_events = std::collections::HashSet::new();
        let mut command_by_event: BTreeMap<String, String> = BTreeMap::new();
        for entry in &owned {
            if let Some(event) = entry.entry_locator.split(':').next() {
                found_events.insert(event.to_string());
            }
        }
        // Extract actual command strings per hooks.<event> by walking hooks section once.
        let mut in_hooks = false;
        let mut cur_event: Option<String> = None;
        for line in yaml.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let indent = line.len() - line.trim_start_matches(' ').len();
            let code = trimmed.split('#').next().unwrap_or("").trim();
            if indent == 0 {
                in_hooks = code == "hooks:";
                cur_event = None;
                continue;
            }
            if !in_hooks {
                continue;
            }
            if indent == 2 {
                cur_event = code.strip_suffix(':').map(|s| s.trim().to_string());
                continue;
            }
            if let (Some(ev), Some(rest)) = (cur_event.as_ref(), trimmed.strip_prefix("- ")) {
                if let Some((k, v)) = rest.split_once(':') {
                    if k.trim() == "command" {
                        let raw_val = v.trim();
                        let unquoted = if raw_val.starts_with('"') && raw_val.ends_with('"') {
                            serde_json::from_str::<String>(raw_val)
                                .unwrap_or_else(|_| raw_val.to_string())
                        } else if raw_val.starts_with('\'') && raw_val.ends_with('\'') && raw_val.len() >= 2 {
                            raw_val[1..raw_val.len() - 1].replace("''", "'")
                        } else {
                            raw_val.to_string()
                        };
                        if owned_command(&unquoted) {
                            command_by_event.insert(ev.clone(), unquoted);
                        }
                    }
                }
            }
        }
        for event in [
            "pre_llm_call",
            "pre_tool_call",
            "post_tool_call",
            "post_compaction",
        ] {
            if !found_events.contains(event) {
                return Ok(false);
            }
            let Some(cmd) = command_by_event.get(event) else {
                return Ok(false);
            };
            let cmd_norm = cmd.replace('\\', "/").to_lowercase();
            if !cmd_norm.contains(&format!("hook hermes {event} "))
                || !cmd_norm.contains(&pointer_norm)
            {
                return Ok(false);
            }
            // Running the preserving patcher also rejects aliases and duplicate keys.
            commands.insert(
                event.to_string(),
                format!("raven-skillpack hook hermes {event}"),
            );
        }
        crate::hermes_yaml::patch(&yaml, &commands)?;
        Ok(true)
    })();
    let ok = fts
        && catalog_rows.as_ref().is_ok_and(|n| *n > 0)
        && trust.as_ref().is_ok_and(Vec::is_empty)
        && copilot.as_ref().is_ok_and(|v| *v)
        && pointer_ok
        && hermes.as_ref().is_ok_and(|v| *v);
    fn result<T: Serialize>(v: Result<T>) -> Value {
        match v {
            Ok(value) => json!({"value":value}),
            Err(error) => json!({"error":error.to_string()}),
        }
    }
    Ok(
        json!({"ok":ok,"fts5":fts,"catalog":result(catalog_rows),"codex_trust":result(trust),
            "copilot_events":result(copilot),"current_pointer":pointer_ok,"hermes":result(hermes)}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_untouched_json_slices() {
        let original = "{\n \"other\" : { \"command\" : \"echo context-mode\", \"n\":1 },\n \"hooks\": {\"PreToolUse\": []}\n}\n";
        let mut next: Value = serde_json::from_str(original).unwrap();
        next["hooks"]["PostToolUse"] =
            json!([{"command":"raven-skillpack hook codex PostToolUse"}]);
        let patched = patch_json(original, &next).unwrap();
        assert!(patched.contains("\"other\" : { \"command\" : \"echo context-mode\", \"n\":1 }"));
        assert_eq!(serde_json::from_str::<Value>(&patched).unwrap(), next);
        assert_eq!(patch_json(&patched, &next).unwrap(), patched);
    }

    #[test]
    fn toml_only_patches_raven_trust() {
        let original = "# keep\n[hooks.state.'everos:pre_tool_use:0:0']\ntrusted_hash = 'modified' # keep this\n\n[hooks.state.'everos:post_tool_use:0:0']\ntrusted_hash = 'modified'\n";
        let hooks = json!({"hooks":{"PreToolUse":[{"matcher":"","hooks":[{"type":"command","command":"raven-skillpack hook codex PreToolUse","timeout":5}]}]}});
        let (patched, _) =
            patch_codex_trust(original, Path::new("C:\\fixture\\hooks.json"), &hooks).unwrap();
        assert!(patched.starts_with(original), "{patched}");
        assert!(
            codex_trust_drift(&patched, Path::new("C:\\fixture\\hooks.json"), &hooks)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            patch_codex_trust(&patched, Path::new("C:\\fixture\\hooks.json"), &hooks)
                .unwrap()
                .0,
            patched
        );
    }

    #[test]
    fn codex_hash_matches_independent_canonical_json_goldens() {
        let cases = [
            (
                "UserPromptSubmit",
                json!({"matcher":""}),
                json!({"type":"command","command":"raven-skillpack hook codex UserPromptSubmit","timeout":5}),
                "sha256:dea6be07565e304e7dd120c2758c19367fb8308041c615a3f07612782c62f9e9",
            ),
            (
                "PreToolUse",
                json!({"matcher":""}),
                json!({"type":"command","command":"raven-skillpack hook codex PreToolUse","timeout":5}),
                "sha256:c97d0324ca78e4dd3df0b6867fa8eda1a3ec97d598c9be0712a50a9a106b53af",
            ),
            (
                "PreToolUse",
                json!({"matcher":""}),
                json!({"type":"command","command":"raven-skillpack hook codex PreToolUse"}),
                "sha256:6cd2ac260928605a438742ad77485d702195ef6b5544940f5806f6ef1c7e83c5",
            ),
            (
                "SessionStart",
                json!({"matcher":"startup|clear|compact"}),
                json!({"type":"command","command":"ignored unix command","commandWindows":"\"C:\\fixture\\raven-skillpack.exe\" hook codex SessionStart","timeout":5}),
                "sha256:08b5900a5ee09eb67605975cf64cb4431aed3f1167acd65e893e52a9ae950db3",
            ),
        ];
        for (event, group, handler, expected) in cases {
            assert_eq!(
                codex_hook_trusted_hash(event, &group, &handler).unwrap(),
                expected
            );
        }
    }
}
