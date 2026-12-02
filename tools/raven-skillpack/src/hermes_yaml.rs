//! A deliberately narrow Hermes hooks-list patcher preserving all unrelated lines.

use crate::install::owned_command;
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, HashSet};

fn indentation(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

fn yaml_string(value: &str) -> Result<String> {
    let value = value.trim();
    if value.starts_with('"') {
        Ok(serde_json::from_str(value).context("unsupported YAML command quoting")?)
    } else if value.starts_with('\'') && value.ends_with('\'') {
        Ok(value[1..value.len() - 1].replace("''", "'"))
    } else if value.starts_with(['|', '>']) {
        bail!("block-scalar hook commands require manual migration")
    } else {
        Ok(value.split(" #").next().unwrap_or("").trim().to_string())
    }
}

pub fn owned_entries(
    path: &std::path::Path,
    original: &str,
) -> Result<Vec<crate::install::InstallEntry>> {
    let lines: Vec<&str> = original.lines().collect();
    let mut event = "";
    let mut in_hooks = false;
    let mut index = 0;
    let mut entries = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if indentation(line) == 0 && !trimmed.is_empty() && !trimmed.starts_with('#') {
            in_hooks = line.split('#').next().unwrap_or("").trim_end() == "hooks:";
        }
        if !in_hooks {
            i += 1;
            continue;
        }
        let uncommented = line.split('#').next().unwrap_or("").trim();
        if indentation(line) == 2 && uncommented.ends_with(':') {
            event = uncommented.trim_end_matches(':');
            index = 0;
        }
        if indentation(line) == 4 && trimmed.starts_with("- ") {
            let end = (i + 1..lines.len())
                .find(|j| {
                    !lines[*j].trim().is_empty()
                        && !lines[*j].trim_start().starts_with('#')
                        && indentation(lines[*j]) <= 4
                })
                .unwrap_or(lines.len());
            let mut fields = BTreeMap::new();
            for line in &lines[i..end] {
                let trimmed = line.trim().trim_start_matches("- ");
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let (key, value) = trimmed
                    .split_once(':')
                    .context("invalid Hermes hook field")?;
                fields.insert(key, yaml_string(value)?);
            }
            if fields.get("command").is_some_and(|c| owned_command(c)) {
                entries.push(crate::install::InstallEntry {
                    harness: "hermes".into(),
                    target_path: path.to_string_lossy().into(),
                    entry_locator: format!("{event}:{index}"),
                    last_written_sha256: crate::types::sha256_bytes(
                        serde_json::to_string(&fields)?.as_bytes(),
                    ),
                });
            }
            index += 1;
            i = end;
        } else {
            i += 1;
        }
    }
    Ok(entries)
}

pub fn patch(original: &str, commands: &BTreeMap<String, String>) -> Result<String> {
    let document: serde_yaml::Value =
        serde_yaml::from_str(original).context("invalid Hermes YAML")?;
    let newline = if original.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let lines: Vec<&str> = original.split_inclusive('\n').collect();
    let starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| {
            l.split('#').next().unwrap_or("").trim_end() == "hooks:" && indentation(l) == 0
        })
        .map(|(i, _)| i)
        .collect();
    if starts.len() > 1 {
        bail!("duplicate Hermes hooks keys");
    }
    if starts.is_empty() && document.get("hooks").is_some() {
        bail!("Hermes hooks must be a block mapping");
    }
    let Some(&start) = starts.first() else {
        let mut next = original.to_string();
        if !next.is_empty() && !next.ends_with('\n') {
            next.push_str(newline);
        }
        next.push_str(&format!("hooks:{newline}"));
        for (event, command) in commands {
            next.push_str(&format!(
                "  {event}:{newline}    - command: {}{newline}      timeout: 5{newline}",
                serde_json::to_string(command)?
            ));
        }
        return Ok(next);
    };
    let end = (start + 1..lines.len())
        .find(|i| {
            let line = lines[*i];
            !line.trim().is_empty() && !line.trim_start().starts_with('#') && indentation(line) == 0
        })
        .unwrap_or(lines.len());
    reject_aliases(&lines[start..end].concat())?;
    let mut keys = HashSet::new();
    let mut events = Vec::new();
    for (i, line) in lines.iter().enumerate().take(end).skip(start + 1) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if line.contains('\t') {
            bail!("aliases, merges, and tabs in Hermes hooks require manual migration");
        }
        if indentation(line) == 2 && !trimmed.starts_with('-') {
            let code = trimmed.split('#').next().unwrap_or("").trim();
            let key = code
                .strip_suffix(':')
                .context("Hermes hook events must be block lists")?;
            if !keys.insert(key.to_string()) {
                bail!("duplicate Hermes hook event {key}");
            }
            events.push((i, key.to_string()));
        }
    }
    let mut next = lines[..start + 1].concat();
    let first = events.first().map(|(i, _)| *i).unwrap_or(end);
    next.push_str(&lines[start + 1..first].concat());
    let mut handled = HashSet::new();
    for (n, (begin, event)) in events.iter().enumerate() {
        let limit = events.get(n + 1).map(|(i, _)| *i).unwrap_or(end);
        let Some(command) = commands.get(event) else {
            next.push_str(&lines[*begin..limit].concat());
            continue;
        };
        handled.insert(event.clone());
        next.push_str(lines[*begin]);
        let items: Vec<usize> = (*begin + 1..limit)
            .filter(|i| indentation(lines[*i]) == 4 && lines[*i].trim_start().starts_with("- "))
            .collect();
        if items.is_empty()
            && lines[*begin + 1..limit]
                .iter()
                .any(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
        {
            bail!("Hermes {event} is not a supported command list");
        }
        let first = items.first().copied().unwrap_or(limit);
        next.push_str(&lines[*begin + 1..first].concat());
        let mut written = false;
        for (j, item) in items.iter().enumerate() {
            let next_start = items.get(j + 1).copied().unwrap_or(limit);
            let mut item_end = next_start;
            while item_end > *item + 1 {
                let prev = lines[item_end - 1].trim();
                if prev.is_empty() || prev.starts_with('#') {
                    item_end -= 1;
                } else {
                    break;
                }
            }
            let mut item_keys = HashSet::new();
            let mut owned = false;
            for line in &lines[*item..item_end] {
                let trimmed_raw = line.trim();
                let trimmed = trimmed_raw.strip_prefix("- ").unwrap_or(trimmed_raw).trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let Some((key, value)) = trimmed.split_once(':') else {
                    bail!("Hermes hook list entries must be mappings");
                };
                let key_trimmed = key.trim();
                if !item_keys.insert(key_trimmed) {
                    bail!("duplicate Hermes hook field {key_trimmed}");
                }
                if key_trimmed == "command" {
                    owned = owned_command(&yaml_string(value)?);
                }
            }
            if owned {
                if !written {
                    if !next.ends_with('\n') {
                        next.push_str(newline);
                    }
                    next.push_str(&format!(
                        "    - command: {}{newline}      timeout: 5{newline}",
                        serde_json::to_string(command)?
                    ));
                    written = true;
                }
                next.push_str(&lines[item_end..next_start].concat());
            } else {
                next.push_str(&lines[*item..next_start].concat());
            }
        }
        if !written {
            if !next.ends_with('\n') {
                next.push_str(newline);
            }
            next.push_str(&format!(
                "    - command: {}{newline}      timeout: 5{newline}",
                serde_json::to_string(command)?
            ));
        }
    }
    for (event, command) in commands {
        if !handled.contains(event) {
            if !next.ends_with('\n') {
                next.push_str(newline);
            }
            next.push_str(&format!(
                "  {event}:{newline}    - command: {}{newline}      timeout: 5{newline}",
                serde_json::to_string(command)?
            ));
        }
    }
    next.push_str(&lines[end..].concat());
    let _: serde_yaml::Value =
        serde_yaml::from_str(&next).context("patched Hermes YAML is invalid")?;
    Ok(next)
}

fn reject_aliases(block: &str) -> Result<()> {
    let mut quote = None;
    let mut escaped = false;
    let mut comment = false;
    let mut previous = ' ';
    let mut chars = block.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\n' {
            comment = false;
            previous = c;
            continue;
        }
        if comment {
            continue;
        }
        if let Some(q) = quote {
            if escaped {
                escaped = false;
                continue;
            }
            if q == '"' && c == '\\' {
                escaped = true;
                continue;
            }
            if c == q {
                if q == '\'' && chars.peek() == Some(&'\'') {
                    chars.next();
                } else {
                    quote = None;
                }
            }
        } else if c == '#' && previous.is_whitespace() {
            comment = true;
        } else if c == '\'' || c == '"' {
            quote = Some(c);
        } else if matches!(c, '&' | '*')
            && (previous.is_whitespace() || matches!(previous, ':' | '[' | ',' | '-'))
        {
            bail!("aliases and anchors in Hermes hooks require manual migration");
        } else if c == '<' && chars.peek() == Some(&'<') {
            bail!("YAML hook merges require manual migration");
        }
        previous = c;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_everos_comments_and_accept_setting() {
        let original = "# top\nhooks_auto_accept: true\nhooks:\n  pre_llm_call:\n    # everos stays\n    - command: 'python everos.py'\n      timeout: 7 # keep\n    - command: 'raven-skillpack hook hermes pre_llm_call --release old'\n      timeout: 2\nother: value # keep\n";
        let commands = BTreeMap::from([
            (
                "pre_llm_call".into(),
                "raven-skillpack hook hermes pre_llm_call --release current".into(),
            ),
            (
                "post_tool_call".into(),
                "raven-skillpack hook hermes post_tool_call".into(),
            ),
            (
                "post_compaction".into(),
                "raven-skillpack hook hermes post_compaction".into(),
            ),
        ]);
        let patched = patch(original, &commands).unwrap();
        assert!(patched.contains(
            "    # everos stays\n    - command: 'python everos.py'\n      timeout: 7 # keep\n"
        ));
        assert!(patched.starts_with("# top\nhooks_auto_accept: true\n"));
        assert!(patched.ends_with("other: value # keep\n"));
        assert!(!patched.contains("--release old"));
        assert_eq!(patch(&patched, &commands).unwrap(), patched);
        for text in [
            "hooks:\n  a: &anchor\n",
            "hooks:\n  a:\n  a:\n",
            "hooks:\n  <<: *anchor\n",
        ] {
            assert!(patch(text, &commands).is_err());
        }
    }

    #[test]
    fn refuses_ambiguous_unowned_hook_sections() {
        let commands = BTreeMap::from([(
            "post_tool_call".into(),
            "raven-skillpack hook hermes post_tool_call".into(),
        )]);
        for original in [
            "hooks:\n  other:\n    - command: python third.py\n      timeout: 1\n      timeout: 2\n",
            "hooks:\n  other:\n    - &anchor\n      command: python third.py\n",
            "hooks:\n  other:\n    - command: 'unterminated\n",
            "hooks: {}\n",
            "'hooks': {}\nhooks:\n",
        ] {
            assert!(patch(original,&commands).is_err(),"{original}");
        }
    }
}
