//! Data contracts, token estimation, hashing, frontmatter parsing, and workflow entrypoints.

use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const UNIVERSAL_STARTUP_CEILING: usize = 6_144;
pub const CODING_STARTUP_CEILING: usize = 7_168;
pub const OVERSIZED_SKILL_TOKENS: usize = 2_048;
pub const TURN_MAX_SKILLS: usize = 3;
pub const TURN_MAX_TOKENS: usize = 2_500;
pub const STAGE_C_TIMEOUT_MS: u64 = 2_000;
pub const STAGE_C_CONFIDENCE_THRESHOLD: f64 = 0.85;

pub const TIER0_UNIVERSAL: &[&str] = &[
    "caveman",
    "i-have-adhd",
    "ponytail",
    "surgical-patch",
    "verify-and-stop",
];

pub const TIER0_CODING: &[&str] = &["codebase-memory-mcp", "trail-code"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PackCategory {
    Universal,
    Coding,
    Extra,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefFileEntry {
    pub rel_path: String,
    pub abs_path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestSkill {
    pub id: String,
    pub name: String,
    pub category: PackCategory,
    pub tier: u8,
    pub source_dir: String,
    pub skill_md_path: String,
    pub sha256: String,
    pub bytes: u64,
    pub tokens: usize,
    pub description: String,
    pub directive: String,
    pub triggers: Vec<String>,
    pub headings: Vec<String>,
    pub opening_body: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow_entrypoint: Option<String>,
    #[serde(default)]
    pub references: Vec<RefFileEntry>,
    #[serde(default)]
    pub gated_tool_classes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillPackManifest {
    pub schema_version: u32,
    pub universal_dir: String,
    pub coding_dir: String,
    pub skills: Vec<ManifestSkill>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub schema_version: u32,
    pub pack_digest: String,
    pub universal_startup_tokens: usize,
    pub coding_startup_tokens: usize,
    pub universal_startup_ceiling: usize,
    pub coding_startup_ceiling: usize,
    pub skill_count: usize,
    pub tier0_count: usize,
    pub tier1_count: usize,
    pub skills: Vec<ManifestSkill>,
    pub artifacts: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorTarget {
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub max_bytes: Option<u64>,
    #[serde(default)]
    pub expected_pack_digest: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteRequest {
    pub runtime: String,
    pub session_id: String,
    pub turn_id: String,
    #[serde(default)]
    pub context_epoch: i64,
    #[serde(default)]
    pub pack_digest: String,
    #[serde(default = "default_profile")]
    pub profile: String,
    pub prompt: String,
    #[serde(default)]
    pub explicit_ids: Vec<String>,
    #[serde(default)]
    pub extra_catalog_dirs: Vec<String>,
    #[serde(default = "default_origin")]
    pub origin: String,
    #[serde(default)]
    pub confidence_threshold: Option<f64>,
}

fn default_profile() -> String {
    "coding".to_string()
}

fn default_origin() -> String {
    "USER".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectedSkillSummary {
    pub id: String,
    pub digest: String,
    pub tokens: usize,
    pub mode: String,
    pub confidence: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequiredRef {
    pub skill_id: String,
    pub rel_path: String,
    pub abs_path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteResponse {
    pub pack_digest: String,
    pub context_epoch: i64,
    pub rendered_block: String,
    pub selected_skills: Vec<SelectedSkillSummary>,
    pub required_refs: Vec<RequiredRef>,
    pub deferred_skills: Vec<String>,
    pub stage: String,
    pub stage_b_reason: String,
    pub stage_c_called: bool,
    pub stage_c_fallback: bool,
    pub latency_ms: f64,
    pub tokens: usize,
}

pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut ascii = 0usize;
    let mut non_ascii = 0usize;
    for ch in text.chars() {
        if (ch as u32) < 128 {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
    }
    ((ascii as f64 / 4.0) + (non_ascii as f64 / 1.5)).ceil() as usize
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

pub fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let len = data.len() as u64;
    Ok((sha256_bytes(&data), len))
}

pub fn parse_frontmatter(raw: &str) -> (Option<String>, String, String, Vec<String>) {
    let fm_re = frontmatter_re();
    let (fm_text, body) = if let Some(cap) = fm_re.captures(raw) {
        (cap.get(1).map(|m| m.as_str()).unwrap_or(""), cap.get(2).map(|m| m.as_str()).unwrap_or(""))
    } else {
        ("", raw)
    };

    let mut name: Option<String> = None;
    let mut description = String::new();
    let mut tags: Vec<String> = Vec::new();

    if !fm_text.is_empty() {
        let lines: Vec<&str> = fm_text.lines().collect();
        let mut i = 0usize;
        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("name:") {
                let v = strip_yaml_quotes(rest.trim());
                if !v.is_empty() {
                    name = Some(v);
                }
            } else if let Some(rest) = trimmed.strip_prefix("description:") {
                let r = rest.trim();
                if r == "|" || r == ">" || r == "|-" || r == ">-" || r.is_empty() {
                    let mut buf = Vec::new();
                    i += 1;
                    while i < lines.len() {
                        let l = lines[i];
                        if l.starts_with(' ') || l.starts_with('\t') || l.trim().is_empty() {
                            if !l.trim().is_empty() {
                                buf.push(l.trim());
                            }
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    description = buf.join(" ");
                    continue;
                } else {
                    description = strip_yaml_quotes(r);
                }
            } else if let Some(rest) = trimmed
                .strip_prefix("tags:")
                .or_else(|| trimmed.strip_prefix("triggers:"))
            {
                let r = rest.trim();
                if r.is_empty() {
                    i += 1;
                    while i < lines.len() {
                        let l = lines[i];
                        if l.starts_with(' ') || l.starts_with('\t') {
                            let item_trim = l.trim();
                            if let Some(after_dash) = item_trim.strip_prefix('-') {
                                let cleaned = strip_yaml_quotes(after_dash.trim());
                                if !cleaned.is_empty() {
                                    tags.push(cleaned);
                                }
                            }
                            i += 1;
                        } else if l.trim().is_empty() {
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    continue;
                }
                let r = r.trim_start_matches('[').trim_end_matches(']');
                for item in r.split(',') {
                    let cleaned = strip_yaml_quotes(item.trim());
                    if !cleaned.is_empty() {
                        tags.push(cleaned);
                    }
                }
            }
            i += 1;
        }
    }

    if description.is_empty() {
        for line in body.lines() {
            let t = line.trim();
            if !t.is_empty() && !t.starts_with('#') && !t.starts_with("```") {
                description = t.chars().take(260).collect();
                break;
            }
        }
    }

    (name, description, body.trim().to_string(), tags)
}

fn strip_yaml_quotes(s: &str) -> String {
    let s = s.trim();
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn frontmatter_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\z").unwrap())
}

pub fn extract_headings(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in body.lines() {
        let t = line.trim();
        if t.starts_with("# ") || t.starts_with("## ") || t.starts_with("### ") {
            let h = t.trim_start_matches('#').trim();
            if !h.is_empty() {
                out.push(h.to_string());
                if out.len() >= 20 {
                    break;
                }
            }
        }
    }
    out
}

pub fn extract_opening_body(body: &str) -> String {
    let mut acc = String::new();
    let mut char_count = 0usize;
    let mut words = 0usize;
    for line in body.lines() {
        if !acc.is_empty() {
            acc.push('\n');
            char_count += 1;
        }
        acc.push_str(line);
        char_count += line.chars().count();
        words += line.split_whitespace().count();
        if words >= 180 || char_count >= 1600 {
            break;
        }
    }
    acc
}

pub fn collect_references(skill_dir: &Path) -> Result<Vec<RefFileEntry>> {
    let refs_dir = skill_dir.join("references");
    if !refs_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    collect_files_recursive(&refs_dir, &refs_dir, &mut files)?;
    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(files)
}

fn collect_files_recursive(base: &Path, dir: &Path, out: &mut Vec<RefFileEntry>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(base, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(base)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let (sha256, bytes) = sha256_file(&path)?;
            out.push(RefFileEntry {
                rel_path: format!("references/{}", rel),
                abs_path: path.to_string_lossy().to_string(),
                sha256,
                bytes,
            });
        }
    }
    Ok(())
}

pub fn default_gated_tool_classes(skill_id: &str) -> Vec<String> {
    match skill_id {
        "ship" => vec!["gh pr create".into(), "gh pr merge".into(), "git push".into()],
        "worktrunk" => vec!["git worktree add".into(), "wt switch".into()],
        "desloppify" => vec!["desloppify".into()],
        "archify" | "diagram-design" | "visual-explainer" => vec!["diagram_export".into()],
        _ => Vec::new(),
    }
}

pub fn reviewed_directive(skill_id: &str, description: &str) -> String {
    match skill_id {
        "andrej-karpathy-skills" => "LLM Wiki / persistent personal knowledge base: ingest sources, maintain wiki index/log, lint cross-links.".into(),
        "archify" => "Validated standalone HTML architecture/workflow/sequence/ERD/state/class diagrams with deterministic layout checks.".into(),
        "autonomous-delivery" => "Multi-step orchestrator-worker delivery: plan, execute, verify with objective gates before reporting done.".into(),
        "context-mode" => "Sandbox large outputs and web fetches via context-mode tools to keep main context window small.".into(),
        "humanizer" => "Remove AI-writing tells, inflated tropes, and boilerplate prose; preserve meaning and concrete voice.".into(),
        "leanrea" => "Reverse-engineer binaries, Electron/asar bundles, PE/ELF/WASM/APK/SQLite artifacts using native disassemblers/inspectors.".into(),
        "thinking-model-router" => "Route complex reasoning to structured mental models (pre-mortem, TRIZ, Kepner-Tregoe, 5 Whys, systems, red-team).".into(),
        "token-optimizer" => "Audit and optimize LLM token spend, prompt caching, model routing, and context compaction.".into(),
        "desloppify" => "Scan repository for technical debt, dead code, duplication, and code-health regressions via desloppify.".into(),
        "diagram-design" => "Create branded enterprise/technical diagrams (.drawio/.excalidraw/PlantUML/SVG) with geometry verification.".into(),
        "floorplan" => "Build architectural module/dependency floorplan map before multi-file edits or contract refactors.".into(),
        "repomix" => "Pack repository slices into AI-readable bundles with repomix for cross-repo or whole-codebase review.".into(),
        "repowise" => "Query local git/AST risk, symbol blast radius, ownership, health, and dead code via repowise MCP/CLI.".into(),
        "ship" => "End-to-end ship workflow: worktree check, tests, commit, fork PR with E2E evidence, merge, sync, deploy.".into(),
        "understand-anything" => "Analyze unfamiliar codebase into interactive knowledge graph of modules, entrypoints, and call flows.".into(),
        "visual-explainer" => "Generate interactive HTML visual explainers for plans, diffs, architecture recaps, and state machines.".into(),
        "worktrunk" => "Manage isolated Git worktrees, branch creation, hooks, and cleanup using the `wt` Worktrunk CLI.".into(),
        _ => {
            let clean: String = description.split_whitespace().collect::<Vec<_>>().join(" ");
            clean.chars().take(160).collect()
        }
    }
}

pub fn reviewed_workflow_entrypoint(
    skill_id: &str,
    skill_md_path: &str,
    description: &str,
    headings: &[String],
    refs: &[RefFileEntry],
) -> String {
    let core = match skill_id {
        "ship" => concat!(
            "## Workflow Entrypoint: ship\n",
            "1. Confirm isolated branch/worktree (never uncommitted on main) and run full verification tests.\n",
            "2. Review diff, commit cleanly (Conventional Commits, ASCII-only), push to fork (`origin`).\n",
            "3. Open fork PR (`gh pr create`) with exact E2E/test evidence; gate PR creation/merge on explicit authorization.\n",
            "4. Merge only after checks pass, sync `upstream`, pull local, deploy if applicable, then offer upstream PR."
        ).to_string(),
        "worktrunk" => concat!(
            "## Workflow Entrypoint: worktrunk (`wt`)\n",
            "1. Prefer `wt switch -c <branch>` over `git worktree add` for task isolation.\n",
            "2. Inspect active worktrees with `wt list`; honor repository hook approval prompts.\n",
            "3. Verify tests inside the active worktree before merging or cleaning up with `wt remove`."
        ).to_string(),
        "floorplan" => concat!(
            "## Workflow Entrypoint: floorplan\n",
            "1. Map affected modules, shared contracts, data flows, and test boundaries before editing.\n",
            "2. Produce concise architectural plan naming files, interface deltas, and verification gates.\n",
            "3. Generate HTML map artifacts only when requested inside authorized task scope."
        ).to_string(),
        "diagram-design" => concat!(
            "## Workflow Entrypoint: diagram-design\n",
            "1. Select diagram family (architecture, delta, sequence, state, ERD, flow) and read matching reference spec.\n",
            "2. Author structured diagram source with consistent palette/labels; run `scripts/self_check.py` and `scripts/verify_geometry.py`.\n",
            "3. Export PNG/SVG via `scripts/export_png.py` and inspect visual layout before delivery."
        ).to_string(),
        "archify" => concat!(
            "## Workflow Entrypoint: archify\n",
            "1. Ground every node/edge in real repo paths or spec facts; choose layout (architecture, sequence, flow, state, ERD).\n",
            "2. Render standalone validated HTML diagram using archify templates and verify zero overlaps/clipping."
        ).to_string(),
        "visual-explainer" => concat!(
            "## Workflow Entrypoint: visual-explainer\n",
            "1. Pick explainer mode (architecture, visual plan, diff review, recap, state machine) and read matching kit template.\n",
            "2. Build self-contained figure-first HTML backed by verified code facts and render checks."
        ).to_string(),
        "understand-anything" => concat!(
            "## Workflow Entrypoint: understand-anything\n",
            "1. Map top-level packages, entrypoints, runtime boundaries, and key call graphs before deep reads.\n",
            "2. Summarize module responsibilities, dependencies, and risk hotspots with exact file:line citations."
        ).to_string(),
        "desloppify" => concat!(
            "## Workflow Entrypoint: desloppify\n",
            "1. Run `desloppify` scan against target scope to enumerate dead code, complexity, and duplication findings.\n",
            "2. Prioritize safe structural cleanups; re-run scan and tests to confirm net health improvement."
        ).to_string(),
        "autonomous-delivery" => concat!(
            "## Workflow Entrypoint: autonomous-delivery\n",
            "1. Decompose goal into verifiable milestones with explicit acceptance checks.\n",
            "2. Execute end-to-end, diagnose failures before escalating, and stop only after objective verification passes."
        ).to_string(),
        "humanizer" => concat!(
            "## Workflow Entrypoint: humanizer\n",
            "1. Strip AI clichés, filler transitions, forced rule-of-three lists, and generic hedging.\n",
            "2. Preserve exact technical claims, citations, numbers, and code; rewrite in direct concrete prose."
        ).to_string(),
        "token-optimizer" => concat!(
            "## Workflow Entrypoint: token-optimizer\n",
            "1. Measure prompt/cache/tool token breakdown first; target largest stable-prefix and per-turn savings.\n",
            "2. Apply tiered loading, compaction thresholds, and model-routing budgets without sacrificing accuracy."
        ).to_string(),
        "andrej-karpathy-skills" => concat!(
            "## Workflow Entrypoint: andrej-karpathy-skills (LLM Wiki)\n",
            "1. Ingest raw sources into curated wiki pages, update `index.md` and `log.md`, and cross-link entities.\n",
            "2. Run periodic lint passes for contradictions, orphan pages, and stale claims."
        ).to_string(),
        "leanrea" => concat!(
            "## Workflow Entrypoint: leanrea\n",
            "1. Triage artifact format first (PE/ELF/Mach-O/asar/WASM/APK/SQLite) using non-destructive inspection tools.\n",
            "2. Extract strings, symbols, imports, and control flow systematically; verify hypotheses against binary offsets."
        ).to_string(),
        _ => {
            let mut s = format!("## Workflow Entrypoint: {}\n{}\n", skill_id, description);
            if !headings.is_empty() {
                s.push_str("Key sections: ");
                s.push_str(&headings.iter().take(6).cloned().collect::<Vec<_>>().join(" | "));
            }
            s
        }
    };

    let mut out = core;
    out.push_str(&format!("\nFull manual: `{}`", skill_md_path));
    if !refs.is_empty() {
        out.push_str("\nReferences:");
        for r in refs.iter().take(6) {
            out.push_str(&format!(
                "\n- `{}` (sha256:{})",
                r.abs_path,
                &r.sha256[..12.min(r.sha256.len())]
            ));
        }
        if refs.len() > 6 {
            out.push_str(&format!("\n- ... +{} more reference files", refs.len() - 6));
        }
    }
    out
}

pub fn build_manifest_from_dirs(universal_dir: &Path, coding_dir: &Path) -> Result<SkillPackManifest> {
    let mut skills = Vec::new();
    scan_pack_dir(universal_dir, PackCategory::Universal, &mut skills)?;
    scan_pack_dir(coding_dir, PackCategory::Coding, &mut skills)?;
    skills.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(SkillPackManifest {
        schema_version: 1,
        universal_dir: universal_dir.to_string_lossy().to_string(),
        coding_dir: coding_dir.to_string_lossy().to_string(),
        skills,
    })
}

fn scan_pack_dir(dir: &Path, cat: PackCategory, out: &mut Vec<ManifestSkill>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("reading skill directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();

    for skill_dir in entries {
        let skill_md = skill_dir.join("SKILL.md");
        if !skill_md.is_file() {
            continue;
        }
        let dir_name = skill_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        let raw = fs::read_to_string(&skill_md)
            .with_context(|| format!("reading {}", skill_md.display()))?;
        let (sha256, bytes) = sha256_file(&skill_md)?;
        let tokens = estimate_tokens(&raw);
        let (fm_name, description, body, mut triggers) = parse_frontmatter(&raw);
        let id = dir_name.clone();
        let name = fm_name.unwrap_or_else(|| dir_name.clone());
        let headings = extract_headings(&body);
        let opening_body = extract_opening_body(&body);
        let references = collect_references(&skill_dir)?;

        let tier = match cat {
            PackCategory::Universal => {
                if TIER0_UNIVERSAL.contains(&id.as_str()) {
                    0
                } else {
                    1
                }
            }
            PackCategory::Coding => {
                if TIER0_CODING.contains(&id.as_str()) {
                    0
                } else {
                    1
                }
            }
            PackCategory::Extra => 1,
        };

        for extra_t in extra_triggers_for(&id) {
            triggers.push((*extra_t).to_string());
        }
        triggers.sort();
        triggers.dedup();

        let directive = reviewed_directive(&id, &description);
        let workflow_entrypoint = if tier == 1 && tokens > OVERSIZED_SKILL_TOKENS {
            Some(reviewed_workflow_entrypoint(
                &id,
                &skill_md.to_string_lossy(),
                &description,
                &headings,
                &references,
            ))
        } else {
            None
        };

        out.push(ManifestSkill {
            id: id.clone(),
            name,
            category: cat.clone(),
            tier,
            source_dir: skill_dir.to_string_lossy().to_string(),
            skill_md_path: skill_md.to_string_lossy().to_string(),
            sha256,
            bytes,
            tokens,
            description,
            directive,
            triggers,
            headings,
            opening_body,
            workflow_entrypoint,
            references,
            gated_tool_classes: default_gated_tool_classes(&id),
        });
    }
    Ok(())
}

pub fn scan_extra_catalog_dir(dir: &Path) -> Vec<ManifestSkill> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return out;
    };
    let mut entries: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();

    for skill_dir in entries {
        let skill_md = skill_dir.join("SKILL.md");
        if !skill_md.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&skill_md) else {
            continue;
        };
        let bytes = raw.len() as u64;
        let mut hasher = Sha256::new();
        hasher.update(raw.as_bytes());
        let sha256 = hex::encode(hasher.finalize());
        let dir_name = skill_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        let tokens = estimate_tokens(&raw);
        let (fm_name, description, body, triggers) = parse_frontmatter(&raw);
        let headings = extract_headings(&body);
        let opening_body = extract_opening_body(&body);
        let directive = reviewed_directive(&dir_name, &description);

        out.push(ManifestSkill {
            id: dir_name.clone(),
            name: fm_name.unwrap_or(dir_name),
            category: PackCategory::Extra,
            tier: 1,
            source_dir: skill_dir.to_string_lossy().to_string(),
            skill_md_path: skill_md.to_string_lossy().to_string(),
            sha256,
            bytes,
            tokens,
            description,
            directive,
            triggers,
            headings,
            opening_body,
            workflow_entrypoint: None,
            references: Vec::new(),
            gated_tool_classes: Vec::new(),
        });
    }
    out
}

fn extra_triggers_for(id: &str) -> &'static [&'static str] {
    match id {
        "ship" => &["ship", "fork pr", "merge pr", "deploy", "upstream pr", "land changes"],
        "worktrunk" => &["worktree", "wt switch", "git worktree", "isolated branch", "worktrunk"],
        "repowise" => &["repowise", "blast radius", "change risk", "code health", "dead code", "churn"],
        "floorplan" => &["floorplan", "module map", "dependency map", "architecture plan"],
        "desloppify" => &["desloppify", "tech debt", "technical debt", "slop scan"],
        "archify" => &["archify", "architecture diagram", "sequence diagram", "erd diagram"],
        "diagram-design" => &["diagram", "drawio", "excalidraw", "plantuml", "flowchart"],
        "visual-explainer" => &["visual explainer", "diff review html", "project recap", "state machine replay"],
        "understand-anything" => &["understand codebase", "knowledge graph", "onboard codebase"],
        "repomix" => &["repomix", "pack codebase", "single file bundle"],
        "humanizer" => &["humanize", "de-ai", "remove ai tells", "natural prose"],
        "leanrea" => &["reverse engineer", "disassemble", "asar", "pe binary", "elf binary", "wasm inspect"],
        "thinking-model-router" => &["pre-mortem", "premortem", "triz", "kepner-tregoe", "five whys", "red team", "first principles"],
        "token-optimizer" => &["token spend", "prompt cache", "reduce tokens", "token optimization"],
        "andrej-karpathy-skills" => &["llm wiki", "personal wiki", "karpathy wiki", "knowledge base"],
        "autonomous-delivery" => &["autonomous delivery", "orchestrator worker", "end to end delivery"],
        "context-mode" => &["context mode", "sandbox output", "compress tool output"],
        _ => &[],
    }
}
