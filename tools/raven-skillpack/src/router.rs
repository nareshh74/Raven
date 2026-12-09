//! Stage A (BM25F + explicit + active recall), Stage B (clause-aware gate), Stage C fallback, and budget packing.

use crate::bm25f::Bm25fIndex;
use crate::ledger::{xml_escape, Ledger};
use crate::stage_c::call_stage_c;
use crate::types::{
    estimate_tokens, ManifestSkill, PackCategory, ReleaseManifest, RequiredRef, RouteRequest,
    RouteResponse, SelectedSkillSummary, OVERSIZED_SKILL_TOKENS, STAGE_C_CONFIDENCE_THRESHOLD,
    STAGE_C_TIMEOUT_MS, TURN_MAX_SKILLS, TURN_MAX_TOKENS,
};
use anyhow::{Context, Result};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub enum StageBDecision {
    Skip { reason: String },
    FastPath { skills: Vec<(String, f64, String)>, reason: String },
    Ambiguous { reason: String, rule_hints: Vec<(String, f64, String)> },
}

pub fn split_clauses(prompt: &str) -> Vec<String> {
    let re = clause_split_re();
    let mut clauses = Vec::new();
    for raw in re.split(prompt) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            clauses.push(trimmed.to_string());
        }
    }
    if clauses.is_empty() && !prompt.trim().is_empty() {
        clauses.push(prompt.trim().to_string());
    }
    clauses
}

fn clause_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:[.!?;\n]+|\s+(?:and then|then|also|plus)\s+)").unwrap()
    })
}

pub fn is_greeting_clause(clause: &str) -> bool {
    let lower = clause.trim().to_lowercase();
    let clean: String = lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || c.is_whitespace())
        .collect();
    let words: Vec<&str> = clean.split_whitespace().collect();
    if words.is_empty() || words.len() > 4 {
        return false;
    }
    let joined = words.join(" ");
    matches!(
        joined.as_str(),
        "hi" | "hello"
            | "hey"
            | "hey there"
            | "hi there"
            | "hello there"
            | "yo"
            | "sup"
            | "good morning"
            | "good afternoon"
            | "good evening"
            | "thanks"
            | "thank you"
            | "thx"
            | "ok"
            | "okay"
            | "cool"
            | "got it"
            | "sounds good"
            | "gm"
            | "morning"
    )
}

pub fn is_trivial_factual_or_conversion_clause(clause: &str) -> Option<&'static str> {
    let lower = clause.trim().to_lowercase();

    if color_conv_re().is_match(&lower) || unit_conv_re().is_match(&lower) {
        return Some("unit_or_color_conversion");
    }

    if frame_math_re().is_match(&lower) || simple_math_re().is_match(&lower) {
        return Some("simple_arithmetic");
    }

    if concise_factual_re().is_match(&lower) {
        return Some("concise_factual_definition");
    }

    if cron_syntax_question_re().is_match(&lower) {
        return Some("simple_syntax_lookup");
    }

    if explicit_decline_re().is_match(&lower) {
        return Some("explicit_workflow_decline");
    }

    None
}

fn cron_syntax_question_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^what\s+is\s+the\s+(?:standard\s+)?(?:\d+-field\s+)?(?:cron\s+expression|regex|syntax|format|http\s+status\s+code)\s+(?:for|of)\b",
        )
        .unwrap()
    })
}

fn color_conv_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bconvert\b.*\b(?:#[0-9a-f]{3,8}|rgb|hsl|hex|cmyk)\b").unwrap()
    })
}

fn unit_conv_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\bconvert\s+\d+(?:\.\d+)?\s*(?:km|mi|miles|kg|lb|lbs|c|f|celsius|fahrenheit|mb|gb|tb|bytes|px|rem|em|ms|sec|min|hours|usd|eur)\s+(?:to|into)\b",
        )
        .unwrap()
    })
}

fn frame_math_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^how many\s+(?:total\s+)?(?:frames|seconds|minutes|hours|bytes|bits|days|weeks|months)\s+(?:are\s+)?in\b",
        )
        .unwrap()
    })
}

fn simple_math_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:what(?:'s| is)\s+|calculate\s+|compute\s+|solve\s+)?\d+(?:\.\d+)?\s*(?:[\+\-\*/x×÷\^]|plus|minus|times|divided\s+by)\s*\d+(?:\.\d+)?(?:\s*(?:[\+\-\*/x×÷\^]|plus|minus|times|divided\s+by)\s*\d+(?:\.\d+)?)*\s*[=?]*$",
        )
        .unwrap()
    })
}

fn concise_factual_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:what\s+(?:are|is)\s+(?:the\s+)?|define\s+|explain\s+(?:the\s+)?(?:historical\s+origin|how\s+git\s+internally|what\s+is|the\s+difference\s+between)).*(?:\bin\s+(?:one|two|three|1|2|3)\s+sentences?\b|\bbriefly\b|\bin\s+short\b)",
        )
        .unwrap()
    })
}

fn explicit_decline_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:do not|don't|without)\s+(?:analyze|analyzing|run|running|write|writing|use|using)\s+(?:any\s+|a\s+)?(?:rollout\s+plan|full\s+diagnostic|diagnostic\s+matrix|commit\s+message|framework|workflow|pre-?mortem|five\s+whys|triz)\b|\bconfirm\s+the\s+one-?line\s+fix\b|\bnot\s+a\s+mystery\b|\bdo\s+not\s+invent\b",
        )
        .unwrap()
    })
}

pub fn extract_explicit_skill_ids(prompt: &str, valid_ids: &HashSet<String>) -> Vec<String> {
    let re = explicit_ref_re();
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    for cap in re.captures_iter(prompt) {
        if let Some(m) = cap.get(2) {
            let cand = m.as_str().to_lowercase();
            if valid_ids.contains(&cand) && seen.insert(cand.clone()) {
                found.push(cand);
            }
        }
    }
    found
}

fn explicit_ref_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?:^|[\s(\[{,:;"'])([/$])([a-zA-Z0-9][a-zA-Z0-9._-]{0,80}(?:/[a-zA-Z0-9][a-zA-Z0-9._-]{0,80})?)\b"#).unwrap()
    })
}

struct RuleMatcher {
    skill_id: &'static str,
    pattern: &'static str,
    reason: &'static str,
}

const DETERMINISTIC_RULES: &[RuleMatcher] = &[
    RuleMatcher {
        skill_id: "thinking-pre-mortem",
        pattern: r"(?i)\b(?:pre-?mortem|imagine\s+it\s+is\s+(?:six|6|three|3|twelve|12)\s+months\s+from\s+now|work\s+backwards\s+to\s+uncover\s+blind\s+spots)\b",
        reason: "rule:pre-mortem",
    },
    RuleMatcher {
        skill_id: "thinking-kepner-tregoe",
        pattern: r"(?i)\b(?:kepner-?tregoe|contrast\s+between\s+affected\s+and\s+unaffected|is\s*/\s*is-?not\s+matrix)\b",
        reason: "rule:kepner-tregoe",
    },
    RuleMatcher {
        skill_id: "thinking-triz",
        pattern: r"(?i)\b(?:triz|engineering\s+contradiction|resolve\s+this\s+contradiction\s+inventively)\b",
        reason: "rule:triz",
    },
    RuleMatcher {
        skill_id: "thinking-five-whys-plus",
        pattern: r"(?i)\b(?:five\s+whys|5\s+whys|evidence-?linked\s+causal\s+steps)\b",
        reason: "rule:five-whys-plus",
    },
    RuleMatcher {
        skill_id: "caveman-commit",
        pattern: r"(?i)\b(?:write|draft|generate)\s+(?:a\s+)?(?:terse\s+|caveman\s+)?(?:git\s+)?commit\s+message\b",
        reason: "rule:caveman-commit",
    },
    RuleMatcher {
        skill_id: "ship",
        pattern: r"(?i)\b(?:ship\s+(?:this|these|the|our)|open\s+(?:a\s+)?fork\s+pr|merge\s+and\s+sync\s+upstream|commit,?\s+pr\s+to\s+fork)\b",
        reason: "rule:ship",
    },
    RuleMatcher {
        skill_id: "worktrunk",
        pattern: r"(?i)\b(?:worktrunk|wt\s+switch|git\s+worktree|isolated\s+worktree|branch\s+worktree)\b",
        reason: "rule:worktrunk",
    },
    RuleMatcher {
        skill_id: "repowise",
        pattern: r"(?i)\b(?:repowise|blast\s+radius|change\s+risk|churn\s+and\s+ownership|code\s+health\s+score|dead\s+code\s+scan)\b",
        reason: "rule:repowise",
    },
    RuleMatcher {
        skill_id: "desloppify",
        pattern: r"(?i)\b(?:desloppify|slop\s+scan|technical\s+debt\s+scan)\b",
        reason: "rule:desloppify",
    },
    RuleMatcher {
        skill_id: "floorplan",
        pattern: r"(?i)\b(?:floorplan|module\s+dependency\s+map)\b",
        reason: "rule:floorplan",
    },
    RuleMatcher {
        skill_id: "diagram-design",
        pattern: r"(?i)\b(?:diagram-?design|\.drawio\b|draw\.io\b|excalidraw\b|plantuml\b)\b",
        reason: "rule:diagram-design",
    },
    RuleMatcher {
        skill_id: "visual-explainer",
        pattern: r"(?i)\b(?:visual-?explainer|/diff-review|/project-recap|/generate-visual-plan|/state-machine)\b",
        reason: "rule:visual-explainer",
    },
    RuleMatcher {
        skill_id: "humanizer",
        pattern: r"(?i)\b(?:humanizer|humanize\s+this|remove\s+ai\s+tells|de-?ai\s+this)\b",
        reason: "rule:humanizer",
    },
    RuleMatcher {
        skill_id: "leanrea",
        pattern: r"(?i)\b(?:leanrea|reverse\s+engineer\s+(?:this|the)\s+(?:binary|electron|asar|apk|pe|elf|wasm))\b",
        reason: "rule:leanrea",
    },
    RuleMatcher {
        skill_id: "repomix",
        pattern: r"(?i)\b(?:repomix|pack\s+(?:the\s+)?codebase\s+into\s+a\s+single\s+file)\b",
        reason: "rule:repomix",
    },
    RuleMatcher {
        skill_id: "understand-anything",
        pattern: r"(?i)\b(?:understand-?anything|interactive\s+knowledge\s+graph\s+of\s+(?:the\s+)?codebase)\b",
        reason: "rule:understand-anything",
    },
];

fn compiled_rules() -> &'static Vec<(&'static str, Regex, &'static str)> {
    static RULES: OnceLock<Vec<(&'static str, Regex, &'static str)>> = OnceLock::new();
    RULES.get_or_init(|| {
        DETERMINISTIC_RULES
            .iter()
            .map(|r| (r.skill_id, Regex::new(r.pattern).unwrap(), r.reason))
            .collect()
    })
}

fn is_non_user_origin(origin: &str) -> Option<String> {
    let up = origin.trim().to_uppercase();
    if matches!(
        up.as_str(),
        "SUBAGENT" | "SUBAGENT_SYNTHETIC" | "HEARTBEAT" | "CRON" | "SENTINEL"
    ) {
        Some(up)
    } else {
        None
    }
}

pub fn evaluate_stage_b(
    prompt: &str,
    origin: &str,
    explicit_ids: &[String],
    valid_ids: &HashSet<String>,
) -> StageBDecision {
    if let Some(up_origin) = is_non_user_origin(origin) {
        return StageBDecision::Skip {
            reason: format!("non_user_origin:{}", up_origin),
        };
    }

    let mut matched_explicit: Vec<(String, f64, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for id in explicit_ids {
        let low = id.to_lowercase();
        if valid_ids.contains(&low) && seen.insert(low.clone()) {
            matched_explicit.push((low, 1.0, "explicit_arg".to_string()));
        }
    }
    for id in extract_explicit_skill_ids(prompt, valid_ids) {
        if seen.insert(id.clone()) {
            matched_explicit.push((id, 1.0, "explicit_prompt".to_string()));
        }
    }

    if !matched_explicit.is_empty() {
        return StageBDecision::FastPath {
            skills: matched_explicit,
            reason: "explicit_skill_invocation".to_string(),
        };
    }

    let clauses = split_clauses(prompt);
    if clauses.is_empty() {
        return StageBDecision::Skip {
            reason: "empty_prompt".to_string(),
        };
    }

    let mut substantive_clauses = Vec::new();
    let mut suppressed_reasons = Vec::new();
    let mut has_explicit_decline = false;
    for cl in &clauses {
        if is_greeting_clause(cl) {
            suppressed_reasons.push("greeting");
            continue;
        }
        if let Some(r) = is_trivial_factual_or_conversion_clause(cl) {
            if r == "explicit_workflow_decline" {
                has_explicit_decline = true;
            }
            suppressed_reasons.push(r);
            continue;
        }
        substantive_clauses.push(cl.as_str());
    }

    if has_explicit_decline {
        let why = format!("explicit_workflow_decline:{}", suppressed_reasons.join("+"));
        return StageBDecision::Skip { reason: why };
    }

    if substantive_clauses.is_empty() {
        let why = if suppressed_reasons.is_empty() {
            "pure_greeting_or_trivial".to_string()
        } else {
            format!("all_clauses_trivial:{}", suppressed_reasons.join("+"))
        };
        return StageBDecision::Skip { reason: why };
    }

    let substantive_text = substantive_clauses.join(". ");

    if simple_oneliner_re().is_match(&substantive_text) && substantive_text.len() < 140 {
        return StageBDecision::Skip {
            reason: "hard_negative:simple_oneliner".to_string(),
        };
    }

    let mut rule_matches: Vec<(String, f64, String)> = Vec::new();
    let mut rule_seen: HashSet<String> = HashSet::new();
    for (skill_id, re, reason) in compiled_rules() {
        if re.is_match(&substantive_text) {
            if valid_ids.contains(*skill_id) && rule_seen.insert((*skill_id).to_string()) {
                rule_matches.push(((*skill_id).to_string(), 0.96, (*reason).to_string()));
            } else if skill_id.starts_with("thinking-")
                && valid_ids.contains("thinking-model-router")
                && rule_seen.insert("thinking-model-router".to_string())
            {
                rule_matches.push((
                    "thinking-model-router".to_string(),
                    0.92,
                    format!("{}(via_router)", reason),
                ));
            }
        }
    }

    if !rule_matches.is_empty() {
        return StageBDecision::FastPath {
            skills: rule_matches,
            reason: "deterministic_rule_match".to_string(),
        };
    }

    StageBDecision::Ambiguous {
        reason: "needs_classifier_or_bm25".to_string(),
        rule_hints: Vec::new(),
    }
}

fn simple_oneliner_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:what(?:'s| is)\s+(?:the\s+)?(?:capital|population|date|time|weather|boiling\s+point|square\s+root)|how\s+old\s+is|who\s+(?:wrote|invented)|spell\s+|translate\s+.{1,40}\s+to\s+)",
        )
        .unwrap()
    })
}

pub fn load_release_manifest(release_dir: &Path) -> Result<ReleaseManifest> {
    let p = crate::builder::resolve_release_dir(release_dir)?.join("release_manifest.json");
    let raw = fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
    serde_json::from_str(&raw).context("parsing release_manifest.json")
}

pub fn route_turn(
    release_dir: &Path,
    db_path: &Path,
    req: &RouteRequest,
    live_stage_c: bool,
    stage_c_endpoint: Option<&str>,
    stage_c_timeout_ms: Option<u64>,
) -> Result<RouteResponse> {
    route_turn_scoped(
        release_dir,
        db_path,
        req,
        live_stage_c,
        stage_c_endpoint,
        stage_c_timeout_ms,
        &std::env::current_dir()?,
    )
}

pub fn deterministic_turn_id(session_id: &str, epoch: i64, prompt: &str) -> String {
    let normalized = prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let digest = crate::types::sha256_bytes(
        format!("turn|{}|{}|{}", session_id.trim(), epoch, normalized).as_bytes(),
    );
    format!("det-{}", &digest[..32])
}

pub fn route_turn_scoped(
    release_dir: &Path,
    db_path: &Path,
    req: &RouteRequest,
    live_stage_c: bool,
    stage_c_endpoint: Option<&str>,
    stage_c_timeout_ms: Option<u64>,
    workspace: &Path,
) -> Result<RouteResponse> {
    let t0 = Instant::now();
    let release = load_release_manifest(release_dir)?;
    let mut ledger = Ledger::open(db_path)?;
    let is_removed_skill = |id: &str| {
        matches!(
            id.rsplit('/').next(),
            Some("archify" | "archify-review" | "archify-tuning")
        )
    };

    let effective_pack_digest = if req.pack_digest.is_empty() {
        release.pack_digest.clone()
    } else {
        req.pack_digest.clone()
    };

    let stored_epoch = ledger.current_epoch(&req.runtime, &req.session_id)?;
    let effective_epoch = req.context_epoch.max(stored_epoch);

    let effective_turn_id = if !req.turn_id.trim().is_empty() {
        req.turn_id.trim().to_string()
    } else {
        deterministic_turn_id(&req.session_id, effective_epoch, &req.prompt)
    };
    let cache_turn = true;

    if cache_turn {
        if let Some(cached) = ledger.get_cached_turn(
            &req.runtime,
            &req.session_id,
            &effective_pack_digest,
            &effective_turn_id,
            effective_epoch,
        )? {
            if let Ok(mut parsed) = serde_json::from_str::<RouteResponse>(&cached) {
                if !parsed
                    .selected_skills
                    .iter()
                    .any(|s| is_removed_skill(&s.id))
                    && !parsed.deferred_skills.iter().any(|id| is_removed_skill(id))
                {
                    parsed.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    ledger.telemetry(
                        &req.runtime,
                        &req.session_id,
                        &effective_turn_id,
                        "route",
                        "",
                        "cache_hit",
                        None,
                        parsed.latency_ms,
                        "ok",
                    )?;
                    return Ok(parsed);
                }
            }
        }
    }

    let mut chosen: Vec<(String, f64, String)> = Vec::new();
    let stage_label: String;
    let mut stage_b_reason: String;
    let mut stage_c_called = false;
    let mut stage_c_fallback = false;

    let profile_coding = req.profile.to_lowercase().contains("coding");
    let mut catalog: Vec<ManifestSkill> = release
        .skills
        .iter()
        .filter(|s| {
            !is_removed_skill(&s.id)
                && s.tier == 1
                && (s.category == PackCategory::Universal
                    || (profile_coding && s.category == PackCategory::Coding))
        })
        .cloned()
        .collect();

    let mut existing_ids: HashSet<String> = catalog.iter().map(|s| s.id.clone()).collect();
    let roots = crate::catalog::default_roots(
        &crate::sync::default_home_dir(),
        workspace,
        &req.runtime,
        &req.extra_catalog_dirs,
    );
    for mut extra in crate::catalog::search(db_path, &roots, &req.prompt)? {
        if is_removed_skill(&extra.id) {
            continue;
        }
        if catalog
            .iter()
            .any(|s| s.id == extra.id && s.sha256 == extra.sha256)
        {
            continue;
        }
        if existing_ids.contains(&extra.id) {
            if let Some(old) = catalog.iter_mut().find(|s| s.id == extra.id) {
                old.id = format!("manifest/{}", old.id);
            }
            extra.id = format!("catalog-{}/{}", &extra.sha256[..8], extra.id);
        }
        existing_ids.insert(extra.id.clone());
        catalog.push(extra);
    }

    let by_id: HashMap<String, &ManifestSkill> =
        catalog.iter().map(|s| (s.id.clone(), s)).collect();
    let valid_ids: HashSet<String> = catalog.iter().map(|s| s.id.clone()).collect();

    let resident_active = ledger.active_resident_skills(
        &req.runtime,
        &req.session_id,
        &effective_pack_digest,
        effective_epoch,
    )?;

    let mut explicit_allowed: HashSet<String> = req
        .explicit_ids
        .iter()
        .map(|s| s.to_lowercase())
        .filter(|id| valid_ids.contains(id))
        .collect();
    for id in extract_explicit_skill_ids(&req.prompt, &valid_ids) {
        explicit_allowed.insert(id);
    }

    let is_suppressed_resident =
        |id: &str| resident_active.contains(id) && !explicit_allowed.contains(id);

    let mut active_boosts = ledger.active_skill_boosts(
        &req.runtime,
        &req.session_id,
        &effective_pack_digest,
        effective_epoch,
    )?;
    active_boosts.retain(|id, _| !resident_active.contains(id));

    let bm25 = Bm25fIndex::build(&catalog);
    let top20_raw = bm25.score_query(&req.prompt, &active_boosts, catalog.len().max(20));
    let top20: Vec<(String, f64)> = top20_raw
        .into_iter()
        .filter(|(id, _)| !is_suppressed_resident(id))
        .take(20)
        .collect();

    let stage_b = evaluate_stage_b(&req.prompt, &req.origin, &req.explicit_ids, &valid_ids);

    match stage_b {
        StageBDecision::Skip { reason } => {
            stage_label = "stage_b_skip".to_string();
            stage_b_reason = reason;
        }
        StageBDecision::FastPath { skills, reason } => {
            let filtered: Vec<(String, f64, String)> = skills
                .into_iter()
                .filter(|(id, _, _)| !is_suppressed_resident(id))
                .collect();
            if filtered.is_empty() {
                stage_label = "stage_b_resident_dedup".to_string();
                stage_b_reason = format!("all_resident_deduped:{}", reason);
            } else {
                stage_label = "stage_b_fastpath".to_string();
                stage_b_reason = reason;
                chosen = filtered;
            }
        }
        StageBDecision::Ambiguous { reason, .. } => {
            stage_b_reason = reason;
            let max_shortlist = 18usize;
            let mut shortlist: Vec<&ManifestSkill> = Vec::with_capacity(max_shortlist);
            let mut shortlist_ids: HashSet<String> = HashSet::new();

            if !req.extra_catalog_dirs.is_empty() {
                let extra_all = bm25.score_query(&req.prompt, &active_boosts, catalog.len());
                let extra_reserve = 12usize;
                for (id, sc) in &extra_all {
                    if *sc <= 0.0 || shortlist.len() >= extra_reserve {
                        break;
                    }
                    if is_suppressed_resident(id) {
                        continue;
                    }
                    if let Some(sk) = by_id.get(id).copied() {
                        if sk.category == PackCategory::Extra && shortlist_ids.insert(sk.id.clone()) {
                            shortlist.push(sk);
                        }
                    }
                }
            }

            for (id, sc) in &top20 {
                if *sc <= 0.0 || shortlist.len() >= max_shortlist {
                    break;
                }
                if is_suppressed_resident(id) {
                    continue;
                }
                if let Some(sk) = by_id.get(id).copied() {
                    if shortlist_ids.insert(sk.id.clone()) {
                        shortlist.push(sk);
                    }
                }
            }

            if shortlist.len() < max_shortlist {
                for skill in catalog.iter().filter(|s| s.category == PackCategory::Extra) {
                    if shortlist.len() >= max_shortlist {
                        break;
                    }
                    if is_suppressed_resident(&skill.id) {
                        continue;
                    }
                    if shortlist_ids.insert(skill.id.clone()) {
                        shortlist.push(skill);
                    }
                }
            }

            if live_stage_c && !shortlist.is_empty() {
                stage_c_called = true;
                let threshold = req
                    .confidence_threshold
                    .unwrap_or(STAGE_C_CONFIDENCE_THRESHOLD);
                let timeout = stage_c_timeout_ms.unwrap_or(STAGE_C_TIMEOUT_MS);
                match call_stage_c(
                    &req.prompt,
                    &shortlist,
                    threshold,
                    TURN_MAX_SKILLS,
                    timeout,
                    stage_c_endpoint,
                ) {
                    Ok(res) => {
                        stage_label = "stage_c_live".to_string();
                        for sc in res.skills {
                            if !is_suppressed_resident(&sc.id) {
                                chosen.push((sc.id, sc.confidence, "stage_c".to_string()));
                            }
                        }
                    }
                    Err(err) => {
                        stage_c_fallback = true;
                        stage_label = "stage_c_fallback_local".to_string();
                        let err_s = err.to_string();
                        let safe_err = if err_s.contains("://") {
                            "stage_c_transport_error"
                        } else {
                            err_s.as_str()
                        };
                        stage_b_reason = format!("stage_c_error:{}", safe_err);
                        chosen = local_bm25_fallback(&top20);
                    }
                }
            } else {
                stage_label = "stage_a_local_bm25".to_string();
                chosen = local_bm25_fallback(&top20);
            }
        }
    }

    chosen.retain(|(id, _, _)| !is_suppressed_resident(id));

    let (rendered_block, selected_skills, required_refs, deferred_skills, tokens) =
        pack_turn_skills(&chosen, &by_id);

    let residency_entries: Vec<(String, String, String)> = selected_skills
        .iter()
        .map(|s| (s.id.clone(), s.digest.clone(), "active".to_string()))
        .collect();
    let ref_entries: Vec<(String, String, String)> = required_refs
        .iter()
        .map(|r| (r.skill_id.clone(), r.rel_path.clone(), r.sha256.clone()))
        .collect();

    let resp = RouteResponse {
        pack_digest: effective_pack_digest.clone(),
        context_epoch: effective_epoch,
        rendered_block,
        selected_skills,
        required_refs,
        deferred_skills,
        stage: stage_label,
        stage_b_reason,
        stage_c_called,
        stage_c_fallback,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        tokens,
    };

    let serialized = serde_json::to_string(&resp)?;
    ledger.record_turn(
        &req.runtime,
        &req.session_id,
        &effective_pack_digest,
        &effective_turn_id,
        effective_epoch,
        &residency_entries,
        &ref_entries,
        &serialized,
        cache_turn,
    )?;
    for skill in &resp.selected_skills {
        ledger.telemetry(
            &req.runtime,
            &req.session_id,
            &effective_turn_id,
            "route",
            &skill.id,
            "selected",
            Some(skill.confidence),
            resp.latency_ms,
            "ok",
        )?;
    }

    Ok(resp)
}

fn local_bm25_fallback(top20: &[(String, f64)]) -> Vec<(String, f64, String)> {
    let mut out = Vec::new();
    let Some((_, top_score)) = top20.first() else {
        return out;
    };
    if *top_score < 6.0 {
        return out;
    }
    for (idx, (id, sc)) in top20.iter().take(TURN_MAX_SKILLS).enumerate() {
        if idx == 0 || *sc >= top_score * 0.72 {
            let conf = (*sc / (*sc + 4.0)).clamp(0.5, 0.94);
            out.push((id.clone(), conf, "bm25_fallback".to_string()));
        }
    }
    out
}

pub fn pack_turn_skills(
    chosen: &[(String, f64, String)],
    by_id: &HashMap<String, &ManifestSkill>,
) -> (
    String,
    Vec<SelectedSkillSummary>,
    Vec<RequiredRef>,
    Vec<String>,
    usize,
) {
    if chosen.is_empty() {
        return (String::new(), Vec::new(), Vec::new(), Vec::new(), 0);
    }

    let mut selected = Vec::new();
    let mut required_refs = Vec::new();
    let mut deferred = Vec::new();
    let mut sections: Vec<String> = Vec::new();
    let mut used_tokens = 24usize;

    let mut seen = HashSet::new();
    let mut capped: Vec<(String, f64, String)> = Vec::new();
    for item in chosen {
        if !seen.insert(item.0.clone()) {
            continue;
        }
        if capped.len() < TURN_MAX_SKILLS {
            capped.push(item.clone());
        } else {
            deferred.push(item.0.clone());
        }
    }

    for (skill_id, confidence, reason) in capped {
        let Some(skill) = by_id.get(&skill_id) else {
            continue;
        };

        let full_body = fs::read_to_string(&skill.skill_md_path).ok();
        let can_inline_full = skill.tokens <= OVERSIZED_SKILL_TOKENS
            && full_body.is_some()
            && (used_tokens + skill.tokens + 32 <= TURN_MAX_TOKENS);

        let refs_owned: Vec<crate::types::RefFileEntry> = if skill.references.is_empty()
            && skill.category == PackCategory::Extra
            && !skill.source_dir.is_empty()
        {
            crate::types::collect_references(Path::new(&skill.source_dir)).unwrap_or_default()
        } else {
            skill.references.clone()
        };

        let (mode, body_text) = if can_inline_full {
            ("full".to_string(), full_body.unwrap())
        } else if let Some(ep) = &skill.workflow_entrypoint {
            ("workflow_entrypoint".to_string(), ep.clone())
        } else {
            let fallback_ep = crate::types::reviewed_workflow_entrypoint(
                &skill.id,
                &skill.skill_md_path,
                &skill.description,
                &skill.headings,
                &refs_owned,
            );
            ("workflow_entrypoint".to_string(), fallback_ep)
        };

        let section = format!(
            "<skill id=\"{}\" digest=\"{}\" mode=\"{}\">\n{}\n</skill>",
            xml_escape(&skill.id),
            xml_escape(&skill.sha256[..12.min(skill.sha256.len())]),
            mode,
            body_text.trim()
        );
        let sec_tokens = estimate_tokens(&section);

        if used_tokens + sec_tokens > TURN_MAX_TOKENS {
            let compact_ep = format!(
                "<skill id=\"{}\" digest=\"{}\" mode=\"directive_pointer\">\n{}\nFull manual: `{}`\n</skill>",
                xml_escape(&skill.id),
                xml_escape(&skill.sha256[..12.min(skill.sha256.len())]),
                skill.directive,
                skill.skill_md_path
            );
            let compact_tok = estimate_tokens(&compact_ep);
            if used_tokens + compact_tok <= TURN_MAX_TOKENS {
                used_tokens += compact_tok;
                sections.push(compact_ep);
                selected.push(SelectedSkillSummary {
                    id: skill.id.clone(),
                    digest: skill.sha256.clone(),
                    tokens: compact_tok,
                    mode: "directive_pointer".to_string(),
                    confidence,
                    reason,
                });
                for r in &refs_owned {
                    required_refs.push(RequiredRef {
                        skill_id: skill.id.clone(),
                        rel_path: r.rel_path.clone(),
                        abs_path: r.abs_path.clone(),
                        sha256: r.sha256.clone(),
                    });
                }
            } else {
                deferred.push(skill.id.clone());
            }
            continue;
        }

        used_tokens += sec_tokens;
        sections.push(section);
        selected.push(SelectedSkillSummary {
            id: skill.id.clone(),
            digest: skill.sha256.clone(),
            tokens: sec_tokens,
            mode,
            confidence,
            reason,
        });
        for r in &refs_owned {
            required_refs.push(RequiredRef {
                skill_id: skill.id.clone(),
                rel_path: r.rel_path.clone(),
                abs_path: r.abs_path.clone(),
                sha256: r.sha256.clone(),
            });
        }
    }

    if sections.is_empty() {
        return (String::new(), selected, required_refs, deferred, 0);
    }

    let rendered = format!(
        "<raven-skill-context source=\"raven-skillpack\">\n{}\n</raven-skill-context>",
        sections.join("\n")
    );
    let total_tokens = estimate_tokens(&rendered);
    (rendered, selected, required_refs, deferred, total_tokens)
}
