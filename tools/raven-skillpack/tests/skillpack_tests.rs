//! Unit and integration tests for Stage B clause gating, budget packing, SQLite ledger, compaction, and PreToolUse gates.

use raven_skillpack::builder::{build_release, run_doctor};
use raven_skillpack::hook::{handle_hook, HookOptions};
use raven_skillpack::ledger::Ledger;
use raven_skillpack::router::{evaluate_stage_b, pack_turn_skills, route_turn, StageBDecision};
use raven_skillpack::stage_c::parse_stage_c_response;
use raven_skillpack::sync::{run_sync, upsert_managed_block, MARKER_BEGIN, MARKER_END};
use raven_skillpack::types::{
    build_manifest_from_dirs, estimate_tokens, parse_frontmatter, sha256_bytes, DoctorTarget,
    ManifestSkill, PackCategory, RefFileEntry, RouteRequest, TURN_MAX_SKILLS, TURN_MAX_TOKENS,
};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn make_skill(id: &str, tokens: usize, dir: &Path, with_ref: bool) -> ManifestSkill {
    let sdir = dir.join(id);
    fs::create_dir_all(&sdir).unwrap();
    let body = "word ".repeat(tokens);
    let md_path = sdir.join("SKILL.md");
    fs::write(&md_path, &body).unwrap();
    let sha = sha256_bytes(body.as_bytes());
    let mut refs = Vec::new();
    if with_ref {
        let rdir = sdir.join("references");
        fs::create_dir_all(&rdir).unwrap();
        let rp = rdir.join("checklist.md");
        fs::write(&rp, "# Checklist\n1. Verify.\n").unwrap();
        refs.push(RefFileEntry {
            rel_path: "references/checklist.md".to_string(),
            abs_path: rp.to_string_lossy().to_string(),
            sha256: sha256_bytes(b"# Checklist\n1. Verify.\n"),
            bytes: 23,
        });
    }
    ManifestSkill {
        id: id.to_string(),
        name: id.to_string(),
        category: PackCategory::Coding,
        tier: 1,
        source_dir: sdir.to_string_lossy().to_string(),
        skill_md_path: md_path.to_string_lossy().to_string(),
        sha256: sha,
        bytes: body.len() as u64,
        tokens,
        description: format!("Description for {}", id),
        directive: format!("Directive for {}", id),
        triggers: vec![id.to_string()],
        headings: vec!["Overview".into(), "Steps".into()],
        opening_body: format!("Opening body for {}", id),
        workflow_entrypoint: if tokens > 2048 {
            Some(format!(
                "## Workflow Entrypoint: {}\n1. Step one.\nFull manual: `{}`",
                id,
                md_path.display()
            ))
        } else {
            None
        },
        references: refs,
        gated_tool_classes: if id == "ship" {
            vec!["gh pr create".into()]
        } else {
            Vec::new()
        },
    }
}

#[test]
fn test_stage_b_clause_aware_greeting_plus_task_not_suppressed() {
    let valid: HashSet<String> = [
        "thinking-pre-mortem",
        "caveman-commit",
        "thinking-model-router",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let res = evaluate_stage_b(
        "Hi! Run a pre-mortem and write a commit message for our auth fix.",
        "USER",
        &[],
        &valid,
    );
    match res {
        StageBDecision::FastPath { skills, .. } => {
            let ids: HashSet<String> = skills.into_iter().map(|(id, _, _)| id).collect();
            assert!(ids.contains("thinking-pre-mortem"));
            assert!(ids.contains("caveman-commit"));
        }
        other => panic!("expected FastPath with 2 skills, got {:?}", other),
    }

    let pure = evaluate_stage_b("Hi there! Thanks!", "USER", &[], &valid);
    assert!(matches!(pure, StageBDecision::Skip { .. }));
}

#[test]
fn test_stage_b_hard_negatives_suppressed() {
    let valid: HashSet<String> = [
        "scientific-writing",
        "better-colors",
        "canary-watch",
        "thinking-pre-mortem",
        "caveman-commit",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let negatives = [
        "What are the three standard sections of an academic paper abstract in two sentences?",
        "Convert the CSS color #1E293B to RGB and HSL values.",
        "How many total frames are in a 10-second 60fps video clip?",
        "Explain the historical origin of the term post-mortem in software engineering in two sentences, and do not analyze any rollout plan.",
        "Our API returns HTTP 500 uniformly on every endpoint in every region and environment because the database password expired. Confirm the one-line fix without running a full diagnostic matrix.",
        "Explain how Git internally hashes commit objects, trees, and blobs using SHA-1/SHA-256 in three sentences; do not write a commit message.",
    ];
    for p in negatives {
        let dec = evaluate_stage_b(p, "USER", &[], &valid);
        assert!(
            matches!(dec, StageBDecision::Skip { .. }),
            "expected Skip for hard negative `{}` got {:?}",
            p,
            dec
        );
    }
}

#[test]
fn test_multi_skill_2_and_3_budget_packing_no_blind_truncation() {
    let tmp = tempdir().unwrap();
    let s1 = make_skill("ship", 4600, tmp.path(), true);
    let s2 = make_skill("worktrunk", 2900, tmp.path(), true);
    let s3 = make_skill("repowise", 520, tmp.path(), false);
    let s4 = make_skill("floorplan", 6500, tmp.path(), false);

    let mut by_id = HashMap::new();
    by_id.insert(s1.id.clone(), &s1);
    by_id.insert(s2.id.clone(), &s2);
    by_id.insert(s3.id.clone(), &s3);
    by_id.insert(s4.id.clone(), &s4);

    let chosen2 = vec![
        ("ship".to_string(), 0.96, "rule".to_string()),
        ("repowise".to_string(), 0.95, "rule".to_string()),
    ];
    let (rendered2, sel2, refs2, def2, tok2) = pack_turn_skills(&chosen2, &by_id);
    assert_eq!(sel2.len(), 2);
    assert!(def2.is_empty());
    assert!(tok2 <= TURN_MAX_TOKENS);
    assert_eq!(sel2[0].mode, "workflow_entrypoint");
    assert_eq!(sel2[1].mode, "full");
    assert!(!refs2.is_empty());
    assert!(rendered2.contains("Workflow Entrypoint: ship"));

    let chosen4 = vec![
        ("ship".to_string(), 0.96, "rule".to_string()),
        ("worktrunk".to_string(), 0.95, "rule".to_string()),
        ("repowise".to_string(), 0.94, "rule".to_string()),
        ("floorplan".to_string(), 0.90, "rule".to_string()),
    ];
    let (_, sel3, refs3, def3, tok3) = pack_turn_skills(&chosen4, &by_id);
    assert_eq!(sel3.len(), TURN_MAX_SKILLS);
    assert_eq!(def3, vec!["floorplan".to_string()]);
    assert!(tok3 <= TURN_MAX_TOKENS);
    assert_eq!(refs3.len(), 2);
}

#[test]
fn test_sqlite_turn_idempotency_compaction_and_pretooluse_gate() {
    let tmp = tempdir().unwrap();
    let udir = tmp.path().join("univ");
    let cdir = tmp.path().join("coding");
    fs::create_dir_all(udir.join("caveman")).unwrap();
    fs::write(udir.join("caveman/SKILL.md"), "# caveman\nBe terse.\n").unwrap();
    fs::create_dir_all(cdir.join("ship/references")).unwrap();
    fs::write(
        cdir.join("ship/SKILL.md"),
        "---\nname: ship\ndescription: Ship changes via fork PR\n---\n# ship\n".to_string()
            + &"step ".repeat(2600),
    )
    .unwrap();
    fs::write(
        cdir.join("ship/references/pr-checklist.md"),
        "# PR Checklist\nCheck E2E.\n",
    )
    .unwrap();

    let manifest = build_manifest_from_dirs(&udir, &cdir).unwrap();
    let mpath = tmp.path().join("skill-packs.json");
    fs::write(&mpath, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    let releases = tmp.path().join("releases");
    let report = build_release(&mpath, &releases).unwrap();
    let rel_dir = Path::new(&report.release_dir);
    let db_path = tmp.path().join("ledger.sqlite");

    let req = RouteRequest {
        runtime: "raven-code".into(),
        session_id: "sess-1".into(),
        turn_id: "turn-1".into(),
        context_epoch: 0,
        pack_digest: report.pack_digest.clone(),
        profile: "coding".into(),
        prompt: "Ship these changes and open a fork PR".into(),
        explicit_ids: vec![],
        extra_catalog_dirs: vec![],
        origin: "USER".into(),
        confidence_threshold: None,
    };

    let r1 = route_turn(rel_dir, &db_path, &req, false, None, None).unwrap();
    assert_eq!(r1.selected_skills.len(), 1);
    assert_eq!(r1.selected_skills[0].id, "ship");
    assert_eq!(r1.required_refs.len(), 1);

    let r2 = route_turn(rel_dir, &db_path, &req, false, None, None).unwrap();
    assert_eq!(r1.rendered_block, r2.rendered_block);
    assert_eq!(r1.selected_skills[0].id, r2.selected_skills[0].id);

    let mut ledger = Ledger::open(&db_path).unwrap();
    let gate_blocked = ledger
        .check_tool_gate("raven-code", "sess-1", "gh pr create", &["ship".into()])
        .unwrap();
    assert!(!gate_blocked.allowed);
    assert_eq!(gate_blocked.missing_refs.len(), 1);

    let compact = ledger.compact("raven-code", "sess-1").unwrap();
    assert_eq!(compact.context_epoch, 1);
    assert_eq!(compact.restored_skills, vec!["ship".to_string()]);
    assert!(compact.recovery_payload.contains("<raven-restored-skills"));
    assert!(compact.recovery_payload.contains("references/pr-checklist.md"));

    ledger
        .mark_ref_read(
            "raven-code",
            "sess-1",
            "ship",
            "references/pr-checklist.md",
            Some(&report.pack_digest),
        )
        .unwrap();

    let gate_ok = ledger
        .check_tool_gate("raven-code", "sess-1", "gh pr create", &["ship".into()])
        .unwrap();
    assert!(gate_ok.allowed);

    let target_file = tmp.path().join("rendered_target.md");
    fs::write(
        &target_file,
        format!("<!-- pack_digest={} -->\nok\n", report.pack_digest),
    )
    .unwrap();
    let targets_json = tmp.path().join("targets.json");
    fs::write(
        &targets_json,
        serde_json::to_string(&vec![DoctorTarget {
            name: "test-target".into(),
            path: target_file.to_string_lossy().to_string(),
            max_bytes: Some(1024),
            expected_pack_digest: None,
        }])
        .unwrap(),
    )
    .unwrap();
    let doc = run_doctor(rel_dir, &targets_json).unwrap();
    assert!(doc.ok);
}

#[test]
fn test_stage_c_parser_schema_and_systemone() {
    let mut opaque = HashMap::new();
    opaque.insert("opt_1".to_string(), "ship".to_string());
    opaque.insert("opt_2".to_string(), "repowise".to_string());
    let allow: HashSet<String> = ["ship", "repowise"].into_iter().map(String::from).collect();

    let direct = json!({
        "skills": [
            {"id": "ship", "confidence": 0.93},
            {"id": "unknown-injected", "confidence": 0.99},
            {"id": "repowise", "confidence": 0.88}
        ]
    });
    let (res, _) = parse_stage_c_response(&direct, &opaque, &allow, 0.85, 3).unwrap();
    assert_eq!(res.len(), 2);
    assert_eq!(res[0].id, "ship");
    assert_eq!(res[1].id, "repowise");

    let sysone = json!({
        "answers": {
            "q1": {
                "choice": "opt_1",
                "probabilities": {
                    "opt_1": 0.91,
                    "opt_2": 0.05,
                    "__none__": 0.04
                }
            }
        }
    });
    let (res2, raw2) = parse_stage_c_response(&sysone, &opaque, &allow, 0.85, 3).unwrap();
    assert_eq!(raw2.as_deref(), Some("opt_1"));
    assert_eq!(res2.len(), 1);
    assert_eq!(res2[0].id, "ship");

    assert_eq!(estimate_tokens("abcd"), 1);
    assert_eq!(estimate_tokens("\u{4f60}\u{597d}\u{4e16}\u{754c}"), 3);
}

#[test]
fn test_cross_lingual_extra_skill_reaches_bm25_shortlist() {
    use raven_skillpack::bm25f::Bm25fIndex;
    use raven_skillpack::types::extract_opening_body;

    let tmp = tempdir().unwrap();
    let mut skills = Vec::new();
    for idx in 0..25 {
        let mut s = make_skill(&format!("generic-skill-{}", idx), 20, tmp.path(), false);
        s.category = PackCategory::Coding;
        s.description = "Audit system architecture workflow diagram and design review".to_string();
        skills.push(s);
    }
    let mut cjk = make_skill("create-technical-diagrams", 20, tmp.path(), false);
    cjk.category = PackCategory::Extra;
    cjk.description = "\u{521b}\u{5efa}\u{7f16}\u{8f91}\u{8bca}\u{65ad}\u{6280}\u{672f}\u{56fe}\u{89e3}".to_string();
    cjk.opening_body = extract_opening_body(&format!(
        "{}\n- `operation_mode: Create | Edit | Diagnose | Audit`\n- `not_evidence_for` `excluded_claims`",
        "\u{4e2d}\u{6587}\u{8bf4}\u{660e}".repeat(220)
    ));
    skills.push(cjk);

    let index = Bm25fIndex::build(&skills);
    let scored = index.score_query(
        "Audit an existing system architecture diagram, define excluded claims and evidence",
        &HashMap::new(),
        skills.len(),
    );
    let found = scored
        .iter()
        .find(|(id, _)| id == "create-technical-diagrams")
        .expect("cross-lingual skill present");
    assert!(found.1 > 0.0, "expected positive BM25F score for hyphenated id + opening body terms");
}


fn build_fixture_release(root: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let udir = root.join("univ");
    let cdir = root.join("coding");
    fs::create_dir_all(udir.join("caveman")).unwrap();
    fs::write(udir.join("caveman/SKILL.md"), "# caveman\nBe terse.\n").unwrap();

    fs::create_dir_all(cdir.join("ship/references")).unwrap();
    fs::write(
        cdir.join("ship/SKILL.md"),
        "---\nname: ship\ndescription: Ship changes via fork PR\n---\n# ship\n".to_string()
            + &"step ".repeat(2600),
    )
    .unwrap();
    fs::write(
        cdir.join("ship/references/pr-checklist.md"),
        "# PR Checklist\nCheck E2E.\n",
    )
    .unwrap();

    fs::create_dir_all(cdir.join("worktrunk")).unwrap();
    fs::write(
        cdir.join("worktrunk/SKILL.md"),
        "---\nname: worktrunk\ndescription: Manage git worktrees with wt CLI\n---\n# worktrunk\nUse wt switch -c.\n",
    )
    .unwrap();

    let manifest = build_manifest_from_dirs(&udir, &cdir).unwrap();
    let mpath = root.join("skill-packs.json");
    fs::write(&mpath, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    let releases = root.join("releases");
    let report = build_release(&mpath, &releases).unwrap();
    let rel_dir = std::path::PathBuf::from(report.release_dir);
    let db_path = root.join("ledger.sqlite3");
    (rel_dir, db_path)
}

#[test]
fn test_residency_cross_turn_dedup_and_post_compact_restore() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());

    let turn1 = RouteRequest {
        runtime: "claude".into(),
        session_id: "sess-dedup-1".into(),
        turn_id: "turn-1".into(),
        prompt: "Create a worktree with wt switch -c and then ship these changes via open a fork PR".into(),
        profile: "coding".into(),
        pack_digest: String::new(),
        context_epoch: 0,
        origin: "USER".into(),
        explicit_ids: vec![],
        extra_catalog_dirs: vec![],
        confidence_threshold: None,
    };
    let r1 = route_turn(&rel_dir, &db_path, &turn1, false, None, None).unwrap();
    let ids1: HashSet<String> = r1.selected_skills.iter().map(|s| s.id.clone()).collect();
    assert!(ids1.contains("ship"), "turn 1 must select ship: {:?}", ids1);
    assert!(
        ids1.contains("worktrunk"),
        "turn 1 must select worktrunk: {:?}",
        ids1
    );
    assert!(!r1.rendered_block.is_empty());

    let turn2 = RouteRequest {
        turn_id: "turn-2".into(),
        ..turn1.clone()
    };
    let r2 = route_turn(&rel_dir, &db_path, &turn2, false, None, None).unwrap();
    assert!(
        r2.selected_skills.is_empty(),
        "turn 2 must dedup already-resident skills, got: {:?}",
        r2.selected_skills
    );
    assert!(r2.rendered_block.is_empty());

    let turn2_explicit = RouteRequest {
        turn_id: "turn-2-explicit".into(),
        explicit_ids: vec!["ship".into()],
        ..turn1.clone()
    };
    let r2_exp = route_turn(&rel_dir, &db_path, &turn2_explicit, false, None, None).unwrap();
    assert_eq!(r2_exp.selected_skills.len(), 1);
    assert_eq!(r2_exp.selected_skills[0].id, "ship");

    let mut ledger = Ledger::open(&db_path).unwrap();
    let comp = ledger.compact("claude", "sess-dedup-1").unwrap();
    assert_eq!(comp.context_epoch, 1);
    assert!(comp.restored_skills.contains(&"ship".to_string()));
    assert!(comp.restored_skills.contains(&"worktrunk".to_string()));

    let turn3_after_compact = RouteRequest {
        turn_id: "turn-3".into(),
        context_epoch: comp.context_epoch,
        ..turn1
    };
    let r3 = route_turn(&rel_dir, &db_path, &turn3_after_compact, false, None, None).unwrap();
    let ids3: HashSet<String> = r3.selected_skills.iter().map(|s| s.id.clone()).collect();
    assert!(ids3.contains("ship"));
    assert!(ids3.contains("worktrunk"));
}

#[test]
fn test_stage_b_trivial_greeting_and_math_skips_cleanly() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());

    let req = RouteRequest {
        runtime: "claude".into(),
        session_id: "sess-math-1".into(),
        turn_id: "t-math".into(),
        prompt: "Hi! What is 2 + 2?".into(),
        profile: "coding".into(),
        pack_digest: String::new(),
        context_epoch: 0,
        origin: "USER".into(),
        explicit_ids: vec![],
        extra_catalog_dirs: vec![],
        confidence_threshold: None,
    };
    let resp = route_turn(&rel_dir, &db_path, &req, false, None, None).unwrap();
    assert_eq!(resp.stage, "stage_b_skip");
    assert!(resp.selected_skills.is_empty());
    assert!(resp.rendered_block.is_empty());
}

#[test]
fn test_five_harness_hook_contracts() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());
    let opts = HookOptions::default();

    // 1. Claude: UserPromptSubmit -> PreToolUse deny -> PreCompact -> SessionStart(compact)
    let claude_ups = handle_hook(
        "claude",
        "UserPromptSubmit",
        &json!({
            "session_id": "s-claude",
            "prompt_id": "p1",
            "prompt": "Ship changes and open a fork PR"
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        claude_ups["hookSpecificOutput"]["hookEventName"],
        "UserPromptSubmit"
    );
    assert!(claude_ups["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap()
        .contains("ship"));

    let claude_deny = handle_hook(
        "claude",
        "PreToolUse",
        &json!({
            "session_id": "s-claude",
            "tool_name": "Bash",
            "tool_input": { "command": "git push origin feat/x" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        claude_deny["hookSpecificOutput"]["permissionDecision"],
        "deny"
    );

    let claude_precompact = handle_hook(
        "claude",
        "PreCompact",
        &json!({ "session_id": "s-claude" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(claude_precompact, json!({}));

    let claude_restore = handle_hook(
        "claude",
        "SessionStart",
        &json!({ "session_id": "s-claude", "source": "compact" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        claude_restore["hookSpecificOutput"]["hookEventName"],
        "SessionStart"
    );
    assert!(claude_restore["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap()
        .contains("<raven-restored-skills"));

    // 2. Codex: continue:true envelope + compact restore + PreToolUse deny
    let codex_ups = handle_hook(
        "codex",
        "UserPromptSubmit",
        &json!({
            "session_id": "s-codex",
            "prompt": "Ship changes via fork PR"
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(codex_ups["continue"], true);
    assert!(codex_ups["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap()
        .contains("ship"));

    let codex_restore = handle_hook(
        "codex",
        "SessionStart",
        &json!({ "session_id": "s-codex", "source": "compact" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(codex_restore["continue"], true);
    assert!(codex_restore["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap()
        .contains("<raven-restored-skills"));

    let codex_deny = handle_hook(
        "codex",
        "PreToolUse",
        &json!({
            "session_id": "s-codex",
            "tool_name": "shell",
            "tool_input": { "command": "gh pr create" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        codex_deny["hookSpecificOutput"]["permissionDecision"],
        "deny"
    );

    // 3. Copilot: dual additionalContext + preToolUse deny + PreCompact snake_case
    let copilot_ups = handle_hook(
        "copilot",
        "userPromptSubmitted",
        &json!({
            "sessionId": "s-copilot",
            "prompt": "Ship changes via fork PR"
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert!(copilot_ups["additionalContext"]
        .as_str()
        .unwrap()
        .contains("ship"));
    assert_eq!(
        copilot_ups["additionalContext"],
        copilot_ups["hookSpecificOutput"]["additionalContext"]
    );

    let copilot_deny = handle_hook(
        "copilot",
        "preToolUse",
        &json!({
            "sessionId": "s-copilot",
            "toolName": "powershell",
            "toolArgs": { "command": "git push origin main" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(copilot_deny["permissionDecision"], "deny");
    assert_eq!(
        copilot_deny["hookSpecificOutput"]["permissionDecision"],
        "deny"
    );

    let copilot_compact = handle_hook(
        "copilot",
        "PreCompact",
        &json!({ "session_id": "s-copilot" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(copilot_compact, json!({}));

    // 4. DSH: Claude-compatible envelope
    let dsh_ups = handle_hook(
        "dsh",
        "UserPromptSubmit",
        &json!({
            "session_id": "s-dsh",
            "prompt": "Use wt switch -c worktree"
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        dsh_ups["hookSpecificOutput"]["hookEventName"],
        "UserPromptSubmit"
    );
    assert!(dsh_ups["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap()
        .contains("worktrunk"));

    // 5. Hermes: pre_llm_call -> pre_tool_call block -> post_compaction context
    let hermes_llm = handle_hook(
        "hermes",
        "pre_llm_call",
        &json!({
            "session_id": "s-hermes",
            "extra": { "user_message": "Ship changes and create fork PR" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert!(hermes_llm["context"].as_str().unwrap().contains("ship"));

    let hermes_block = handle_hook(
        "hermes",
        "pre_tool_call",
        &json!({
            "session_id": "s-hermes",
            "tool_name": "exec",
            "tool_input": { "command": "git push origin feat/y" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(hermes_block["action"], "block");
    assert!(!hermes_block["message"].as_str().unwrap().is_empty());

    let hermes_compact = handle_hook(
        "hermes",
        "post_compaction",
        &json!({ "session_id": "s-hermes" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert!(hermes_compact["context"]
        .as_str()
        .unwrap()
        .contains("<raven-restored-skills"));
}

#[test]
fn test_sync_dry_run_and_idempotent_temp_home_apply() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());
    let fake_home = tmp.path().join("fake_home");
    fs::create_dir_all(fake_home.join(".claude")).unwrap();
    let claude_md = fake_home.join(".claude/CLAUDE.md");
    fs::write(&claude_md, "# User Custom Rules\nKeep my manual header.\n").unwrap();

    // Dry-run must not mutate fake_home
    let dry = run_sync(&rel_dir, &fake_home, &db_path, "raven-skillpack", &[], false).unwrap();
    assert!(dry.dry_run);
    assert!(dry.actions.iter().all(|a| !a.applied));
    assert!(!fake_home.join(".codex/AGENTS.md").exists());
    assert_eq!(
        fs::read_to_string(&claude_md).unwrap(),
        "# User Custom Rules\nKeep my manual header.\n"
    );

    // Apply writes marker-bounded blocks and hook configs atomically
    let applied = run_sync(&rel_dir, &fake_home, &db_path, "raven-skillpack", &[], true).unwrap();
    assert!(!applied.dry_run);
    assert!(applied.actions.iter().all(|a| a.applied && a.status == "updated"));

    let md_after = fs::read_to_string(&claude_md).unwrap();
    assert!(md_after.contains("# User Custom Rules"));
    assert!(md_after.contains(MARKER_BEGIN));
    assert!(md_after.contains(MARKER_END));
    assert!(fake_home.join(".codex/hooks.json").exists());
    assert!(fake_home.join(".copilot/hooks/raven-skillpack.json").exists());
    assert!(fake_home.join(".dsh/raven-skillpack-hooks.json").exists());
    assert!(fake_home.join(".hermes/SOUL.md").exists());

    // Second apply is strictly idempotent
    let second = run_sync(&rel_dir, &fake_home, &db_path, "raven-skillpack", &[], true).unwrap();
    assert!(second
        .actions
        .iter()
        .all(|a| !a.applied && a.status == "unchanged"));
}

#[test]
fn test_copilot_json_string_tool_args_camel_case_and_compaction_restore() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());
    let opts = HookOptions::default();

    let ups = handle_hook(
        "copilot",
        "userPromptSubmitted",
        &json!({
            "sessionId": "s-cop-str",
            "prompt": "Ship changes and open a fork PR"
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        ups["hookSpecificOutput"]["hookEventName"],
        "userPromptSubmitted"
    );

    let tool_args_str = json!({ "command": "git -C repo push origin feat/x" }).to_string();
    let deny = handle_hook(
        "copilot",
        "preToolUse",
        &json!({
            "sessionId": "s-cop-str",
            "toolName": "powershell",
            "toolArgs": tool_args_str
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(deny["permissionDecision"], "deny");
    assert_eq!(deny["hookSpecificOutput"]["hookEventName"], "preToolUse");

    let pre_compact = handle_hook(
        "copilot",
        "PreCompact",
        &json!({ "sessionId": "s-cop-str" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(pre_compact, json!({}));

    let ledger = Ledger::open(&db_path).unwrap();
    assert_eq!(ledger.current_epoch("copilot", "s-cop-str").unwrap(), 1);

    let session_start = handle_hook(
        "copilot",
        "sessionStart",
        &json!({ "sessionId": "s-cop-str", "source": "compact" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        session_start["hookSpecificOutput"]["hookEventName"],
        "sessionStart"
    );
    assert!(session_start["additionalContext"]
        .as_str()
        .unwrap()
        .contains("<raven-restored-skills"));
    assert_eq!(ledger.current_epoch("copilot", "s-cop-str").unwrap(), 1);

    let pre_compact2 = handle_hook(
        "copilot",
        "PreCompact",
        &json!({ "sessionId": "s-cop-str" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(pre_compact2, json!({}));
    assert_eq!(ledger.current_epoch("copilot", "s-cop-str").unwrap(), 2);

    let next_turn = handle_hook(
        "copilot",
        "userPromptSubmitted",
        &json!({ "sessionId": "s-cop-str", "prompt": "Hi" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert!(next_turn["additionalContext"]
        .as_str()
        .unwrap()
        .contains("<raven-restored-skills"));
    assert_eq!(ledger.current_epoch("copilot", "s-cop-str").unwrap(), 2);

    let after_drain = handle_hook(
        "copilot",
        "userPromptSubmitted",
        &json!({ "sessionId": "s-cop-str", "prompt": "Hi" }).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(after_drain, json!({}));
}

#[test]
fn test_sync_dsh_powershell_quoting_spaces_and_copilot_dual_shells() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());
    let fake_home = tmp.path().join("fake home");
    let bin_with_spaces = r"C:\Program Files\Raven Tools\raven-skillpack.exe";

    let report = run_sync(
        &rel_dir,
        &fake_home,
        &db_path,
        bin_with_spaces,
        &["claude".into(), "dsh".into(), "copilot".into()],
        true,
    )
    .unwrap();
    assert!(report.actions.iter().all(|a| a.applied));

    let dsh_json: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(fake_home.join(".dsh/raven-skillpack-hooks.json")).unwrap(),
    )
    .unwrap();
    let dsh_cmd = dsh_json["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
        .as_str()
        .unwrap();
    if cfg!(windows) {
        assert!(dsh_cmd.starts_with(&format!("& \"{}\" hook dsh UserPromptSubmit", bin_with_spaces)));
    } else {
        assert!(dsh_cmd.starts_with(&format!("\"{}\" hook dsh UserPromptSubmit", bin_with_spaces)));
    }
    assert_eq!(dsh_json["hooks"]["SessionStart"][0]["matcher"], "compact");

    let copilot_json: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(fake_home.join(".copilot/hooks/raven-skillpack.json")).unwrap(),
    )
    .unwrap();
    let cop_entry = &copilot_json["hooks"]["preToolUse"][0];
    assert!(cop_entry["powershell"]
        .as_str()
        .unwrap()
        .starts_with(&format!("& \"{}\" hook copilot preToolUse", bin_with_spaces)));
    assert!(cop_entry["bash"]
        .as_str()
        .unwrap()
        .starts_with(&format!("\"{}\" hook copilot preToolUse", bin_with_spaces)));

    let renamed_bin = r"C:\Custom Bin Dir\custom-router.exe";
    let resync = run_sync(
        &rel_dir,
        &fake_home,
        &db_path,
        renamed_bin,
        &["claude".into()],
        true,
    )
    .unwrap();
    assert!(resync.actions.iter().any(|a| a.target == "claude-hooks" && a.applied));
    let claude_json: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(fake_home.join(".claude/settings.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(claude_json["hooks"]["UserPromptSubmit"].as_array().unwrap().len(), 1);
    assert!(claude_json["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
        .as_str()
        .unwrap()
        .starts_with(&format!("\"{}\" hook claude UserPromptSubmit", renamed_bin)));
}

#[test]
fn test_sync_fail_closed_invalid_json_and_corrupted_markers() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());
    let fake_home = tmp.path().join("fake_home");
    fs::create_dir_all(fake_home.join(".claude")).unwrap();
    fs::write(fake_home.join(".claude/settings.json"), "{ invalid json").unwrap();

    let err = run_sync(
        &rel_dir,
        &fake_home,
        &db_path,
        "raven-skillpack",
        &["claude".into()],
        true,
    );
    assert!(err.is_err());

    assert!(upsert_managed_block(
        &format!("# Header\n{}\nbody without end", MARKER_BEGIN),
        "new body",
        "digest123"
    )
    .is_err());
    assert!(upsert_managed_block(
        &format!("# Header\n{}\nbody without begin", MARKER_END),
        "new body",
        "digest123"
    )
    .is_err());
    assert!(upsert_managed_block(
        &format!("{}\nreversed\n{}", MARKER_END, MARKER_BEGIN),
        "new body",
        "digest123"
    )
    .is_err());
}

#[test]
fn test_multiclause_conversion_plus_ship_routes_to_ship() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());

    let req = RouteRequest {
        runtime: "claude".into(),
        session_id: "sess-multi-conv".into(),
        turn_id: "t-conv-ship".into(),
        prompt: "Convert #1E293B to RGB and then ship these changes via open a fork PR".into(),
        profile: "coding".into(),
        pack_digest: String::new(),
        context_epoch: 0,
        origin: "USER".into(),
        explicit_ids: vec![],
        extra_catalog_dirs: vec![],
        confidence_threshold: None,
    };
    let resp = route_turn(&rel_dir, &db_path, &req, false, None, None).unwrap();
    assert!(resp.selected_skills.iter().any(|s| s.id == "ship"));
}

#[test]
fn test_pretooluse_no_false_block_on_echo_and_catches_flags() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());
    let opts = HookOptions::default();

    let echo_ok = handle_hook(
        "claude",
        "PreToolUse",
        &json!({
            "session_id": "s-gate-regex",
            "tool_name": "Bash",
            "tool_input": { "command": "echo \"git push\" && git commit -m \"mentions desloppify\"" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert!(echo_ok.get("hookSpecificOutput").is_none());

    let git_flag_deny = handle_hook(
        "claude",
        "PreToolUse",
        &json!({
            "session_id": "s-gate-regex",
            "tool_name": "run_in_terminal",
            "tool_input": { "command": "git.exe -C repo push origin feat/a" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        git_flag_deny["hookSpecificOutput"]["permissionDecision"],
        "deny"
    );

    let gh_flag_deny = handle_hook(
        "claude",
        "PreToolUse",
        &json!({
            "session_id": "s-gate-regex",
            "tool_name": "pwsh",
            "tool_input": { "command": "gh.exe -R owner/repo pr create --title test" }
        })
        .to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert_eq!(
        gh_flag_deny["hookSpecificOutput"]["permissionDecision"],
        "deny"
    );
}

#[test]
fn test_parse_frontmatter_multiline_yaml_triggers_and_tags() {
    let md = "---\nname: ship\ndescription: Ship workflow\ntriggers:\n  - open a fork PR\n  - \"git push release\"\ntags:\n  - release\n  - pr\n---\n# Ship\n";
    let (name, desc, _body, tags) = parse_frontmatter(md);
    assert_eq!(name.as_deref(), Some("ship"));
    assert_eq!(desc, "Ship workflow");
    assert_eq!(
        tags,
        vec![
            "open a fork PR".to_string(),
            "git push release".to_string(),
            "release".to_string(),
            "pr".to_string()
        ]
    );
}

#[test]
fn test_sync_preserves_third_party_hooks_sharing_hook_event_args() {
    let tmp = tempdir().unwrap();
    let (rel_dir, db_path) = build_fixture_release(tmp.path());
    let fake_home = tmp.path().join("fake_home");
    fs::create_dir_all(fake_home.join(".claude")).unwrap();
    fs::create_dir_all(fake_home.join(".codex")).unwrap();

    let everos_claude = json!({
        "hooks": {
            "SessionStart": [{
                "hooks": [{
                    "type": "command",
                    "command": "python everos_mcp.py hook claude SessionStart",
                    "timeout": 16
                }]
            }],
            "UserPromptSubmit": [{
                "hooks": [{
                    "type": "command",
                    "command": "python everos_mcp.py hook claude UserPromptSubmit",
                    "timeout": 18
                }]
            }]
        }
    });
    fs::write(
        fake_home.join(".claude/settings.json"),
        serde_json::to_string_pretty(&everos_claude).unwrap(),
    )
    .unwrap();

    let everos_codex = json!({
        "hooks": {
            "SessionStart": [{
                "hooks": [{
                    "type": "command",
                    "command": "python everos_mcp.py hook codex SessionStart",
                    "timeout": 16
                }]
            }],
            "UserPromptSubmit": [{
                "hooks": [{
                    "type": "command",
                    "command": "python everos_mcp.py hook codex UserPromptSubmit",
                    "timeout": 18
                }]
            }]
        }
    });
    fs::write(
        fake_home.join(".codex/hooks.json"),
        serde_json::to_string_pretty(&everos_codex).unwrap(),
    )
    .unwrap();

    run_sync(&rel_dir, &fake_home, &db_path, "raven-skillpack", &[], true).unwrap();

    let claude_after: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fake_home.join(".claude/settings.json")).unwrap())
            .unwrap();
    for ev in ["SessionStart", "UserPromptSubmit"] {
        let arr = claude_after["hooks"][ev].as_array().unwrap();
        assert_eq!(arr.len(), 2, "expected everos + raven-skillpack in claude {}", ev);
        let cmds: Vec<&str> = arr
            .iter()
            .filter_map(|e| e["hooks"][0]["command"].as_str())
            .collect();
        assert!(cmds.iter().any(|c| c.contains("everos_mcp.py")));
        assert!(cmds.iter().any(|c| c.contains("raven-skillpack")));
    }

    let codex_after: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fake_home.join(".codex/hooks.json")).unwrap())
            .unwrap();
    for ev in ["SessionStart", "UserPromptSubmit"] {
        let arr = codex_after["hooks"][ev].as_array().unwrap();
        assert_eq!(arr.len(), 2, "expected everos + raven-skillpack in codex {}", ev);
        let cmds: Vec<&str> = arr
            .iter()
            .filter_map(|e| e["hooks"][0]["command"].as_str())
            .collect();
        assert!(cmds.iter().any(|c| c.contains("everos_mcp.py")));
        assert!(cmds.iter().any(|c| c.contains("raven-skillpack")));
    }

    let second = run_sync(&rel_dir, &fake_home, &db_path, "raven-skillpack", &[], true).unwrap();
    assert!(second
        .actions
        .iter()
        .all(|a| !a.applied && a.status == "unchanged"));
}
