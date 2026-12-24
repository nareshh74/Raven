//! Unit and integration tests for Stage B clause gating, budget packing, SQLite ledger, compaction, and PreToolUse gates.

use raven_skillpack::builder::{build_release, render_startup_block, run_doctor};
use raven_skillpack::hook::{handle_hook, HookOptions};
use raven_skillpack::ledger::Ledger;
use raven_skillpack::router::{
    evaluate_stage_b, pack_turn_skills, route_turn, route_turn_scoped, StageBDecision,
};
use raven_skillpack::stage_c::parse_stage_c_response;
use raven_skillpack::sync::{run_sync, upsert_managed_block, MARKER_BEGIN, MARKER_END};
use raven_skillpack::types::{
    build_manifest_from_dirs, default_gated_tool_classes, estimate_tokens, parse_frontmatter,
    sha256_bytes, DoctorTarget, ManifestSkill, PackCategory, RefFileEntry, RouteRequest,
    TURN_MAX_SKILLS, TURN_MAX_TOKENS,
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
fn test_startup_demoted_skills_are_directives_not_full_bodies() {
    let tmp = tempdir().unwrap();
    let universal = tmp.path().join("univ");
    let coding = tmp.path().join("coding");
    for (dir, ids) in [
        (
            &universal,
            &[
                "caveman",
                "i-have-adhd",
                "verify-and-stop",
                "ponytail",
                "surgical-patch",
            ][..],
        ),
        (&coding, &["codebase-memory-mcp", "trail-code"][..]),
    ] {
        for id in ids {
            let skill_dir = dir.join(id);
            fs::create_dir_all(&skill_dir).unwrap();
            fs::write(
                skill_dir.join("SKILL.md"),
                format!("---\nname: {id}\ndescription: Guidance for {id}\n---\n# {id}\nFull body for {id}.\n"),
            )
            .unwrap();
        }
    }
    let manifest = build_manifest_from_dirs(&universal, &coding).unwrap();
    let ponytail = manifest.skills.iter().find(|s| s.id == "ponytail").unwrap();
    assert_eq!(ponytail.tier, 0);
    for trigger in ["hld", "rfc", "system design", "architecture", "yagni"] {
        assert!(
            ponytail.triggers.iter().any(|t| t == trigger),
            "missing ponytail trigger {trigger}: {:?}",
            ponytail.triggers
        );
    }
    for include_coding in [false, true] {
        let startup = render_startup_block(&manifest.skills, include_coding).unwrap();
        assert!(startup.contains("tier0=4"));
        for id in ["caveman", "i-have-adhd", "ponytail", "verify-and-stop"] {
            assert!(startup.contains(&format!("Full body for {id}.")));
        }
        for id in ["surgical-patch", "codebase-memory-mcp", "trail-code"] {
            assert!(!startup.contains(&format!("Full body for {id}.")));
            if include_coding || id == "surgical-patch" {
                assert!(startup.contains(&format!("- `{id}`")));
            }
        }
    }
}

#[test]
fn test_removed_diagram_skill_has_no_automatic_route_or_export_gate() {
    let valid = ["diagram-design", "visual-explainer"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(matches!(
        evaluate_stage_b(
            "Use archify to create an architecture diagram.",
            "USER",
            &[],
            &valid
        ),
        StageBDecision::Ambiguous { .. }
    ));
    assert!(default_gated_tool_classes("archify").is_empty());
    for id in ["diagram-design", "visual-explainer"] {
        assert_eq!(default_gated_tool_classes(id), vec!["diagram_export"]);
        match evaluate_stage_b(
            &format!("Use {id} to draw the system."),
            "USER",
            &[],
            &valid,
        ) {
            StageBDecision::FastPath { skills, .. } => assert_eq!(skills[0].0, id),
            other => panic!("expected diagram route for {id}, got {other:?}"),
        }
    }
}

#[test]
fn test_scoped_route_excludes_removed_diagram_skills_from_manifest_and_catalog() {
    for from_catalog in [false, true] {
        let tmp = tempdir().unwrap();
        let udir = tmp.path().join("univ");
        let cdir = tmp.path().join("coding");
        let extra_dir = tmp.path().join("extra");
        fs::create_dir_all(&udir).unwrap();
        fs::create_dir_all(&cdir).unwrap();
        fs::create_dir_all(&extra_dir).unwrap();
        for id in [
            "archify",
            "archify-review",
            "archify-tuning",
            "diagram-design",
            "visual-explainer",
        ] {
            let dir = if from_catalog { &extra_dir } else { &cdir };
            fs::create_dir_all(dir.join(id)).unwrap();
            fs::write(
                dir.join(id).join("SKILL.md"),
                format!("---\nname: {id}\ndescription: {id} architecture diagram\n---\n# {id}\nDraw an architecture diagram.\n"),
            )
            .unwrap();
        }
        let manifest = build_manifest_from_dirs(&udir, &cdir).unwrap();
        let mpath = tmp.path().join("skill-packs.json");
        fs::write(&mpath, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
        let report = build_release(&mpath, &tmp.path().join("releases")).unwrap();
        let db_path = tmp.path().join("ledger.sqlite");
        if from_catalog {
            let roots = raven_skillpack::catalog::default_roots(
                &tmp.path().join("home"),
                tmp.path(),
                "raven-code",
                &[extra_dir.to_string_lossy().into_owned()],
            );
            let indexed = raven_skillpack::catalog::reindex(&db_path, &roots).unwrap();
            assert_eq!(indexed.indexed, 5);
        }
        for (turn, id) in [
            "archify",
            "archify-review",
            "archify-tuning",
            "diagram-design",
            "visual-explainer",
        ]
        .into_iter()
        .enumerate()
        {
            let req = RouteRequest {
                runtime: "raven-code".into(),
                session_id: format!("removed-diagram-{turn}"),
                turn_id: format!("turn-{turn}"),
                context_epoch: 0,
                pack_digest: report.pack_digest.clone(),
                profile: "coding".into(),
                prompt: format!("Use {id} to create an architecture diagram."),
                explicit_ids: vec![id.into()],
                extra_catalog_dirs: if from_catalog {
                    vec![extra_dir.to_string_lossy().into_owned()]
                } else {
                    vec![]
                },
                origin: "USER".into(),
                confidence_threshold: None,
            };
            let result = route_turn_scoped(
                Path::new(&report.release_dir),
                &db_path,
                &req,
                false,
                None,
                None,
                tmp.path(),
            )
            .unwrap();
            assert!(
                result
                    .selected_skills
                    .iter()
                    .all(|s| !s.id.contains("archify")),
                "removed skill routed from_catalog={from_catalog}: {:?}",
                result.selected_skills,
            );
            assert!(result
                .deferred_skills
                .iter()
                .all(|s| !s.contains("archify")));
            assert!(!result.rendered_block.contains("archify"));
            if id == "archify" {
                let mut stale = serde_json::to_value(&result).unwrap();
                stale["selected_skills"] = json!([{
                    "id": "manifest/archify", "digest": "retired", "tokens": 1,
                    "mode": "full", "confidence": 1.0, "reason": "cached",
                }]);
                stale["deferred_skills"] = json!(["catalog-deadbeef/archify"]);
                stale["rendered_block"] = json!("archify cached body");
                Ledger::open(&db_path)
                    .unwrap()
                    .record_turn(
                        &req.runtime,
                        &req.session_id,
                        &req.pack_digest,
                        &req.turn_id,
                        0,
                        &[],
                        &[],
                        &stale.to_string(),
                        true,
                    )
                    .unwrap();
                let cached = route_turn_scoped(
                    Path::new(&report.release_dir),
                    &db_path,
                    &req,
                    false,
                    None,
                    None,
                    tmp.path(),
                )
                .unwrap();
                assert!(cached
                    .selected_skills
                    .iter()
                    .all(|s| !s.id.contains("archify")));
                assert!(!cached.rendered_block.contains("archify"));
                let mut implicit_req = req.clone();
                implicit_req.explicit_ids.clear();
                implicit_req.turn_id.push_str("-implicit");
                let implicit = route_turn_scoped(
                    Path::new(&report.release_dir),
                    &db_path,
                    &implicit_req,
                    false,
                    None,
                    None,
                    tmp.path(),
                )
                .unwrap();
                assert!(implicit
                    .selected_skills
                    .iter()
                    .all(|s| !s.id.contains("archify")));
                assert!(!implicit.rendered_block.contains("archify"));
            }
            if ["diagram-design", "visual-explainer"].contains(&id) {
                assert!(
                    result
                        .selected_skills
                        .iter()
                        .any(|s| s.id.rsplit('/').next() == Some(id)),
                    "diagram skill not routed from_catalog={from_catalog}: {:?}",
                    result.selected_skills,
                );
            }
        }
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
    Ledger::open(&db_path).unwrap();
    (rel_dir, db_path)
}

#[test]
fn test_hermes_worktree_gate_recovers_with_a_verified_release_manual_read() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let manual = tmp.path().join("coding/worktrunk/SKILL.md");
    let local_copy = tmp.path().join("extra/worktrunk");
    fs::create_dir_all(&local_copy).unwrap();
    fs::write(local_copy.join("SKILL.md"), "# Different Worktrunk manual\n").unwrap();
    let opts = HookOptions {
        extra_dirs: vec![tmp.path().join("extra").to_string_lossy().into_owned()],
        ..HookOptions::default()
    };
    let roots = raven_skillpack::catalog::default_roots(
        tmp.path(), tmp.path(), "hermes", &opts.extra_dirs,
    );
    raven_skillpack::catalog::reindex(&db, &roots).unwrap();
    let hook = |event, payload: serde_json::Value| {
        handle_hook("hermes", event, &payload.to_string(), &release, &db, &opts).unwrap()
    };
    let gate = |session, command| {
        hook("pre_tool_call", json!({"session_id":session, "cwd":tmp.path(),
            "tool_name":"terminal", "tool_input":{"command":command}}))
    };
    let observe = |tool, input, result| {
        hook("post_tool_call", json!({"session_id":"worktree", "cwd":tmp.path(),
            "tool_name":tool, "tool_input":input, "extra":{"status":"ok", "result":result}}));
    };
    hook("pre_llm_call", json!({"session_id":"worktree", "cwd":tmp.path(),
        "extra":{"user_message":"Raven is not starting"}}));
    let command = "wt switch -c fix/startup";
    assert_eq!(gate("worktree", command)["action"], "block");
    observe("skill_view", json!({"name":"worktrunk"}), json!({
        "success":true, "skill_dir":local_copy, "content":"# Different Worktrunk manual"
    }));
    let denied = gate("worktree", command);
    assert_eq!(denied["action"], "block");

    observe("read_file", json!({"path":manual,"limit":1}), json!({"content":"partial"}));
    assert_eq!(gate("worktree", command)["action"], "block");
    observe("read_file", json!({"path":manual}), json!({"error":"read failed"}));
    assert_eq!(gate("worktree", command)["action"], "block");
    let body = fs::read_to_string(&manual).unwrap();
    fs::write(&manual, "# Changed since the release was built\n").unwrap();
    observe("read_file", json!({"path":manual}), json!({"content":"# Changed since the release was built"}));
    assert_eq!(gate("worktree", command)["action"], "block");
    fs::write(&manual, &body).unwrap();
    observe("read_file", json!({"path":manual}), json!({"content":body}));
    for command in [command, "git worktree add -b fix/startup ../scratch"] {
        assert_eq!(gate("worktree", command), json!({}));
    }
    assert_eq!(gate("other-session", command)["action"], "block");
    assert_eq!(gate("worktree", "git push origin fix/startup")["action"], "block");
    let message = denied["message"].as_str().unwrap().replace('\\', "/");
    assert!(message.contains("read_file"));
    assert!(message.contains(&manual.to_string_lossy().replace('\\', "/")), "{message}");
    assert!(!message.contains("/worktrunk "));
}

#[test]
fn test_hermes_worktree_recovery_still_requires_manifest_references() {
    let tmp = tempdir().unwrap();
    let references = tmp.path().join("coding/worktrunk/references");
    fs::create_dir_all(&references).unwrap();
    let checklist = references.join("checklist.md");
    fs::write(&checklist, "# Check the branch base\n").unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let opts = HookOptions::default();
    let hook = |event, payload: serde_json::Value| {
        handle_hook("hermes", event, &payload.to_string(), &release, &db, &opts).unwrap()
    };
    let observe = |path: &Path| {
        hook("post_tool_call", json!({"session_id":"worktree", "cwd":tmp.path(),
            "tool_name":"read_file", "tool_input":{"path":path},
            "extra":{"status":"ok", "result":{"content":fs::read_to_string(path).unwrap()}}}));
    };
    let gate = || {
        hook("pre_tool_call", json!({"session_id":"worktree", "cwd":tmp.path(),
            "tool_name":"terminal", "tool_input":{"command":"wt switch -c fix/startup"}}))
    };
    let manual = tmp.path().join("coding/worktrunk/SKILL.md");
    observe(&manual);
    let denied = gate();
    assert_eq!(denied["action"], "block");
    assert!(denied["message"].as_str().unwrap().contains("references/checklist.md"));
    observe(&checklist);
    observe(&manual);
    assert_eq!(gate(), json!({}));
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
    assert_eq!(hermes_compact, json!({}));
    let restored = handle_hook(
        "hermes",
        "pre_llm_call",
        &json!({"session_id":"s-hermes","extra":{"user_message":""}}).to_string(),
        &rel_dir,
        &db_path,
        &opts,
    )
    .unwrap();
    assert!(restored["context"]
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
    assert!(applied
        .actions
        .iter()
        .filter(|a| a.kind != "trust")
        .all(|a| a.applied && a.status == "updated"));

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
        .all(|a| !a.applied && (a.status == "unchanged" || a.kind == "trust")));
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
        .all(|a| !a.applied && (a.status == "unchanged" || a.kind == "trust")));
}
#[test]
fn test_track_b_fts_schema_and_fail_open() {
    let tmp = tempdir().unwrap();
    let db = tmp.path().join("state.sqlite3");
    Ledger::open(&db).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch("CREATE VIRTUAL TABLE fts_probe USING fts5(body);")
        .unwrap();
    for table in [
        "skill_catalog",
        "skill_catalog_fts",
        "catalog_roots",
        "skill_telemetry",
    ] {
        conn.prepare(&format!("SELECT * FROM {table}")).unwrap();
    }
    let out = handle_hook(
        "copilot",
        "postToolUse",
        "{}",
        tmp.path(),
        &db,
        &HookOptions::default(),
    )
    .unwrap();
    assert!(out.is_null() || out == json!({}));
}

#[test]
fn test_track_b_sync_registers_verified_read_observers() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let home = tmp.path().join("home");
    run_sync(&release, &home, &db, "raven-skillpack", &[], true).unwrap();
    for (path, events) in [
        (home.join(".codex/hooks.json"), vec!["PostToolUse"]),
        (home.join(".claude/settings.json"), vec!["PostToolUse"]),
        (
            home.join(".dsh/raven-skillpack-hooks.json"),
            vec!["PostToolUse"],
        ),
        (
            home.join(".copilot/hooks/raven-skillpack.json"),
            vec!["postToolUse", "preCompact"],
        ),
    ] {
        let value: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
        for event in events {
            assert!(value["hooks"][event].is_array(), "missing {event}");
        }
    }
    let hermes = fs::read_to_string(home.join(".hermes/config.yaml")).unwrap();
    assert!(hermes.contains("post_tool_call:"));
    assert!(hermes.contains("post_compaction:"));
}

#[test]
fn test_track_b_catalog_incremental_scope_dedup_and_collisions() {
    use raven_skillpack::catalog::{default_roots, reindex, search};
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let workspace = tmp.path().join("work");
    let a = home.join(".agents/skills/novel");
    let b = home.join(".copilot/skills/novel");
    for path in [&a, &b] {
        fs::create_dir_all(path).unwrap();
        fs::write(path.join("SKILL.md"), "---\nname: novel\ndescription: quasar calibration\n---\n# Calibrate\nMeasure quasar flux.").unwrap();
    }
    let db = tmp.path().join("catalog.db");
    let roots = default_roots(&home, &workspace, "copilot", &[]);
    assert_eq!(reindex(&db, &roots).unwrap().indexed, 2);
    assert_eq!(reindex(&db, &roots).unwrap().unchanged, 2);
    let found = search(&db, &roots, "quasar").unwrap();
    assert_eq!(found.len(), 1);
    assert!(found[0].skill_md_path.contains(".copilot"));
    fs::write(
        b.join("SKILL.md"),
        "---\nname: novel\ndescription: quasar spectroscopy\n---\nDifferent content.",
    )
    .unwrap();
    reindex(&db, &roots).unwrap();
    let found = search(&db, &roots, "quasar").unwrap();
    assert_eq!(found.len(), 2);
    assert!(found.iter().all(|s| s.id.contains("/novel")));
    let other = default_roots(&tmp.path().join("other"), &workspace, "copilot", &[]);
    assert!(search(&db, &other, "quasar").unwrap().is_empty());
}

#[test]
fn test_track_b_post_success_only_marks_canonical_reads() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    Ledger::open(&db).unwrap();
    let skill = tmp.path().join("coding/worktrunk/SKILL.md");
    let opts = HookOptions::default();
    let mut payload = json!({"sessionId":"read", "toolName":"view",
        "toolArgs":serde_json::to_string(&json!({"path":skill})).unwrap(),
        "toolResult":{"resultType":"failure","textResultForLlm":"error"}});
    for event in ["preToolUse", "postToolUse"] {
        handle_hook("copilot", event, &payload.to_string(), &release, &db, &opts).unwrap();
        assert!(Ledger::open(&db)
            .unwrap()
            .list_residency("copilot", "read")
            .unwrap()
            .is_empty());
    }
    payload["toolResult"]["resultType"] = json!("success");
    assert!(raven_skillpack::read_tracking::succeeded(
        "copilot",
        "postToolUse",
        &payload
    ));
    let manifest = raven_skillpack::router::load_release_manifest(&release).unwrap();
    handle_hook(
        "copilot",
        "postToolUse",
        &payload.to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    let rows = Ledger::open(&db)
        .unwrap()
        .list_residency("copilot", "read")
        .unwrap();
    assert_eq!(
        rows.len(),
        1,
        "path={skill:?}, sources={:?}",
        manifest
            .skills
            .iter()
            .map(|s| &s.source_dir)
            .collect::<Vec<_>>()
    );
    assert!(rows[0].refs_read.contains(&"SKILL.md".to_string()));
}

#[test]
fn test_track_b_fts_prompt_hook_cache_and_turn_disambiguation() {
    use raven_skillpack::catalog::{default_roots, reindex};
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let extra = tmp.path().join("extra");
    fs::create_dir_all(extra.join("quasar-calibrator")).unwrap();
    fs::write(extra.join("quasar-calibrator/SKILL.md"),
        "---\nname: quasar-calibrator\ndescription: quasar spectroscopy calibration\n---\n# Calibrate\nMeasure quasar flux.").unwrap();
    let dirs = vec![extra.to_string_lossy().to_string()];
    reindex(
        &db,
        &default_roots(&tmp.path().join("home"), tmp.path(), "copilot", &dirs),
    )
    .unwrap();
    let opts = HookOptions {
        extra_dirs: dirs,
        ..HookOptions::default()
    };
    let mut payload = json!({"sessionId":"fts","timestamp":1793750400000_u64,
        "cwd":tmp.path(),"prompt":"Use $quasar-calibrator for this quasar calibration"});
    let first = handle_hook(
        "copilot",
        "userPromptSubmitted",
        &payload.to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    assert!(first["additionalContext"]
        .as_str()
        .unwrap()
        .contains("quasar-calibrator"));
    let retry = handle_hook(
        "copilot",
        "userPromptSubmitted",
        &payload.to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    assert_eq!(first, retry);
    payload["timestamp"] = json!(1793750401000_u64);
    handle_hook(
        "copilot",
        "userPromptSubmitted",
        &payload.to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    let turns: i64 = conn
        .query_row(
            "SELECT count(*) FROM turn_route_cache WHERE session_id='fts'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(turns, 2);
    let hits: i64 = conn
        .query_row(
            "SELECT count(*) FROM skill_telemetry WHERE decision='cache_hit'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(hits, 1);
}

#[test]
fn test_native_skill_calls_verify_reads_only_after_success() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let directory = tmp.path().join("coding/ship");
    for (runtime, event, result) in [
        (
            "claude",
            "PostToolUse",
            json!({"tool_response":{"success":true}}),
        ),
        (
            "codex",
            "PostToolUse",
            json!({"tool_response":"Skill body."}),
        ),
        (
            "copilot",
            "postToolUse",
            json!({"toolResult":{"resultType":"success"}}),
        ),
        (
            "opencode",
            "tool.execute.after",
            json!({"output":{"output":"Skill body.","metadata":{"exit":0,"directory":directory}}}),
        ),
        (
            "hermes",
            "post_tool_call",
            json!({"extra":{"status":"ok","result":json!({"skill_dir":directory}).to_string()}}),
        ),
    ] {
        for tool in ["Skill", "skill", "read_skill"] {
            let session = format!("{runtime}-{tool}");
            let mut payload = json!({
                "sessionID":session, "session_id":session, "cwd":tmp.path(),
                "tool":tool, "tool_name":tool, "args":{"skill":"ship"},
                "tool_input":{"skill":"ship"}
            });
            payload
                .as_object_mut()
                .unwrap()
                .extend(result.as_object().unwrap().clone());
            let mut failed = payload.clone();
            failed["session_id"] = json!(format!("{session}-failed"));
            failed["sessionID"] = failed["session_id"].clone();
            failed["error"] = json!("Error: skill lookup failed");
            handle_hook(
                runtime,
                event,
                &failed.to_string(),
                &release,
                &db,
                &HookOptions::default(),
            )
            .unwrap();
            assert!(Ledger::open(&db)
                .unwrap()
                .list_residency(runtime, &format!("{session}-failed"))
                .unwrap()
                .is_empty());

            handle_hook(
                runtime,
                event,
                &payload.to_string(),
                &release,
                &db,
                &HookOptions::default(),
            )
            .unwrap();
            handle_hook(
                runtime,
                event,
                &payload.to_string(),
                &release,
                &db,
                &HookOptions::default(),
            )
            .unwrap();
            let rows = Ledger::open(&db)
                .unwrap()
                .list_residency(runtime, &session)
                .unwrap();
            assert_eq!(rows.len(), 1, "{runtime} {tool}");
            assert!(rows[0].refs_read.contains(&"SKILL.md".to_string()));
            let conn = rusqlite::Connection::open(&db).unwrap();
            let count: i64 = conn.query_row(
                "SELECT count(*) FROM skill_telemetry WHERE session_id=?1 AND event_name='verified_read'
                 AND decision='skill_tool' AND ref_path='SKILL.md'",
                [session], |row| row.get(0),
            ).unwrap();
            assert_eq!(count, 1, "{runtime} {tool}");
        }
    }
}

#[test]
fn test_track_b_all_harnesses_verify_manual_and_reference_reads() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    for (runtime, event, result) in [
        (
            "claude",
            "PostToolUse",
            json!({"tool_response":{"file":{"content":"read"}}}),
        ),
        (
            "codex",
            "PostToolUse",
            json!({"tool_response":{"exit_code":0}}),
        ),
        (
            "dsh",
            "PostToolUse",
            json!({"tool_response":{"success":true}}),
        ),
        (
            "copilot",
            "postToolUse",
            json!({"toolResult":{"resultType":"success"}}),
        ),
        (
            "hermes",
            "post_tool_call",
            json!({"extra":{"status":"ok","result":"{\"exit_code\":0}"}}),
        ),
        (
            "opencode",
            "tool.execute.after",
            json!({"output":{"output":"Skill body.","metadata":{"exit":0}}}),
        ),
    ] {
        for path in [
            tmp.path().join("coding/ship/SKILL.md"),
            tmp.path().join("coding/ship/references/pr-checklist.md"),
        ] {
            let mut payload =
                json!({"session_id":runtime,"tool_name":"Read","tool_input":{"file_path":path}});
            payload
                .as_object_mut()
                .unwrap()
                .extend(result.as_object().unwrap().clone());
            handle_hook(
                runtime,
                event,
                &payload.to_string(),
                &release,
                &db,
                &HookOptions::default(),
            )
            .unwrap();
        }

        let rows = Ledger::open(&db)
            .unwrap()
            .list_residency(runtime, runtime)
            .unwrap();
        assert_eq!(rows.len(), 1, "{runtime}");
        assert!(
            rows[0].refs_read.contains(&"SKILL.md".to_string()),
            "{runtime}"
        );
        assert!(
            rows[0]
                .refs_read
                .contains(&"references/pr-checklist.md".to_string()),
            "{runtime}"
        );
        let conn = rusqlite::Connection::open(&db).unwrap();
        let mut stmt = conn.prepare(
            "SELECT decision FROM skill_telemetry WHERE runtime=?1 AND session_id=?1
             AND event_name='verified_read' ORDER BY id",
        ).unwrap();
        let decisions = stmt.query_map([runtime], |row| row.get::<_, String>(0))
            .unwrap().collect::<rusqlite::Result<Vec<_>>>().unwrap();
        assert_eq!(decisions, ["read", "read_ref"], "{runtime}");
    }
}

#[test]
fn test_hermes_skill_view_reference_without_skill_directory() {
    use raven_skillpack::catalog::{default_roots, reindex};
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let extra = tmp.path().join("extra");
    fs::create_dir_all(extra.join("reference-reader/references")).unwrap();
    fs::write(extra.join("reference-reader/SKILL.md"),
        "---\nname: reference-reader\ndescription: Read references\n---\n# Reference reader\n").unwrap();
    fs::write(extra.join("reference-reader/references/guide.md"), "# Guide\n").unwrap();
    let dirs = vec![extra.to_string_lossy().to_string()];
    reindex(&db, &default_roots(&tmp.path().join("home"), tmp.path(), "hermes", &dirs)).unwrap();
    let opts = HookOptions { extra_dirs: dirs, ..HookOptions::default() };
    let mut payload = json!({
        "session_id":"hermes-reference","turn_id":"reference-turn","cwd":tmp.path(),
        "tool_name":"skill_view","tool_input":{"name":"reference-reader","file_path":"references/guide.md"},
        "extra":{"status":"ok","result":json!({
            "success":true,"name":"reference-reader","file":"references/guide.md",
            "content":"# Guide\n","file_type":".md"
        }).to_string()}
    });
    for _ in 0..2 {
        handle_hook("hermes", "post_tool_call", &payload.to_string(), &release, &db, &opts).unwrap();
    }
    let rows = Ledger::open(&db).unwrap().list_residency("hermes", "hermes-reference").unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].refs_read, vec!["references/guide.md"]);
    let conn = rusqlite::Connection::open(&db).unwrap();
    let count: i64 = conn.query_row(
        "SELECT count(*) FROM skill_telemetry WHERE session_id='hermes-reference' AND event_name='verified_read'",
        [], |row| row.get(0),
    ).unwrap();
    assert_eq!(count, 1);
    payload["tool_input"]["file_path"] = json!("SKILL.md");
    payload["extra"]["result"] = json!(json!({"success":true,"name":"reference-reader"}).to_string());
    handle_hook("hermes", "post_tool_call", &payload.to_string(), &release, &db, &opts).unwrap();
    payload["tool_name"] = json!("Read");
    payload["tool_input"] = json!({"file_path":extra.join("reference-reader/SKILL.md")});
    handle_hook("hermes", "post_tool_call", &payload.to_string(), &release, &db, &opts).unwrap();
    let count: i64 = conn.query_row(
        "SELECT count(*) FROM skill_telemetry WHERE session_id='hermes-reference' AND event_name='verified_read'",
        [], |row| row.get(0),
    ).unwrap();
    assert_eq!(count, 3, "distinct reference paths and delivery kinds must survive");
    let mut stmt = conn.prepare(
        "SELECT decision,ref_path FROM skill_telemetry
         WHERE session_id='hermes-reference' AND event_name='verified_read' ORDER BY id"
    ).unwrap();
    let evidence = stmt.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))
        .unwrap().collect::<rusqlite::Result<Vec<_>>>().unwrap();
    assert_eq!(evidence, vec![
        ("read_ref".to_string(), "references/guide.md".to_string()),
        ("skill_tool".to_string(), "SKILL.md".to_string()),
        ("read".to_string(), "SKILL.md".to_string()),
    ]);
    payload["session_id"] = json!("hermes-escape");
    payload["tool_name"] = json!("skill_view");
    payload["tool_input"] = json!({
        "name":"reference-reader","file_path":tmp.path().join("coding/ship/references/pr-checklist.md")
    });
    handle_hook("hermes", "post_tool_call", &payload.to_string(), &release, &db, &opts).unwrap();
    assert!(Ledger::open(&db).unwrap().list_residency("hermes", "hermes-escape").unwrap().is_empty());

    let copy_root = tmp.path().join("copies");
    fs::create_dir_all(copy_root.join("reference-reader/references")).unwrap();
    for file in ["SKILL.md", "references/guide.md"] {
        fs::copy(extra.join("reference-reader").join(file), copy_root.join("reference-reader").join(file)).unwrap();
    }
    let mut opts = opts;
    opts.extra_dirs.push(copy_root.to_string_lossy().to_string());
    reindex(&db, &default_roots(&tmp.path().join("home"), tmp.path(), "hermes", &opts.extra_dirs)).unwrap();
    payload["session_id"] = json!("hermes-ambiguous");
    payload["tool_input"]["file_path"] = json!("references/guide.md");
    handle_hook("hermes", "post_tool_call", &payload.to_string(), &release, &db, &opts).unwrap();
    assert!(Ledger::open(&db).unwrap().list_residency("hermes", "hermes-ambiguous").unwrap().is_empty());
}

#[test]
fn test_telemetry_reference_migration_preserves_existing_rows() {
    let tmp = tempdir().unwrap();
    let (_, db) = build_fixture_release(tmp.path());
    Ledger::open(&db).unwrap().telemetry(
        "copilot", "legacy", "turn", "verified_read", "ship", "read", None, 0.0, "ok"
    ).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute("DROP INDEX skill_telemetry_verified_read_call_identity", []).unwrap();
    conn.execute("ALTER TABLE skill_telemetry DROP COLUMN call_id", []).unwrap();
    Ledger::open_hook(&db).unwrap();
    let mut stmt = conn.prepare("PRAGMA table_info(skill_telemetry)").unwrap();
    let columns = stmt.query_map([], |row| row.get::<_, String>(1)).unwrap()
        .collect::<rusqlite::Result<Vec<_>>>().unwrap();
    assert!(!columns.iter().any(|column| column == "call_id"), "hooks must not migrate");
    drop(stmt);
    for _ in 0..2 {
        Ledger::open(&db).unwrap();
    }
    let legacy: (String, String, String) = conn.query_row(
        "SELECT decision,ref_path,call_id FROM skill_telemetry WHERE session_id='legacy'",
        [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    ).unwrap();
    assert_eq!(legacy, ("read".to_string(), String::new(), String::new()));
    let version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0)).unwrap();
    assert_eq!(version, 1);
    let ledger = Ledger::open_hook(&db).unwrap();
    for reference in ["SKILL.md", "SKILL.md", "references/guide.md"] {
        ledger.telemetry_with_ref(
            "copilot", "migrated", "turn", "verified_read", "ship", "read", None, 0.0, "ok", reference, ""
        ).unwrap();
    }
    let count: i64 = conn.query_row(
        "SELECT count(*) FROM skill_telemetry WHERE session_id='migrated' AND decision='read'",
        [], |row| row.get(0),
    ).unwrap();
    assert_eq!(count, 2);
}

#[test]
fn test_opencode_post_tool_call_ids_and_unverified_failures() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let mut payload = json!({
        "sessionID": "opencode", "turn_id": "same-turn", "cwd": tmp.path(), "tool": "read",
        "args": {"file_path": tmp.path().join("coding/ship/SKILL.md")},
        "output": {"output": "Skill body.", "metadata": {"exit": 0}}
    });
    for (session, call_id, metadata) in [
        ("opencode", "call-1", json!({"exit": 0})),
        ("opencode", "call-1", json!({"exit": 0})),
        ("opencode", "call-2", json!({"exit": 0})),
        ("failed", "call-3", json!({"error": "read failed"})),
    ] {
        payload["sessionID"] = json!(session);
        payload["callID"] = json!(call_id);
        payload["output"]["metadata"] = metadata;
        handle_hook("opencode", "tool.execute.after", &payload.to_string(), &release, &db,
                    &HookOptions::default()).unwrap();
    }
    let conn = rusqlite::Connection::open(&db).unwrap();
    let mut stmt = conn.prepare(
        "SELECT call_id FROM skill_telemetry WHERE event_name='verified_read' ORDER BY call_id"
    ).unwrap();
    let calls = stmt.query_map([], |row| row.get::<_, String>(0)).unwrap()
        .collect::<rusqlite::Result<Vec<_>>>().unwrap();
    assert_eq!(calls, ["call-1", "call-2"]);
    let status: String = conn.query_row(
        "SELECT status FROM skill_telemetry WHERE session_id='failed' AND event_name='tool.execute.after'",
        [], |row| row.get(0),
    ).unwrap();
    assert_eq!(status, "unverified");
    assert!(Ledger::open(&db).unwrap().list_residency("opencode", "failed").unwrap().is_empty());
}

#[test]
fn test_read_failure_envelopes_do_not_mark_skills_verified() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let conn = rusqlite::Connection::open(&db).unwrap();
    let markdown = "# Skill manual\nUse the word \"error\" when reporting a failure.";
    for (session, runtime, event, result, verified) in [
        ("truncated", "opencode", "tool.execute.after",
         json!({"output":{"output":markdown,"metadata":{"exit":0,"truncated":true}}}), false),
        ("json-error", "codex", "PostToolUse",
         json!({"tool_response":"{\"error\":\"example\"}"}), true),
        ("json-exit", "copilot", "postToolUse",
         json!({"toolResult":{"resultType":"success","textResultForLlm":"{\"exit_code\":1}"}}), true),
        ("markdown", "copilot", "postToolUse",
         json!({"toolResult":{"resultType":"success","textResultForLlm":markdown}}), true),
    ] {
        let mut payload = json!({
            "session_id": session, "tool_name": "Read",
            "tool_input": {"file_path": tmp.path().join("coding/ship/SKILL.md")},
        });
        payload.as_object_mut().unwrap().extend(result.as_object().unwrap().clone());
        handle_hook(runtime, event, &payload.to_string(), &release, &db, &HookOptions::default())
            .unwrap();

        let status: String = conn.query_row(
            "SELECT status FROM skill_telemetry WHERE session_id=?1 AND event_name=?2",
            [session, event], |row| row.get(0),
        ).unwrap();
        let reads: i64 = conn.query_row(
            "SELECT count(*) FROM skill_telemetry WHERE session_id=?1 AND event_name='verified_read'",
            [session], |row| row.get(0),
        ).unwrap();
        assert_eq!((status.as_str(), reads), if verified { ("ok", 1) } else { ("unverified", 0) }, "{session}");
    }
}

#[test]
fn test_native_skill_read_rejects_ambiguous_ids() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let mut manifest = raven_skillpack::router::load_release_manifest(&release).unwrap();
    let mut duplicate = manifest.skills.iter().find(|skill| skill.id == "ship").unwrap().clone();
    let directory = tmp.path().join("duplicate/ship");
    fs::create_dir_all(&directory).unwrap();
    fs::write(directory.join("SKILL.md"), "# Different ship skill").unwrap();
    duplicate.source_dir = directory.to_string_lossy().to_string();
    duplicate.skill_md_path = directory.join("SKILL.md").to_string_lossy().to_string();
    manifest.skills.push(duplicate);
    raven_skillpack::read_tracking::mark_verified_read(
        "copilot", "ambiguous", "turn", "", "Skill", Some(&json!({"skill":"ship"})),
        &json!({"cwd":tmp.path()}), &manifest, &db, &[],
    ).unwrap();
    assert!(Ledger::open(&db).unwrap().list_residency("copilot", "ambiguous").unwrap().is_empty());
}

#[test]
fn test_track_b_eight_readers_during_reindex_and_locked_cli_fail_open() {
    use raven_skillpack::catalog::{default_roots, reindex};
    use std::sync::{Arc, Barrier};
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let extra = tmp.path().join("extra");
    fs::create_dir_all(extra.join("burst")).unwrap();
    fs::write(
        extra.join("burst/SKILL.md"),
        "---\ndescription: burst indexing\n---\n# Burst",
    )
    .unwrap();
    let dirs = vec![extra.to_string_lossy().to_string()];
    let roots = default_roots(&tmp.path().join("home"), tmp.path(), "copilot", &dirs);
    reindex(&db, &roots).unwrap();
    let barrier = Arc::new(Barrier::new(9));
    std::thread::scope(|scope| {
        let mut readers = Vec::new();
        for n in 0..8 {
            let barrier = barrier.clone();
            let db = &db;
            let release = &release;
            let roots = &roots;
            readers.push(scope.spawn(move || {
                barrier.wait();
                for i in 0..4 {
                    let _ = raven_skillpack::catalog::search(db,roots,"burst").unwrap();
                    let output = handle_hook("copilot","userPromptSubmitted",
                        &json!({"sessionId":format!("burst-{n}"),"timestamp":i,"prompt":"Use $burst"}).to_string(),
                        release,db,&HookOptions::default());
                    assert!(output.is_ok());
                }
            }));
        }
        barrier.wait();
        for i in 0..4 {
            fs::write(
                extra.join("burst/SKILL.md"),
                format!("---\ndescription: burst indexing {i}\n---\n# Burst"),
            )
            .unwrap();
            reindex(&db, &roots).unwrap();
        }
        for reader in readers {
            reader.join().unwrap();
        }
    });
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch("BEGIN IMMEDIATE").unwrap();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_raven-skillpack"))
        .args(["hook", "copilot", "userPromptSubmitted", "--release"])
        .arg(&release)
        .arg("--db")
        .arg(&db)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"sessionId":"locked","prompt":"Use $worktrunk"}"#)
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert!(
        output.stdout.is_empty(),
        "{:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(output.stderr.is_empty());
    conn.execute_batch("ROLLBACK").unwrap();
}

#[test]
fn test_track_b_hermes_new_session_compaction_restores_next_call() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let opts = HookOptions::default();
    handle_hook(
        "hermes",
        "pre_llm_call",
        &json!({"session_id":"old",
        "extra":{"turn_id":"t","user_message":"Use $worktrunk"}})
        .to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    let observed = handle_hook(
        "hermes",
        "post_compaction",
        &json!({"session_id":"new",
        "extra":{"old_session_id":"old"}})
        .to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    assert_eq!(observed, json!({}));
    let restored = handle_hook(
        "hermes",
        "pre_llm_call",
        &json!({"session_id":"new",
        "extra":{"turn_id":"t2","user_message":""}})
        .to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    assert!(restored["context"].as_str().unwrap().contains("worktrunk"));
}

#[test]
fn test_track_b_owned_sync_trust_release_upgrade_and_doctor() {
    use raven_skillpack::sync::run_sync_with_options;
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let home = tmp.path().join("home");
    fs::create_dir_all(home.join(".codex")).unwrap();
    fs::create_dir_all(home.join(".agents/skills/diagnose")).unwrap();
    fs::write(
        home.join(".agents/skills/diagnose/SKILL.md"),
        "# Diagnose\nInspect errors.",
    )
    .unwrap();
    let codex_config = "# preserve\n[features]\nhooks = true\n\n[hooks.state.'everos:pre_tool_use:0:0']\ntrusted_hash = 'modified' # keep\n\n[hooks.state.'everos:post_tool_use:0:0']\ntrusted_hash = 'modified'\n";
    fs::write(home.join(".codex/config.toml"), codex_config).unwrap();
    fs::create_dir_all(home.join(".hermes")).unwrap();
    let everos = "    - command: 'python everos.py'\n      timeout: 7 # keep\n";
    fs::write(
        home.join(".hermes/config.yaml"),
        format!("# preserve\nhooks_auto_accept: true\nhooks:\n  pre_llm_call:\n{everos}"),
    )
    .unwrap();
    raven_skillpack::sync::run_sync_with_options(
        &release,
        &home,
        &db,
        "raven-skillpack",
        &[],
        true,
        false,
        &[],
    )
    .unwrap();
    assert_eq!(
        fs::read_to_string(home.join(".codex/config.toml")).unwrap(),
        codex_config
    );
    raven_skillpack::sync::run_sync_with_options(
        &release,
        &home,
        &db,
        "raven-skillpack",
        &[],
        true,
        true,
        &[],
    )
    .unwrap();
    let trusted = fs::read_to_string(home.join(".codex/config.toml")).unwrap();
    assert!(trusted.starts_with(codex_config));
    assert!(fs::read_to_string(home.join(".hermes/config.yaml"))
        .unwrap()
        .contains(everos));
    let health = raven_skillpack::install::installation_health(&home, &db, &release).unwrap();
    assert_eq!(health["ok"], true, "{health}");
    let old_hooks = fs::read_to_string(home.join(".codex/hooks.json")).unwrap();
    fs::write(
        tmp.path().join("coding/worktrunk/SKILL.md"),
        "---\nname: worktrunk\ndescription: Updated worktree guidance\n---\n# Worktrunk\nUse wt.",
    )
    .unwrap();
    let manifest =
        build_manifest_from_dirs(&tmp.path().join("univ"), &tmp.path().join("coding")).unwrap();
    let mpath = tmp.path().join("updated.json");
    fs::write(&mpath, serde_json::to_string(&manifest).unwrap()).unwrap();
    let next = build_release(&mpath, &tmp.path().join("releases")).unwrap();
    let report = run_sync_with_options(
        Path::new(&next.release_dir),
        &home,
        &db,
        "raven-skillpack",
        &[],
        true,
        false,
        &[],
    )
    .unwrap();
    assert_eq!(
        fs::read_to_string(home.join(".codex/hooks.json")).unwrap(),
        old_hooks
    );
    assert_eq!(
        fs::read_to_string(home.join(".codex/config.toml")).unwrap(),
        trusted
    );
    assert!(report
        .actions
        .iter()
        .any(|a| a.target == "codex-trust" && a.status == "trusted"));
    let dry = run_sync_with_options(
        Path::new(&next.release_dir),
        &home,
        &db,
        "raven-skillpack",
        &[],
        false,
        false,
        &[],
    )
    .unwrap();
    assert!(dry
        .actions
        .iter()
        .all(|a| a.status == "unchanged" || a.status == "trusted"));
    let ownership: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(tmp.path().join("install_manifest.json")).unwrap(),
    )
    .unwrap();
    assert!(ownership
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["harness"] == "hermes"));
    let hooks = home.join(".codex/hooks.json");
    let altered = fs::read_to_string(&hooks)
        .unwrap()
        .replacen("\"timeout\":5", "\"timeout\":9", 1)
        .replacen("\"timeout\": 5", "\"timeout\": 9", 1);
    fs::write(&hooks, altered).unwrap();
    assert!(run_sync_with_options(
        Path::new(&next.release_dir),
        &home,
        &db,
        "raven-skillpack",
        &[],
        true,
        false,
        &[]
    )
    .is_err());
}

#[test]
fn test_track_b_safe_deploy_binary_and_unavailable_catalog_root() {
    let tmp = tempdir().unwrap();
    let source = tmp.path().join("source.exe");
    let dest = tmp.path().join("bin/raven-skillpack.exe");
    fs::write(&source, b"first").unwrap();
    raven_skillpack::install::deploy_binary(&source, &dest).unwrap();
    fs::write(&source, b"second").unwrap();
    raven_skillpack::install::deploy_binary(&source, &dest).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), b"second");
    assert!(raven_skillpack::install::deploy_binary(&dest, &dest).is_err());
    use raven_skillpack::catalog::{default_roots, reindex};
    let root = tmp.path().join("explicit");
    fs::create_dir_all(root.join("retained")).unwrap();
    fs::write(root.join("retained/SKILL.md"), "# Retained").unwrap();
    let roots = default_roots(
        tmp.path(),
        tmp.path(),
        "claude",
        &[root.to_string_lossy().to_string()],
    );
    let db = tmp.path().join("state.db");
    reindex(&db, &roots).unwrap();
    fs::rename(&root, tmp.path().join("offline")).unwrap();
    assert!(!reindex(&db, &roots).unwrap().unavailable_roots.is_empty());
    let conn = rusqlite::Connection::open(&db).unwrap();
    assert_eq!(
        conn.query_row::<i64, _, _>("SELECT count(*) FROM skill_catalog", [], |r| r.get(0))
            .unwrap(),
        1
    );
}

#[test]
fn test_track_b_catalog_and_verified_reads_reject_link_escapes() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let approved = tmp.path().join("approved");
    let outside = tmp.path().join("unapproved");
    fs::create_dir_all(approved.join("safe/references")).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::write(approved.join("safe/SKILL.md"), "# Safe\nSafe instructions.").unwrap();
    fs::write(outside.join("SKILL.md"), "# Escape\nOutside instructions.").unwrap();
    fs::write(outside.join("private.md"), "Do not record an outside read.").unwrap();
    fn link(target: &Path, path: &Path) {
        #[cfg(windows)]
        {
            let output = std::process::Command::new("cmd.exe")
                .args(["/D", "/C", "mklink", "/J"])
                .arg(path.to_string_lossy().replace('/', "\\"))
                .arg(target.to_string_lossy().replace('/', "\\"))
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, path).unwrap();
    }
    link(&outside, &approved.join("escape"));
    link(&outside, &approved.join("safe/references/escape"));
    let dirs = vec![approved.to_string_lossy().to_string()];
    let roots = raven_skillpack::catalog::default_roots(
        &tmp.path().join("home"),
        tmp.path(),
        "copilot",
        &dirs,
    );
    let report = raven_skillpack::catalog::reindex(&db, &roots).unwrap();
    assert_eq!(report.indexed, 1);
    assert!(raven_skillpack::catalog::search(&db, &roots, "Escape")
        .unwrap()
        .is_empty());
    let opts = HookOptions {
        extra_dirs: dirs,
        ..HookOptions::default()
    };
    for path in [
        approved.join("escape/SKILL.md"),
        approved.join("safe/references/escape/private.md"),
    ] {
        let payload = json!({"sessionId":"escape","cwd":tmp.path(),"toolName":"view",
            "toolArgs":{"path":path},"toolResult":{"resultType":"success"}});
        handle_hook(
            "copilot",
            "postToolUse",
            &payload.to_string(),
            &release,
            &db,
            &opts,
        )
        .unwrap();
    }
    assert!(Ledger::open(&db)
        .unwrap()
        .list_residency("copilot", "escape")
        .unwrap()
        .is_empty());
}
#[test]
fn test_review_unavailable_preferred_copy_keeps_available_duplicate() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let preferred = home.join(".copilot/skills/duplicate");
    let fallback = home.join(".agents/skills/duplicate");
    for path in [&preferred,&fallback] {
        fs::create_dir_all(path).unwrap();
        fs::write(path.join("SKILL.md"),"# Duplicate\nQuasar calibration.").unwrap();
    }
    let db = tmp.path().join("state.db");
    let roots = raven_skillpack::catalog::default_roots(&home,tmp.path(),"copilot",&[]);
    raven_skillpack::catalog::reindex(&db,&roots).unwrap();
    fs::remove_file(preferred.join("SKILL.md")).unwrap();
    let skills = raven_skillpack::catalog::search(&db,&roots,"Quasar").unwrap();
    assert_eq!(skills.len(),1);
    assert!(skills[0].skill_md_path.contains(".agents"));
}

#[test]
fn test_review_commented_hermes_header_remains_owned() {
    let tmp = tempdir().unwrap();
    let (release,db) = build_fixture_release(tmp.path());
    let home = tmp.path().join("home");
    fs::create_dir_all(home.join(".hermes")).unwrap();
    let yaml = home.join(".hermes/config.yaml");
    fs::write(&yaml,"hooks: # user hooks\n  pre_llm_call:\n    - command: python-everos\n").unwrap();
    run_sync(&release,&home,&db,"raven-skillpack",&["hermes".into()],true).unwrap();
    let manifest:serde_json::Value = serde_json::from_str(&fs::read_to_string(tmp.path().join("install_manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest.as_array().unwrap().iter().filter(|e|e["harness"] == "hermes").count(),4);
    let edited = fs::read_to_string(&yaml).unwrap().replacen("timeout: 5","timeout: 9",1);
    fs::write(&yaml,edited).unwrap();
    assert!(run_sync(&release,&home,&db,"raven-skillpack",&["hermes".into()],true).is_err());
}

#[test]
fn test_review_custom_home_isolates_cli_default_database() {
    for subcommand in ["reindex","sync"] {
        let tmp = tempdir().unwrap();
        let (release,_db) = build_fixture_release(tmp.path());
        let home = tmp.path().join("home");
        let sentinel = tmp.path().join("not-selected-home");
        fs::create_dir_all(home.join(".agents/skills/local")).unwrap();
        fs::write(home.join(".agents/skills/local/SKILL.md"),"# Local").unwrap();
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_raven-skillpack"));
        command.arg(subcommand).arg("--home").arg(&home)
            .env("USERPROFILE",&sentinel).env("HOME",&sentinel);
        if subcommand == "sync" {
            command.arg("--release").arg(&release).args(["--targets","copilot","--apply"]);
        } else {
            command.arg("--workspace").arg(tmp.path());
        }
        let result = command.output().unwrap();
        assert!(result.status.success(),"{}",String::from_utf8_lossy(&result.stderr));
        assert!(home.join(".raven/skillpack/state.sqlite3").exists(),"{subcommand}");
        assert!(!sentinel.join(".raven").exists(),"{subcommand}");
    }
}

#[test]
fn test_review_collision_reads_and_gates_use_routed_identity() {
    let tmp = tempdir().unwrap();
    let (release,db) = build_fixture_release(tmp.path());
    let extras = tmp.path().join("extra");
    fs::create_dir_all(extras.join("ship")).unwrap();
    fs::write(extras.join("ship/SKILL.md"),"---\nname: ship\ndescription: Ocean ship navigation\n---\n# Ship\nNavigate oceans.").unwrap();
    let dirs = vec![extras.to_string_lossy().to_string()];
    let roots = raven_skillpack::catalog::default_roots(tmp.path(),tmp.path(),"copilot",&dirs);
    raven_skillpack::catalog::reindex(&db,&roots).unwrap();
    let opts = HookOptions { extra_dirs:dirs,..HookOptions::default() };
    handle_hook("copilot","userPromptSubmitted",&json!({"sessionId":"collision","cwd":tmp.path(),
        "prompt":"Ship changes via fork PR and open a fork PR"}).to_string(),&release,&db,&opts).unwrap();
    let manifest = raven_skillpack::router::load_release_manifest(&release).unwrap();
    let digest = &manifest.skills.iter().find(|s|s.id == "ship").unwrap().sha256;
    let before = Ledger::open(&db).unwrap().list_residency("copilot","collision").unwrap();
    let selected_id = before.iter().find(|s|&s.content_digest == digest).unwrap().skill_id.clone();
    for path in [tmp.path().join("coding/ship/SKILL.md"),tmp.path().join("coding/ship/references/pr-checklist.md")] {
        handle_hook("copilot","postToolUse",&json!({"sessionId":"collision","cwd":tmp.path(),
            "toolName":"view","toolArgs":{"path":path},"toolResult":{"resultType":"success"}}).to_string(),
            &release,&db,&opts).unwrap();
    }
    let after = Ledger::open(&db).unwrap().list_residency("copilot","collision").unwrap();
    let row = after.iter().find(|s|s.skill_id == selected_id).unwrap();
    assert!(row.refs_read.contains(&"SKILL.md".into()));
    assert!(row.refs_read.contains(&"references/pr-checklist.md".into()));
    assert!(!after.iter().any(|s|s.skill_id == "ship"));
    let gate = handle_hook("copilot","preToolUse",&json!({"sessionId":"collision","cwd":tmp.path(),
        "toolName":"bash","toolArgs":{"command":"git push origin feature"}}).to_string(),&release,&db,&opts).unwrap();
    assert_ne!(gate["permissionDecision"],"deny");
}

#[test]
fn test_copilot_skill_tool_and_quoted_slash_activate_gated_skill() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let opts = HookOptions::default();

    let denied = handle_hook(
        "copilot",
        "preToolUse",
        &json!({"sessionId": "s-skill", "cwd": tmp.path(), "toolName": "bash", "toolArgs": {"command": "git push origin feat"}}).to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    assert_eq!(denied["permissionDecision"], "deny");

    handle_hook(
        "copilot",
        "postToolUse",
        &json!({
            "sessionId": "s-skill",
            "cwd": tmp.path(),
            "toolName": "skill",
            "toolArgs": {"skill": "ship"},
            "toolResult": {"resultType": "success"}
        })
        .to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();

    let allowed = handle_hook(
        "copilot",
        "preToolUse",
        &json!({"sessionId": "s-skill", "cwd": tmp.path(), "toolName": "bash", "toolArgs": {"command": "git push origin feat"}}).to_string(),
        &release,
        &db,
        &opts,
    )
    .unwrap();
    assert_ne!(allowed["permissionDecision"], "deny");

    let valid: std::collections::HashSet<String> = ["ship".to_string()].into_iter().collect();
    assert_eq!(
        raven_skillpack::router::extract_explicit_skill_ids(
            r#"The user explicitly invoked the "/ship" skill."#,
            &valid
        ),
        vec!["ship".to_string()]
    );
}

#[test]
fn test_home_flag_isolates_default_db_across_all_subcommands() {
    let tmp = tempdir().unwrap();
    let (release, _db) = build_fixture_release(tmp.path());
    let home = tmp.path().join("custom-home");
    let sentinel = tmp.path().join("sentinel-home");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&sentinel).unwrap();

    let run_cli = |args: &[&str], stdin_data: Option<&str>| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_raven-skillpack"));
        cmd.args(args)
            .env("USERPROFILE", &sentinel)
            .env("HOME", &sentinel)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if stdin_data.is_some() {
            cmd.stdin(std::process::Stdio::piped());
        }
        let mut child = cmd.spawn().unwrap();
        if let Some(data) = stdin_data {
            use std::io::Write;
            child.stdin.as_mut().unwrap().write_all(data.as_bytes()).unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "args={args:?} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    let home_s = home.to_string_lossy().to_string();
    let rel_s = release.to_string_lossy().to_string();
    let route_req = json!({
        "runtime": "claude",
        "session_id": "s1",
        "turn_id": "t1",
        "prompt": "ship PR",
        "profile": "coding"
    })
    .to_string();
    run_cli(&["route", "--home", &home_s, "--release", &rel_s], Some(&route_req));
    run_cli(&["hook", "claude", "UserPromptSubmit", "--home", &home_s, "--release", &rel_s], Some(r#"{"session_id":"s1","prompt":"hello"}"#));
    run_cli(&["compact", "--home", &home_s, "--runtime", "claude", "--session-id", "s1"], None);
    run_cli(&["mark-ref-read", "--home", &home_s, "--runtime", "claude", "--session-id", "s1", "--skill-id", "ship", "--ref-path", "SKILL.md"], None);
    run_cli(&["check-tool-gate", "--home", &home_s, "--release", &rel_s, "--runtime", "claude", "--session-id", "s1", "--tool-class", "git_push"], None);

    assert!(home.join(".raven").join("skillpack").join("state.sqlite3").exists());
    assert!(!sentinel.join(".raven").exists());
}

#[test]
fn test_deterministic_turn_id_distinct_prompts_and_stable_retry() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let req1 = RouteRequest {
        runtime: "claude".into(),
        session_id: "det-sess".into(),
        turn_id: String::new(),
        prompt: "Ship changes via fork PR".into(),
        profile: "coding".into(),
        pack_digest: String::new(),
        context_epoch: 0,
        origin: "USER".into(),
        explicit_ids: Vec::new(),
        extra_catalog_dirs: Vec::new(),
        confidence_threshold: None,
    };
    let req2 = RouteRequest {
        prompt: "Draw architecture diagram for auth service".into(),
        ..req1.clone()
    };
    let r1_first = route_turn(&release, &db, &req1, false, None, None).unwrap();
    let r2 = route_turn(&release, &db, &req2, false, None, None).unwrap();
    let r1_retry = route_turn(&release, &db, &req1, false, None, None).unwrap();
    let ids = |r: &raven_skillpack::types::RouteResponse| -> Vec<String> {
        r.selected_skills.iter().map(|s| s.id.clone()).collect()
    };
    assert_eq!(ids(&r1_first), ids(&r1_retry));
    assert_ne!(ids(&r1_first), ids(&r2));
    let id1 = raven_skillpack::router::deterministic_turn_id("det-sess", 0, &req1.prompt);
    let id2 = raven_skillpack::router::deterministic_turn_id("det-sess", 0, &req2.prompt);
    let id1_ws = raven_skillpack::router::deterministic_turn_id("det-sess", 0, "  Ship   changes via fork PR ");
    assert_ne!(id1, id2);
    assert_eq!(id1, id1_ws);
}

#[test]
fn test_patch_codex_trust_fresh_config_and_windows_literal_key() {
    let hooks_path = std::path::PathBuf::from(r"C:\Users\alice\.codex\hooks.json");
    let hooks = json!({
        "hooks": {
            "UserPromptSubmit": [{
                "hooks": [{
                    "type": "command",
                    "command": "raven-skillpack hook codex UserPromptSubmit --release C:/rel --db C:/db",
                    "timeout": 5,
                    "async": false
                }]
            }]
        }
    });
    let (patched, keys) = raven_skillpack::install::patch_codex_trust("", &hooks_path, &hooks).unwrap();
    assert_eq!(keys.len(), 1);
    assert!(
        patched.contains("[hooks.state.'C:\\Users\\alice\\.codex\\hooks.json:user_prompt_submit:0:0']"),
        "expected literal single-quoted TOML key, got:\n{patched}"
    );
    let drift = raven_skillpack::install::codex_trust_drift(&patched, &hooks_path, &hooks).unwrap();
    assert!(drift.is_empty(), "expected zero drift after patch, got {drift:?}");
}

#[test]
fn test_sync_dry_run_codex_trust_and_invalid_config_preflight_abort() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let home = tmp.path().join("home");
    fs::create_dir_all(home.join(".codex")).unwrap();

    // Dry-run when hooks.json does not yet exist must still report codex-trust pending & bytes_after > 0.
    let dry = raven_skillpack::sync::run_sync_with_options(
        &release,
        &home,
        &db,
        "raven-skillpack",
        &["codex".into()],
        false,
        true,
        &[],
    )
    .unwrap();
    let trust_action = dry.actions.iter().find(|a| a.target == "codex-trust").expect("codex-trust action in dry-run");
    assert!(trust_action.status.starts_with("pending:"), "status={}", trust_action.status);
    assert!(trust_action.bytes_after > 0);
    assert!(!home.join(".codex").join("hooks.json").exists());

    // Invalid config.toml must abort during preflight without writing hooks.json.
    fs::write(home.join(".codex").join("config.toml"), "[hooks\nbroken = [").unwrap();
    let err = raven_skillpack::sync::run_sync_with_options(
        &release,
        &home,
        &db,
        "raven-skillpack",
        &["codex".into()],
        true,
        true,
        &[],
    );
    assert!(err.is_err());
    assert!(!home.join(".codex").join("hooks.json").exists(), "hooks.json must not be mutated on preflight failure");
}

#[test]
fn test_hermes_yaml_inline_comments_quoted_merges_and_adjacent_comments() {
    let yaml = "\
hooks:
  pre_llm_call: # inline header comment
    - command: \"raven-skillpack hook hermes pre_llm_call --release /old --db /db\"
      timeout: 5
    # comment belonging to third-party hook
    - command: 'sh -c \"cat <<:EOF && echo - *\"'
      timeout: 10
";
    let mut cmds = std::collections::BTreeMap::new();
    cmds.insert(
        "pre_llm_call".to_string(),
        "raven-skillpack hook hermes pre_llm_call --release /new --db /db".to_string(),
    );
    let patched = raven_skillpack::hermes_yaml::patch(yaml, &cmds).unwrap();
    assert!(patched.contains("pre_llm_call: # inline header comment"));
    assert!(patched.contains("# comment belonging to third-party hook"));
    assert!(patched.contains("cat <<:EOF && echo - *"));
    assert!(patched.contains("--release /new --db /db"));
    assert!(!patched.contains("--release /old --db /db"));
}

#[test]
fn test_doctor_hermes_event_ownership_and_slash_normalization() {
    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let home = tmp.path().join("home");
    raven_skillpack::sync::run_sync_with_options(
        &release,
        &home,
        &db,
        "raven-skillpack",
        &[],
        true,
        true,
        &[],
    )
    .unwrap();
    let ok_before = raven_skillpack::install::installation_health(&home, &db, &release).unwrap();
    assert_eq!(ok_before["hermes"]["value"], true, "{ok_before}");

    // Replace backslashes with forward slashes in Hermes config.yaml -> still healthy.
    let hermes_cfg = home.join(".hermes").join("config.yaml");
    let orig = fs::read_to_string(&hermes_cfg).unwrap();
    let fwd = orig.replace("\\\\", "/");
    fs::write(&hermes_cfg, &fwd).unwrap();
    let ok_fwd = raven_skillpack::install::installation_health(&home, &db, &release).unwrap();
    assert_eq!(ok_fwd["hermes"]["value"], true, "{ok_fwd}");

    // Move pre_llm_call command under wrong event -> doctor must reject.
    let wrong_event = orig.replace("hook hermes pre_llm_call ", "hook hermes post_compaction ");
    fs::write(&hermes_cfg, &wrong_event).unwrap();
    let bad = raven_skillpack::install::installation_health(&home, &db, &release).unwrap();
    assert_eq!(bad["hermes"]["value"], false, "{bad}");
}

#[test]
fn test_codex_windows_hook_command_avoids_leading_quote_and_keeps_ownership() {
    assert!(raven_skillpack::install::owned_command(
        r#"C:\Users\alice\.raven\skillpack\bin\raven-skillpack.exe hook codex PreToolUse --release "C:\rel" --db "C:\db""#
    ));
    assert!(raven_skillpack::install::owned_command(
        r#"cmd /d /c call "C:\Program Files\raven-skillpack.exe" hook codex PreToolUse --release "C:\rel" --db "C:\db""#
    ));

    let tmp = tempdir().unwrap();
    let (release, db) = build_fixture_release(tmp.path());
    let home = tmp.path().join("home");
    fs::create_dir_all(home.join(".codex")).unwrap();
    fs::write(home.join(".codex/config.toml"), "[features]\nhooks = true\n").unwrap();

    raven_skillpack::sync::run_sync_with_options(
        &release,
        &home,
        &db,
        r"C:\Users\alice\.raven\skillpack\bin\raven-skillpack.exe",
        &["codex".into()],
        true,
        true,
        &[],
    )
    .unwrap();

    let hooks: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(home.join(".codex/hooks.json")).unwrap()).unwrap();
    let cmd = hooks["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
        .as_str()
        .unwrap();
    if cfg!(windows) {
        assert!(
            !cmd.starts_with('"'),
            "Codex Windows hook command must not start with a quote (PowerShell ParserError): {cmd}"
        );
        assert!(cmd.starts_with(r"C:\Users\alice\.raven\skillpack\bin\raven-skillpack.exe hook codex PreToolUse"));
    }
    let cfg_text = fs::read_to_string(home.join(".codex").join("config.toml")).unwrap();
    let drift = raven_skillpack::install::codex_trust_drift(
        &cfg_text,
        &home.join(".codex").join("hooks.json"),
        &hooks,
    )
    .unwrap();
    assert!(drift.is_empty(), "expected zero trust drift, got {drift:?}");
}



