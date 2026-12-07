"""Phase 1 shadow engine: parity corpus, isolation, fault/timeout, latency, discovery."""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from raven.agent.skills.router import SkillRouter, build_session_snapshot
from raven.agent.tools.skill_gates import SkillReadTracker
from raven.plugins import PluginNegotiationError, PluginRegistry, ServiceLocator
from raven.plugins.discover import DiscoveredPlugin, ManifestOrigin
from raven.plugins.manifest import PluginManifest
from raven.skills.protocol import SkillActivation
from raven.skills.shadow_hook import _observe_sync, observe_turn, snapshot_turn

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins-dist" / "raven-skill-kernel"
MANIFEST = PLUGIN_DIR / "raven_skill_kernel" / "raven-plugin.toml"


def _meta(name: str, **kw) -> SimpleNamespace:
    base = dict(
        id=f"workspace/{name}", name=name, description=f"{name} description",
        content=f"# {name}\n\n## Steps\n\nDo it.\n", source="workspace", content_digest=f"dig-{name}",
        triggers=(), keywords=(), paths=(), specialists=(), priority=0, always=False, always_apply=False,
        inject="full", disable_model_invocation=False, headings=(), path=f"{name}/SKILL.md",
    )
    base.update(kw)
    return SimpleNamespace(**base)


METAS = [
    _meta("postgres-migrate", description="Run PostgreSQL Alembic migrations", triggers=("run postgres migration",)),
    _meta("py-rules", paths=("src/**/*.py",), description="Python style rules"),
    _meta("always-on", always=True, source="localdir"),
    _meta("pack-skill", source="skillpack", description="x\x07<b>evil</b>"),
    _meta("deploy-docs", keywords=("deploy", "release"), description="Release deploy checklist"),
    _meta("noauto", disable_model_invocation=True),
]


def _engine():
    from raven_skill_kernel import build_skill_engine

    return build_skill_engine(None)


def _ctx(message: str, tracker=None, touched=(), router=None):
    router = router or SkillRouter(build_session_snapshot(METAS, session_key="s"))
    t = tracker or SkillReadTracker()
    for p in touched:
        t._touch(p, "s")
    return snapshot_turn(router=router, tracker=t, session_key="s", message=message, workspace=None)


def _legacy(ctx):
    return ctx.router.route(
        ctx.current_message, workspace=None, resident_keys=ctx.resident_keys,
        resident_names=ctx.resident_names, session_touched_paths=ctx.touched_paths,
    )


def _records(path: Path) -> list[dict]:
    from raven.skills.shadow_hook import flush_shadow_writes

    flush_shadow_writes()
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


CORPUS = [
    "/postgres-migrate please",
    "$py-rules and /deploy-docs",
    "edit src/app/main.py now",
    "run postgres migration on staging",
    "prepare the release deploy",
    "",
    "hello there",
    "/noauto go",
    "/nonexistent",
]


@pytest.mark.parametrize("source", ["router", "scent"])
def test_replay_corpus_has_no_unclassified_diffs(tmp_path, source):
    log = tmp_path / "shadow.jsonl"
    eng = _engine()
    for msg in CORPUS:
        ctx = _ctx(msg, touched=("src/lib/util.py",))
        legacy = _legacy(ctx)
        if source == "scent":  # scent only nominates: everything the lexical router would surface
            legacy = [h.skill.canonical_id for h in (*legacy.auto_loaded, *legacy.shortlisted)]
        _observe_sync(eng, ctx, legacy, source, 1.0, 500, str(log))
    recs = _records(log)
    assert len(recs) == len(CORPUS)
    assert all(r["unclassified_diffs"] == [] for r in recs)
    assert all(r["v2_error_class"] is None and not r["v2_timed_out"] for r in recs)
    if source == "router":
        assert all(r["diff_categories"] == [] for r in recs)
    raw = log.read_text(encoding="utf-8")
    assert "postgres migration" not in raw and "staging" not in raw  # no prompt text, hashes only


def _np(**kw):
    from raven_skill_kernel.shadow import NormalizedSkillPlan

    return NormalizedSkillPlan(**kw)


@pytest.mark.parametrize(
    ("legacy", "v2", "cat", "refs"),
    [
        (dict(skipped=("w/a",)), dict(explicit=("w/a",)), "INTENDED_P1_NO_EXPLICIT_TRUNCATION", 1),
        (dict(explicit=("w/a",)), dict(skipped=("w/a",)), "INTENDED_P3_LEDGER_DEDUP", 1),
        (dict(skipped=("w/a",)), dict(auto=("w/a",)), "INTENDED_P3_BUDGET_COMPACTION", 0),
        (dict(explicit=("p/x", "q/x")), dict(semantic=("p/x", "q/x")), "INTENDED_P1_DUPLICATE_DISAMBIGUATION", 1),
        (dict(), dict(explicit=("w/a", "w/b")), "INTENDED_P1_STACKED_SLASH", 2),
        (dict(), dict(explicit=("w/deploy",)), "INTENDED_P1_ONE_WORD_SLUG", 1),
    ],
)
def test_allowlist_categories(legacy, v2, cat, refs):
    from raven_skill_kernel.shadow import compare_plans

    cats, bad = compare_plans(_np(**legacy), _np(**v2), legacy_source="router", ref_syntax=refs)
    assert cat in cats and bad == ()


def test_unallowlisted_diff_is_flagged_and_logged(tmp_path):
    from raven_skill_kernel.shadow import build_record, write_shadow_diff_record

    rec = build_record(
        prompt="p", legacy=_np(auto=("w/a",)), legacy_source="router", v2=_np(auto=("w/zzz",)),
        legacy_ms=1, v2_ms=1, timed_out=False, error_class=None,
    )
    assert rec.unclassified_diffs == ("UNCLASSIFIED:auto",) and rec.diff_categories == ()
    log = tmp_path / "l.jsonl"
    write_shadow_diff_record(rec, str(log))
    assert _records(log)[0]["unclassified_diffs"] == ["UNCLASSIFIED:auto"]


def test_v2_scores_independently_of_core_router(monkeypatch):
    """Booby-trapped legacy router: V2 must not call it."""
    ctx = _ctx("run postgres migration on staging")

    def boom(*a, **k):
        raise AssertionError("V2 delegated to SkillRouter")

    monkeypatch.setattr(SkillRouter, "route", boom)
    monkeypatch.setattr(SkillRouter, "match_advisory_paths", boom)
    eng = _engine()
    plan = eng.plan_turn_fast(eng.resolve_input(ctx.current_message, "tui", ctx), ctx, read_only=True)
    assert plan.auto_ids == ("workspace/postgres-migrate",)


def test_index_cached_by_fingerprint():
    from raven_skill_kernel import bm25

    ctx = _ctx("hello")
    eng = _engine()
    eng.plan_turn_fast(eng.resolve_input("hello", "tui", ctx), ctx, read_only=True)
    assert bm25.get_index(ctx.catalog_fingerprint, ctx.skills) is bm25.get_index(ctx.catalog_fingerprint, ctx.skills)


def test_partial_residency_never_reads_as_full():
    tracker = SkillReadTracker()
    tracker.mark_read("py-rules", session_key="s", canonical_id="workspace/py-rules", resident_in_context=False)
    tracker.mark_read("deploy-docs", session_key="s", canonical_id="workspace/deploy-docs")
    entries = {e.skill_id: e for e in _engine().ledger_entries(_ctx("x", tracker=tracker))}
    assert entries["workspace/py-rules"].loaded_sections != "FULL"
    assert entries["workspace/deploy-docs"].loaded_sections == "FULL"


def test_startup_catalog_sorted_sanitized_and_frozen():
    cat = _engine().build_startup_catalog(SimpleNamespace(metas=METAS))
    keys = [(e.scope_priority, e.slug) for e in cat.entries]
    assert keys == sorted(keys)
    pack = next(e for e in cat.entries if e.slug == "pack-skill")
    assert not pack.trusted and "<" not in pack.description and "\x07" not in pack.description
    assert next(e for e in cat.entries if e.slug == "always-on").always_enabled
    with pytest.raises(AttributeError):
        cat.entries = ()  # type: ignore[misc]


def test_resolve_input_scope_qualified_and_plain():
    # Per HLD FR-1 & AD-2 (docs/design/skill-kernel-v2-hld.md), resolve_input uses leading-token-only
    # stacking so mid-sentence /scope/slug paths are never hijacked as skills.
    eng = _engine()
    res = eng.resolve_input("/project/foo /bar do work", "tui", None)
    assert [(r.scope, r.slug) for r in res.explicit_skills] == [("project", "foo"), (None, "bar")]
    assert res.remainder_text == "do work"

    mid = eng.resolve_input("use /project/foo and $bar", "tui", None)
    assert mid.explicit_skills == ()
    assert mid.action == "continue"

    shadow_res = eng.resolve_input_shadow("use /project/foo and $bar", "tui", None)
    assert [(r.scope, r.slug) for r in shadow_res.explicit_skills] == [("project", "foo"), (None, "bar")]


def test_zero_side_effects(monkeypatch, tmp_path):
    tracker = SkillReadTracker()
    tracker.mark_read("deploy-docs", session_key="s", canonical_id="workspace/deploy-docs")
    before = tracker.session_records(session_key="s") if hasattr(tracker, "session_records") else tracker.most_recent_records(session_key="s")

    def boom(*a, **k):
        raise AssertionError("shadow mutated tracker")

    monkeypatch.setattr(SkillReadTracker, "mark_read", boom)
    monkeypatch.setattr(SkillReadTracker, "observe_tool_call", boom)
    ctx = _ctx("/postgres-migrate and edit src/a.py", tracker=tracker)
    eng = _engine()
    plan = eng.plan_turn_fast(eng.resolve_input(ctx.current_message, "tui", ctx), ctx, read_only=True)
    assert plan.engine == "v2" and plan.explicit_ids == ("workspace/postgres-migrate",)
    after = tracker.most_recent_records(session_key="s")
    assert [r.canonical_id for r in after] == [r.canonical_id for r in before]


def test_semantic_skipped_in_shadow_makes_no_llm_call():
    import asyncio
    from types import SimpleNamespace

    eng = _engine()
    fat_msg = "Design a complete release workflow and deployment checklist across multiple services."
    ctx = _ctx(fat_msg)
    eligible_ctx = SimpleNamespace(**vars(ctx), use_for_skills=True)
    res = eng.resolve_input(fat_msg, "tui", eligible_ctx)
    base = eng.plan_turn_fast(res, eligible_ctx, read_only=True)
    out = asyncio.run(eng.plan_turn_semantic(base, res, eligible_ctx, read_only=True))
    assert "INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW" in out.warnings
    assert out.auto_ids == base.auto_ids

    short_ctx = _ctx("hi")
    short_res = eng.resolve_input("hi", "tui", short_ctx)
    short_base = eng.plan_turn_fast(short_res, short_ctx, read_only=True)
    short_out = asyncio.run(eng.plan_turn_semantic(short_base, short_res, short_ctx, read_only=True))
    assert "INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW" not in short_out.warnings


def test_spawn_plan_is_inert():
    from raven.skills.protocol import SkillRef, SpawnSkillRequest

    spec = _engine().plan_spawn(SpawnSkillRequest("s1", "raven_loop", (SkillRef("a"),)), None)
    assert spec.delivery_mode == "unsupported" and spec.resolved_skills == ()


def test_runtime_error_is_isolated_and_recorded(tmp_path):
    eng = _engine()

    def boom(*a, **k):
        raise RuntimeError("v2 bug")

    eng.plan_turn_fast = boom  # type: ignore[method-assign]
    ctx = _ctx("/postgres-migrate")
    legacy = _legacy(ctx)
    log = tmp_path / "s.jsonl"
    _observe_sync(eng, ctx, legacy, "router", 1.0, 25, str(log))
    rec = _records(log)[0]
    assert rec["v2_error_class"] == "RuntimeError" and rec["v2_plan_sha256"] is None
    assert _legacy(ctx).auto_loaded == legacy.auto_loaded


@pytest.mark.asyncio
async def test_timeout_does_not_stall_turn(tmp_path):
    eng = _engine()

    def slow(*a, **k):
        time.sleep(0.5)

    eng.plan_turn_fast = slow  # type: ignore[method-assign]
    ctx = _ctx("/postgres-migrate")
    log = tmp_path / "s.jsonl"
    t0 = time.perf_counter()
    await observe_turn(eng, ctx, legacy_plan=_legacy(ctx), legacy_source="router", legacy_ms=1.0, timeout_ms=25, log_path=str(log))
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, elapsed
    assert _records(log)[0]["v2_timed_out"] is True


@pytest.mark.asyncio
async def test_unwritable_log_never_raises(tmp_path):
    eng = _engine()
    ctx = _ctx("/postgres-migrate")
    await observe_turn(eng, ctx, legacy_plan=_legacy(ctx), legacy_source="router", legacy_ms=1.0, timeout_ms=25, log_path=str(tmp_path))


def test_warm_plan_turn_fast_p95_under_15ms():
    metas = [_meta(f"skill-{i}", description=f"topic{i} helper words", keywords=(f"kw{i}",)) for i in range(60)]
    router = SkillRouter(build_session_snapshot(metas, session_key="s"))
    ctx = _ctx("please run topic7 helper with /skill-3 on src/x.py", router=router)
    eng = _engine()
    res = eng.resolve_input(ctx.current_message, "tui", ctx)
    for _ in range(10):
        eng.plan_turn_fast(res, ctx, read_only=True)
    samples = []
    for _ in range(120):
        t = time.perf_counter()
        eng.plan_turn_fast(res, ctx, read_only=True)
        samples.append((time.perf_counter() - t) * 1000)
    p95 = statistics.quantiles(samples, n=20)[-1]
    print(f"WARM_P95_MS={p95:.3f}")
    assert p95 <= 15


def test_legacy_mode_never_imports_plugin_and_rollback():
    code = (
        "import sys\n"
        "from raven.plugins import PluginRegistry, PluginNegotiationError\n"
        "import raven.skills.shadow_hook\n"
        "from raven.plugins.discover import DiscoveredPlugin, ManifestOrigin\n"
        "from raven.plugins.manifest import PluginManifest\n"
        f"from pathlib import Path\nmf = PluginManifest.from_toml_path(Path(r'{MANIFEST}'))\n"
        "r = PluginRegistry(); r.activate([DiscoveredPlugin(mf, ManifestOrigin.USER, None)], skill_engine='legacy')\n"
        "assert r.negotiate_skill_engine('legacy') is None\n"
        "assert 'raven_skill_kernel' not in sys.modules\n"
        "try:\n    r.negotiate_skill_engine('shadow'); raise SystemExit('expected PluginNegotiationError')\n"
        "except PluginNegotiationError: pass\n"
        "r2 = PluginRegistry(); r2.activate([DiscoveredPlugin(mf, ManifestOrigin.USER, None)], skill_engine='shadow')\n"
        "assert r2.negotiate_skill_engine('shadow') is not None\n"
        "print('OK')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(PLUGIN_DIR.parents[1]),
        env={**__import__("os").environ, "PYTHONPATH": f"{PLUGIN_DIR.parents[1]}{__import__('os').pathsep}{PLUGIN_DIR}"},
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr


def test_real_registry_negotiates_and_builds_engine():
    mf = PluginManifest.from_toml_path(MANIFEST)
    assert mf.id == "raven-skill-kernel" and mf.skill_engine_api_version == 1
    reg = PluginRegistry()
    reg.activate([DiscoveredPlugin(mf, ManifestOrigin.USER, None)], skill_engine="shadow")
    assert reg.skill_engine_names() == ["v2"]
    eng = reg.build_skill_engine("shadow", config={}, services=ServiceLocator(workspace=None, user_id="u", agent_id="a", provider=None))
    assert isinstance(eng, SkillActivation)
    with pytest.raises(PluginNegotiationError):
        PluginRegistry().negotiate_skill_engine("shadow")


def test_entry_point_discovery_via_meta_path_finder(tmp_path, monkeypatch):
    """Editable installs that expose packages through a meta-path finder (no sys.path entry)."""
    import importlib.machinery
    import importlib.util
    from importlib import metadata

    from raven.plugins.discover import PluginDiscovery

    pkg = tmp_path / "editable_only_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise AssertionError('imported during discovery')\n", encoding="utf-8")
    (pkg / "raven-plugin.toml").write_text(MANIFEST.read_text(encoding="utf-8").replace("raven-skill-kernel", "editable-sk"), encoding="utf-8")

    class Finder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "editable_only_pkg":
                return importlib.util.spec_from_file_location(
                    fullname, pkg / "__init__.py", submodule_search_locations=[str(pkg)],
                )
            return None

    ep = SimpleNamespace(name="editable-sk", value="editable_only_pkg")
    monkeypatch.setattr(metadata, "entry_points", lambda group=None: [ep])
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    found = PluginDiscovery()._scan_entry_points("raven.plugins")
    assert [d.manifest.id for d in found] == ["editable-sk"]
    assert "editable_only_pkg" not in sys.modules


# --- SG-P13: turn tail byte-identical between legacy and shadow ------------------------------------


async def _turn(tmp_path, *, mode: str, router_on: bool, log: Path):
    from raven.agent.loop import AgentLoop
    from raven.agent.loop.bundles import EngineWiring, TurnPolicy
    from raven.config.raven import ContextConfig, HubSourceConfig, SkillForgeConfig, SkillForgeRouterConfig
    from raven.providers.base import LLMProvider, LLMResponse
    from raven.session.manager import Session

    class _P(LLMProvider):
        async def chat(self, *a, **k):
            return LLMResponse(content="ok", finish_reason="stop")

        def get_default_model(self) -> str:
            return "stub"

    ws = tmp_path / f"ws-{mode}-{router_on}"
    d = ws / "skills" / "postgres-migrate"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "\n".join(["---", "name: postgres-migrate", "description: Run PostgreSQL Alembic migrations",
                   "triggers:", "  - run postgres migration", "---", "", "# PM", "", "## Steps", "", "alembic", ""]),
        encoding="utf-8",
    )
    registry = None
    if mode == "shadow":
        registry = PluginRegistry()
        registry.activate(
            [DiscoveredPlugin(PluginManifest.from_toml_path(MANIFEST), ManifestOrigin.USER, None)], skill_engine="shadow",
        )
    loop = AgentLoop(
        provider=_P(), workspace=ws, model="stub", policy=TurnPolicy(max_iterations=2),
        engine=EngineWiring(
            skill_forge_config=SkillForgeConfig(
                skill_router_enabled=router_on, engine=mode, shadow_log_path=str(log), shadow_timeout_ms=500,
            ),
            skill_forge_router_config=SkillForgeRouterConfig(enabled=True, hub=HubSourceConfig(enabled=False)),
            context_config=ContextConfig(),
            plugin_registry=registry,
        ),
    )
    return await loop._assemble_context_messages(
        session=Session(key="k"), session_key="k", current_message="please run postgres migration on staging",
        channel="tui", chat_id="c",
    )


def _tail(msgs) -> str:
    last = [m for m in msgs if m.get("role") == "user"][-1]["content"]
    # The scent fence nonce is random per call in legacy itself; mask it, compare the rest byte-for-byte.
    return re.sub(r"#[0-9a-f]{8}", "#NONCE", json.dumps(last, sort_keys=True))


@pytest.mark.asyncio
@pytest.mark.parametrize("router_on", [True, False])
async def test_shadow_turn_tail_byte_identical_to_legacy(tmp_path, router_on):
    log = tmp_path / f"shadow-{router_on}.jsonl"
    legacy = await _turn(tmp_path, mode="legacy", router_on=router_on, log=log)
    shadow = await _turn(tmp_path, mode="shadow", router_on=router_on, log=log)
    assert _tail(legacy) == _tail(shadow)
    rec = _records(log)
    assert len(rec) == 1 and rec[0]["legacy_source"] == ("router" if router_on else "scent")
    assert rec[0]["unclassified_diffs"] == []


# --- review v2 findings ----------------------------------------------------------------------------


def test_order_only_difference_is_not_a_diff():
    from raven_skill_kernel.shadow import compare_plans

    assert compare_plans(_np(semantic=("a/x", "b/y")), _np(semantic=("b/y", "a/x")), legacy_source="router") == ((), ())


def test_stacked_slash_and_one_word_need_prompt_syntax():
    from raven_skill_kernel.shadow import compare_plans

    legacy, v2 = _np(), _np(explicit=("w/a", "w/b"))
    assert compare_plans(legacy, v2, legacy_source="router", ref_syntax=0)[1] == ("UNCLASSIFIED:explicit",)
    assert compare_plans(legacy, v2, legacy_source="router", ref_syntax=1)[1] == ("UNCLASSIFIED:explicit",)


def test_duplicate_disambiguation_direction_is_checked():
    from raven_skill_kernel.shadow import compare_plans

    # owners silently dropped (in neither v2.explicit nor v2.semantic) is not disambiguation
    cats, bad = compare_plans(_np(explicit=("p/x", "q/x")), _np(), legacy_source="router", ref_syntax=1)
    assert "INTENDED_P1_DUPLICATE_DISAMBIGUATION" not in cats and bad


def test_scent_drift_is_still_detected():
    from raven_skill_kernel.shadow import compare_plans

    assert compare_plans(_np(semantic=("w/a",)), _np(), legacy_source="scent")[1] == ("UNCLASSIFIED:semantic",)
    assert "UNCLASSIFIED:auto" in compare_plans(_np(), _np(auto=("w/zz",)), legacy_source="scent")[1]
    assert "UNCLASSIFIED:explicit" in compare_plans(_np(), _np(explicit=("w/zz",)), legacy_source="scent", ref_syntax=0)[1]
    cats, bad = compare_plans(_np(semantic=("w/a",)), _np(semantic=("w/b",)), legacy_source="scent")
    assert bad == () and cats == ("INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW",)


def test_shadow_threads_stay_bounded_and_saturation_recorded(tmp_path, monkeypatch):
    import threading

    from raven.skills import shadow_hook as sh

    monkeypatch.setattr(sh, "_inflight", threading.Semaphore(sh.MAX_INFLIGHT))
    gate = threading.Event()
    eng = _engine()
    eng.plan_turn_fast = lambda *a, **k: gate.wait(5)  # type: ignore[method-assign]
    ctx = _ctx("/postgres-migrate")
    log = tmp_path / "s.jsonl"
    t0 = time.perf_counter()
    for _ in range(12):
        sh._observe_sync(eng, ctx, _legacy(ctx), "router", 1.0, 20, str(log))
    elapsed = time.perf_counter() - t0
    live = [t for t in threading.enumerate() if t.name == "skill-shadow"]
    try:
        assert len(live) <= sh.MAX_INFLIGHT
        recs = _records(log)
        assert len(recs) == 12 and all(r["v2_timed_out"] for r in recs)
        assert sum(r["v2_error_class"] == "ShadowSaturated" for r in recs) >= 10
        assert elapsed < 12 * 0.02 + 0.5
    finally:
        gate.set()


def test_shadow_disk_stall_does_not_block_turn(tmp_path, monkeypatch):
    from raven_skill_kernel import shadow

    real = shadow.write_shadow_diff_record

    def slow(rec, path):
        time.sleep(0.3)
        return real(rec, path)

    monkeypatch.setattr(shadow, "write_shadow_diff_record", slow)
    from raven.skills.shadow_hook import _observe_sync

    eng, ctx, log = _engine(), _ctx("/postgres-migrate"), tmp_path / "s.jsonl"
    t0 = time.perf_counter()
    _observe_sync(eng, ctx, _legacy(ctx), "router", 1.0, 500, str(log))
    assert time.perf_counter() - t0 < 0.15
    assert len(_records(log)) == 1  # flush waits for the slow write


def test_cache_is_threadsafe_under_contention():
    import threading

    from raven_skill_kernel import bm25

    sets = [[_meta(f"s{k}-{i}") for i in range(6)] for k in range(12)]
    errors: list[BaseException] = []

    def work(n: int) -> None:
        try:
            for r in range(200):
                k = (n + r) % 12
                idx = bm25.get_index(f"fp-{k}", sets[k])
                assert idx.docs[0].name == f"s{k}-0"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    ts = [threading.Thread(target=work, args=(n,)) for n in range(10)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == [] and len(bm25._CACHE) <= bm25._CACHE_MAX


def _parity(message, tmp_path, *, touched=(), workspace=None):
    from raven.skills.shadow_hook import ShadowTurnCtx, _observe_sync

    base = _ctx(message, touched=touched)
    ctx = ShadowTurnCtx(**{**base.__dict__, "workspace": workspace})
    legacy = ctx.router.route(
        message, workspace=workspace, resident_keys=ctx.resident_keys, resident_names=ctx.resident_names,
        session_touched_paths=ctx.touched_paths,
    )
    log = tmp_path / "p.jsonl"
    _observe_sync(_engine(), ctx, legacy, "router", 1.0, 500, str(log))
    rec = _records(log)[0]
    return rec, legacy


@pytest.mark.parametrize("style", ["posix", "native"])
def test_absolute_workspace_paths_match_core(tmp_path, style):
    ws = tmp_path / "repo"
    (ws / "src").mkdir(parents=True)
    f = ws / "src" / "a.py"
    raw = f.as_posix() if style == "posix" else str(f)
    rec, legacy = _parity(f"please edit {raw} now", tmp_path, touched=(raw,), workspace=ws)
    assert rec["unclassified_diffs"] == []
    assert any(h.matched_paths == ("src/a.py",) for h in legacy.auto_loaded), "core relativizes"
    assert "workspace/py-rules" in rec["v2_ids"]


def test_drive_relative_and_outside_paths_rejected(tmp_path, monkeypatch):
    from raven_skill_kernel import bm25

    ws = tmp_path / "repo"
    ws.mkdir()
    assert bm25.norm_path("C:foo/a.py", ws) is None
    assert bm25.norm_path("../outside/a.py", ws) is None
    assert bm25.norm_path(str(tmp_path / "other" / "a.py"), ws) is None
    assert bm25.norm_path("/abs/a.py", None) is None

    def fail_resolve(self, *args, **kwargs):
        raise AssertionError(f"Path.resolve should not run for UNC/network path {self!r}")

    monkeypatch.setattr(Path, "resolve", fail_resolve)
    for unc in ("//github.com/org/repo", "\\\\server\\share\\a.py", "/\\server/share", "\\/server/share"):
        assert bm25.norm_path(unc, ws) is None


@pytest.mark.asyncio
async def test_plan_turn_semantic_offloads_path_resolve_and_skips_urls(tmp_path, monkeypatch):
    import asyncio
    from threading import Event
    from raven_skill_kernel import bm25

    ws = tmp_path / "repo"
    ws.mkdir()
    eng = _engine()
    msg = (
        "Please investigate https://github.com/org/repo and http://localhost:20128/api/health "
        "while refactoring /src/heartbeat.py across multiple modules in detail"
    )
    ctx = _ctx(msg)
    ctx = SimpleNamespace(
        **{
            **ctx.__dict__,
            "workspace": ws,
            "use_for_skills": True,
            "decision_binding": None,
            "conversation_window": "long enough conversation context " * 8,
            "active_toolsets": (),
            "system_full_ids": (),
        }
    )
    res = eng.resolve_input(msg, ctx)
    base = eng.plan_turn_fast(res, ctx)

    resolving = Event()
    heartbeat = Event()
    seen_heartbeat: list[bool] = []
    seen_raw: list[str] = []
    orig_norm_path = bm25.norm_path

    def slow_norm_path(raw: str, workspace=None):
        seen_raw.append(raw)
        if "heartbeat.py" in raw:
            resolving.set()
            seen_heartbeat.append(heartbeat.wait(timeout=2))
        return orig_norm_path(raw, workspace)

    async def tick():
        while not resolving.is_set():
            await asyncio.sleep(0.001)
        for _ in range(3):
            await asyncio.sleep(0)
        heartbeat.set()

    monkeypatch.setattr(bm25, "norm_path", slow_norm_path)
    ticker = asyncio.create_task(tick())
    try:
        await eng.plan_turn_semantic(base, res, ctx)
    finally:
        ticker.cancel()
        await asyncio.gather(ticker, return_exceptions=True)

    assert seen_heartbeat == [True]
    assert not any(r.startswith("//") or "github.com" in r or "20128/api/health" in r for r in seen_raw)


@pytest.mark.parametrize(
    "msg",
    [
        "```\n/postgres-migrate\n```\nhello",
        "use `/postgres-migrate` carefully",
        'he said "/postgres-migrate" once',
        "he said '/postgres-migrate' once",
        "Python 3.12 and 1.2.3 release",
        "/postgres-migrate now with Python 3.12",
    ],
)
def test_quoted_refs_and_versions_match_core(tmp_path, msg):
    rec, legacy = _parity(msg, tmp_path)
    assert rec["unclassified_diffs"] == []
    assert rec["legacy_ids"] == rec["v2_ids"]
    eng = _engine()
    ctx = _ctx(msg)
    plan = eng.plan_turn_fast(eng.resolve_input(msg, "tui", ctx), ctx, read_only=True)
    explicit = not msg.startswith(("```", "use `", "he said", "Python"))
    assert plan.explicit_ids == (("workspace/postgres-migrate",) if explicit else ())


def test_real_tool_advisory_ids_flow_and_helper_failure_still_records(tmp_path, monkeypatch):
    from raven.skills.shadow_hook import ShadowTurnCtx, _observe_sync

    base = _ctx("hello")
    ctx = ShadowTurnCtx(**{**base.__dict__, "tool_advisory_ids": ("workspace/py-rules",)})
    legacy = _legacy(ctx)
    log = tmp_path / "a.jsonl"
    _observe_sync(_engine(), ctx, legacy, "router", 1.0, 500, str(log))
    rec = _records(log)[0]
    assert "workspace/py-rules" in rec["legacy_ids"]

    def boom(*a, **k):
        raise RuntimeError("advisory helper down")

    monkeypatch.setattr(SkillRouter, "match_advisory_paths", boom)
    log2 = tmp_path / "b.jsonl"
    _observe_sync(_engine(), base, legacy, "router", 1.0, 500, str(log2))
    assert len(_records(log2)) == 1


def test_partial_sections_preserved_exactly():
    base = dict(skill_name="x", content_digest="d", delivered_in_session=True, last_used_seq=1, resident_in_context=True)
    part = SimpleNamespace(canonical_id="workspace/py-rules", loaded_sections=("Steps",), **base)
    full = SimpleNamespace(canonical_id="workspace/f", loaded_sections="FULL", **base)
    ctx = SimpleNamespace(records=(part, full), turn_index=0)
    out = {e.skill_id: e.loaded_sections for e in _engine().ledger_entries(ctx)}
    assert out == {"workspace/py-rules": ("Steps",), "workspace/f": "FULL"}


def test_always_apply_honoured_in_catalog():
    cat = _engine().build_startup_catalog(SimpleNamespace(metas=[_meta("aa", always_apply=True), _meta("bb")]))
    assert {e.slug: e.always_enabled for e in cat.entries} == {"aa": True, "bb": False}


def test_sanitize_keeps_less_than_and_strips_bidi_ansi():
    from raven_skill_kernel.engine import _sanitize

    assert _sanitize("x < 5 and y > 0 tail") == "x < 5 and y > 0 tail"
    assert _sanitize("a<b>c</b>d") == "acd"
    assert _sanitize("hi‮txt⁦!\x1b[31mred\x1b[0m") == "hitxt!red"
