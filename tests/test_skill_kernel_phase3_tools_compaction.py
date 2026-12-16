"""Phase 3 Track A tests: Tier-2 read_skill contract, telemetry, FindSkillTool cleanup, and compaction survival."""

from __future__ import annotations

import inspect
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from raven.agent.tools.skill_gates import SkillEnforcementGate, SkillGateRule, SkillReadTracker
from raven.agent.tools.skill_hub import FindSkillTool, ReadSkillTool
from raven.config.raven import ContextCompactionConfig, ContextConfig, SkillForgeBudgetsConfig, SkillForgeConfig
from raven.context_engine.history.compacting.retention import RetentionPlanner, merge_compaction_restored_skill_names
from raven.context_engine.history.compacting.runtime import CompactingHistoryBuilder
from raven.contracts.tool import ToolResult
from raven.memory_engine import SkillRegistry
from raven.tracing.trace import _SPAN
from raven.trajectory.conversation import _SpanInfo, _emit_skill_read


def _write_skill(root: Path, name: str, body: str) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: test skill {name}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return skill_md


def _make_registry(root: Path) -> SkillRegistry:
    return SkillRegistry(root.parent)


@pytest.mark.asyncio
async def test_read_skill_deduplicates_canonical_sections_and_allows_evicted_reread(tmp_path: Path, monkeypatch) -> None:
    import raven.agent.tools.skill_hub as skill_hub

    skills_root = tmp_path / "skills"
    _write_skill(skills_root, "alpha", "# Alpha\n\n## Setup\nDo setup.\n\n## Run\nDo run.")
    trace = SimpleNamespace(trace_id="turn-1")
    monkeypatch.setattr(skill_hub, "current", lambda: trace)
    tracker = SkillReadTracker()
    tool = ReadSkillTool(
        registry=_make_registry(skills_root), skill_forge_cfg=SkillForgeConfig(engine="v2"),
        skill_read_tracker=tracker,
    )
    first = await tool.execute(skill_id="local/alpha", section="## Setup")
    canonical_id = tracker.records()[0].canonical_id
    repeat = await tool.execute(skill_id=canonical_id, section="setup")
    assert isinstance(first, ToolResult)
    assert isinstance(repeat, str) and repeat.startswith("[read_skill already loaded]")
    assert isinstance(await tool.execute(skill_id=canonical_id, section="Run"), ToolResult)
    tracker.revoke({canonical_id})
    assert isinstance(await tool.execute(skill_id=canonical_id, section="Setup"), ToolResult)
    trace.trace_id = "turn-2"
    assert isinstance(await tool.execute(skill_id=canonical_id, section="Setup"), ToolResult)
    assert isinstance(await tool.execute(skill_id=canonical_id), ToolResult)
    assert str(await tool.execute(skill_id="local/alpha")).startswith("[read_skill already loaded]")
    tracker.revoke({canonical_id})
    assert isinstance(await tool.execute(skill_id=canonical_id), ToolResult)


@pytest.mark.asyncio
async def test_read_skill_budget_is_session_scoped_and_reminders_do_not_consume_it(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, "alpha", "# Alpha")
    _write_skill(skills_root, "beta", "# Beta")
    session = ["s1"]
    tracker = SkillReadTracker(session_key_provider=lambda: session[0])
    tool = ReadSkillTool(
        registry=_make_registry(skills_root), skill_read_tracker=tracker,
        skill_forge_cfg=SkillForgeConfig(engine="v2", budgets=SkillForgeBudgetsConfig(read_skill_max_per_session=1)),
    )
    assert isinstance(await tool.execute(skill_id="local/alpha"), ToolResult)
    assert str(await tool.execute(skill_id="local/alpha")).startswith("[read_skill already loaded]")
    assert "budget exhausted" in await tool.execute(skill_id="local/beta")
    tracker.revoke({tracker.records()[0].canonical_id})
    assert "budget exhausted" in await tool.execute(skill_id="local/alpha")
    session[0] = "s2"
    assert isinstance(await tool.execute(skill_id="local/beta"), ToolResult)


@pytest.mark.asyncio
async def test_read_skill_delivery_metadata_tracks_canonical_section_only_on_success(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    skill_dir = skills_root / "dirkey"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: Pretty Name\ndescription: test\n---\n\n# Pretty\n\n## Setup\nDo setup.\n\n## Run\nDo run.\n",
        encoding="utf-8",
    )
    tracker = SkillReadTracker(session_key_provider=lambda: "s1")
    v2_tool = ReadSkillTool(
        registry=_make_registry(skills_root),
        skill_read_tracker=tracker,
        skill_forge_cfg=SkillForgeConfig(engine="v2", budgets=SkillForgeBudgetsConfig(read_skill_max_per_session=1)),
    )
    delivered = await v2_tool.execute(skill_id="dirkey", section="## Setup")
    assert isinstance(delivered, ToolResult)
    expected = {"skill_id": tracker.records(session_key="s1")[0].canonical_id, "section": "setup"}
    assert delivered.metadata["skill_delivery"] == expected
    assert v2_tool.take_metadata() == {"skill_delivery": expected}
    assert v2_tool.take_metadata() is None

    reminder = await v2_tool.execute(skill_id="dirkey", section="setup")
    assert isinstance(reminder, str) and reminder.startswith("[read_skill already loaded]")
    assert v2_tool.take_metadata() is None

    exhausted = await v2_tool.execute(skill_id="dirkey", section="Run")
    assert isinstance(exhausted, str) and "budget exhausted" in exhausted
    assert v2_tool.take_metadata() is None

    legacy_tool = ReadSkillTool(registry=_make_registry(skills_root), skill_read_tracker=tracker)
    legacy_out = await legacy_tool.execute(skill_id="dirkey")
    assert isinstance(legacy_out, str)
    assert legacy_tool.take_metadata() == {"skill_delivery": {"skill_id": expected["skill_id"], "section": ""}}
    assert "Error:" in await legacy_tool.execute(skill_id="dirkey", section="Missing")
    assert legacy_tool.take_metadata() is None


@pytest.mark.asyncio
async def test_read_skill_v2_markdown_footer_cap_and_metadata(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    skill_md = _write_skill(
        skills_root,
        "alpha",
        "# Alpha\n\n## Setup\nDo setup.\n\n## Run\nDo run.",
    )
    skill_dir = skill_md.parent
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "a.py").write_text("print(1)\n", encoding="utf-8")
    (skill_dir / "scripts" / "b.py").write_text("print(2)\n", encoding="utf-8")
    (skill_dir / "notes.md").write_text("hi\n", encoding="utf-8")
    (skill_dir / ".hidden").write_text("skip\n", encoding="utf-8")
    (skill_dir / "__pycache__").mkdir()
    (skill_dir / "__pycache__" / "x.pyc").write_bytes(b"\x00")

    cfg = SkillForgeConfig(engine="v2", budgets=SkillForgeBudgetsConfig(supporting_files_sample_limit=2))
    tracker = SkillReadTracker()
    tool = ReadSkillTool(
        registry=_make_registry(skills_root),
        skill_forge_cfg=cfg,
        skill_read_tracker=tracker,
    )

    result = await tool.execute(skill_id="local/alpha")
    assert isinstance(result, ToolResult)
    assert "**Skill base directory:**" in result.model_text
    assert "**Supporting files (2/3):**" in result.model_text
    assert ".hidden" not in result.model_text
    assert "__pycache__" not in result.model_text
    assert "SKILL.md" not in result.model_text
    assert result.metadata is not None
    assert Path(result.metadata["base_dir"]).resolve() == skill_dir.resolve()
    assert len(result.metadata["supporting_files"]) == 2
    assert result.metadata["supporting_files_total"] == 3
    assert result.metadata["loaded_sections"] == "FULL"
    assert result.metadata["injection_source"] == "read_skill_tool"
    assert tracker.is_resident("alpha")


@pytest.mark.asyncio
async def test_read_skill_section_does_not_satisfy_full_residency_or_gate(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    _write_skill(
        skills_root,
        "gated-skill",
        "# Gated\n\n## Overview\nSummary.\n\n## Steps\nExact steps.",
    )
    tracker = SkillReadTracker()
    gate = SkillEnforcementGate(
        tracker,
        rules=(SkillGateRule(skill_name="gated-skill", tool_name="exec"),),
        include_builtins=False,
    )
    tool = ReadSkillTool(
        registry=_make_registry(skills_root),
        skill_forge_cfg=SkillForgeConfig(engine="v2"),
        skill_read_tracker=tracker,
    )

    partial = await tool.execute(skill_id="local/gated-skill", section="Overview")
    assert isinstance(partial, ToolResult)
    assert "Summary." in partial.model_text
    assert "Exact steps." not in partial.model_text
    assert partial.metadata is not None
    assert partial.metadata["loaded_sections"] == ("Overview",)
    assert not tracker.is_resident("gated-skill")
    assert not tracker.has_read("gated-skill")
    blocked = await gate.adjudicate("exec", {}, session_workdir=tmp_path)
    assert blocked is not None

    full = await tool.execute(skill_id="local/gated-skill")
    assert isinstance(full, ToolResult)
    assert full.metadata is not None
    assert full.metadata["loaded_sections"] == "FULL"
    assert tracker.is_resident("gated-skill")
    assert tracker.has_read("gated-skill")
    assert await gate.adjudicate("exec", {}, session_workdir=tmp_path) is None


@pytest.mark.asyncio
async def test_read_skill_rejects_reparse_point_symlink_and_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skills_root = tmp_path / "skills"
    skill_md = _write_skill(skills_root, "sec-skill", "# Security")
    skill_dir = skill_md.parent
    (skill_dir / "good.txt").write_text("ok\n", encoding="utf-8")
    (skill_dir / "reparse_target.txt").write_text("trap\n", encoding="utf-8")

    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    symlink_path = skill_dir / "escape_link.txt"
    try:
        os.symlink(outside, symlink_path)
    except (OSError, NotImplementedError):
        pass

    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    monkeypatch.setattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, raising=False)
    real_lstat = os.lstat

    def fake_lstat(path: os.PathLike[str] | str) -> os.stat_result:
        st = real_lstat(path)
        if Path(path).name == "reparse_target.txt":
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_file_attributes=getattr(st, "st_file_attributes", 0) | reparse_flag,
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)

    tool = ReadSkillTool(
        registry=_make_registry(skills_root),
        skill_forge_cfg=SkillForgeConfig(engine="v2"),
    )
    result = await tool.execute(skill_id="local/sec-skill")
    assert isinstance(result, ToolResult)
    assert result.metadata is not None
    assert result.metadata["supporting_files"] == ["good.txt"]
    assert result.metadata["supporting_files_total"] == 1
    assert "reparse_target.txt" not in result.model_text
    assert "escape_link.txt" not in result.model_text

    from raven.agent.tools.skill_hub import _supporting_files

    traversal = skill_dir / ".." / "skills" / "sec-skill" / "SKILL.md"
    assert _supporting_files(traversal, 10) == (None, [], 0)


@pytest.mark.asyncio
async def test_read_skill_emits_otel_and_trajectory_injection_source(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    skill_md = _write_skill(skills_root, "obs-skill", "# Observe")
    tool = ReadSkillTool(
        registry=_make_registry(skills_root),
        skill_forge_cfg=SkillForgeConfig(engine="v2"),
    )

    class _DummySpan:
        name = "tool.call"

        def __init__(self) -> None:
            self.attrs: dict[str, object] = {}

        def set(self, attrs: dict[str, object]) -> None:
            self.attrs.update(attrs)

    span = _DummySpan()
    token = _SPAN.set(span)
    try:
        result = await tool.execute(skill_id="local/obs-skill")
    finally:
        _SPAN.reset(token)

    assert isinstance(result, ToolResult)
    assert span.attrs["skill.path"] == str(skill_md)
    assert span.attrs["skill.name"] == "obs-skill"
    assert span.attrs["skill.injection_source"] == "read_skill_tool"

    records: list[dict] = []
    info = _SpanInfo(
        trace_id="t1",
        span_id="s1",
        parent_id=None,
        name="skill.read",
        start="2026-12-05T00:00:00Z",
        end="2026-12-05T00:00:01Z",
        turn_span_id="turn1",
        depth=1,
        attrs={
            "skill.name": "obs-skill",
            "skill.path": str(skill_md),
            "skill.injection_source": "read_skill_tool",
            "skill.result_preview": "# Observe",
        },
        error=None,
        malformed=False,
    )
    _emit_skill_read(info, records, tmp_path, read=False)
    assert len(records) == 1
    assert "obs-skill" in (records[0]["meta"] or "")
    assert "read_skill_tool" in (records[0]["meta"] or "")


def test_find_skill_tool_has_no_decision_binding() -> None:
    sig = inspect.signature(FindSkillTool.__init__)
    assert "decision_binding" not in sig.parameters
    tool = FindSkillTool(lambda: None)
    assert not hasattr(tool, "_decision_binding")


@pytest.mark.asyncio
async def test_compaction_survival_merges_session_start_and_pinned_skills_and_folds_catalog(tmp_path: Path) -> None:
    tracker = SkillReadTracker(session_key_provider=lambda: "s1")
    tracker.register_session_start_skills(["class1-alpha"], session_key="s1")
    tracker.mark_read("class1-alpha", session_key="s1", canonical_id="local/class1-alpha")
    tracker.mark_read("pinned-beta", session_key="s1", canonical_id="local/pinned-beta")
    tracker.mark_read("ephemeral-gamma", session_key="s1", canonical_id="local/ephemeral-gamma")

    gate = SkillEnforcementGate(
        tracker,
        rules=(
            SkillGateRule(skill_name="class1-alpha", tool_name="tool_a"),
            SkillGateRule(skill_name="pinned-beta", tool_name="tool_b"),
            SkillGateRule(skill_name="ephemeral-gamma", tool_name="tool_c"),
        ),
        include_builtins=False,
    )

    cfg = ContextConfig(
        pinned_skill_ids=["local/pinned-beta"],
    )
    builder = CompactingHistoryBuilder(
        workspace=tmp_path,
        config=cfg,
        provider=MagicMock(),
        model="test-model",
        context_window_tokens=100_000,
        get_tool_definitions=list,
    )
    refreshed: list[str] = []
    builder.bind_skill_compaction(
        tracker=tracker,
        on_compaction_boundary=lambda key: refreshed.append(key),
    )
    builder.mark_catalog_dirty()

    evicted = builder.apply_skill_compaction("s1", restored_names=())
    assert "ephemeral-gamma" in evicted
    assert "class1-alpha" not in evicted
    assert "pinned-beta" not in evicted
    assert tracker.is_resident("class1-alpha", session_key="s1")
    assert tracker.is_resident("pinned-beta", session_key="s1")
    assert not tracker.is_resident("ephemeral-gamma", session_key="s1")
    assert await gate.adjudicate("tool_a", {}, session_workdir=tmp_path) is None
    assert await gate.adjudicate("tool_b", {}, session_workdir=tmp_path) is None
    assert await gate.adjudicate("tool_c", {}, session_workdir=tmp_path) is not None
    assert refreshed == ["s1"]
    assert not builder.consume_pending_catalog_refresh()

    merged = merge_compaction_restored_skill_names(
        ["local/one"],
        pinned_skill_ids=["hub/two"],
        session_start_skills=["three"],
        always_enabled_skills=["one", "four"],
    )
    assert merged == ("one", "two", "three", "four")

    planner = RetentionPlanner(ContextCompactionConfig(), pinned_skill_ids=["local/pinned-beta"])
    assert planner.surviving_skill_names(["restored-x"], session_start_skills=["class1-alpha"]) == (
        "restored-x",
        "pinned-beta",
        "class1-alpha",
    )


def test_legacy_zero_import_invariant() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from raven.config.raven import SkillForgeConfig; "
                "from raven.agent.tools.skill_hub import ReadSkillTool; "
                "assert SkillForgeConfig().engine == 'legacy'; "
                "assert not any(k.startswith('raven_skill_kernel') for k in sys.modules)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.asyncio
async def test_read_skill_same_tool_batch_still_blocked_until_batch_ends(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, "gated-skill", "# Gated\n\nBody.")
    registry = _make_registry(skills_root)
    tracker = SkillReadTracker(session_key_provider=lambda: "batch-s1")
    gate = SkillEnforcementGate(
        tracker,
        rules=(SkillGateRule(skill_name="gated-skill", tool_name="guarded_tool"),),
        include_builtins=False,
    )
    tool = ReadSkillTool(registry=registry, skill_forge_cfg=SkillForgeConfig(engine="v2"), skill_read_tracker=tracker)

    tracker.begin_tool_batch(session_key="batch-s1")
    try:
        res = await tool.execute(skill_id="local/gated-skill")
        assert isinstance(res, ToolResult)
        assert not res.model_text.startswith("Error:")
        tracker.observe_tool_call("read_skill", {"skill_id": "local/gated-skill"}, session_key="batch-s1")
        assert not tracker.has_read("gated-skill", session_key="batch-s1")
        assert not tracker.is_resident("gated-skill", session_key="batch-s1")
        blocked = await gate.adjudicate("guarded_tool", {}, session_workdir=tmp_path)
        assert blocked is not None
    finally:
        tracker.commit_tool_batch(session_key="batch-s1")

    assert tracker.has_read("gated-skill", session_key="batch-s1")
    assert tracker.is_resident("gated-skill", session_key="batch-s1")
    assert await gate.adjudicate("guarded_tool", {}, session_workdir=tmp_path) is None


@pytest.mark.asyncio
async def test_context_assembler_compaction_survival_and_dirty_catalog_refresh(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from raven.config.raven import ContextConfig
    from raven.context_engine.assembler import ContextAssembler
    from raven.context_engine.history.compacting.runtime import CompactingHistoryBuilder
    from raven.context_engine.segments.render import FrozenSkillCatalogBuilder
    from raven_skill_kernel.engine import V2SkillEngine

    skill_body = "Initial body."
    skills = [
        SimpleNamespace(
            canonical_id="local/class1-alpha", id="local/class1-alpha", name="class1-alpha",
            description="Class 1", content=skill_body, source="local", always=True,
            inject="full", content_digest="d1",
        ),
    ]
    catalog = SimpleNamespace(registry=SimpleNamespace(list_all=lambda: skills))
    startup_builder = FrozenSkillCatalogBuilder(V2SkillEngine(), catalog, context_window_tokens=200_000)
    compacting_builder = CompactingHistoryBuilder(
        workspace=tmp_path,
        config=ContextConfig(pinned_skill_ids=["local/pinned-beta"]),
        provider=MagicMock(),
        model="test-model",
        context_window_tokens=100_000,
        get_tool_definitions=list,
    )
    assembler = ContextAssembler([startup_builder, compacting_builder], get_tool_definitions=list)
    tracker = SkillReadTracker()
    assembler.bind_skill_compaction(tracker=tracker)

    assert assembler.pinned_skill_ids() == ("local/pinned-beta",)
    ctx = SimpleNamespace(session_key="s-asm", session_revision=None, read_only=False)
    first = await startup_builder.build(ctx)
    assert "Initial body." in first.text
    assert tracker.is_resident("class1-alpha", session_key="s-asm")

    tracker.mark_read("pinned-beta", session_key="s-asm", canonical_id="local/pinned-beta")
    tracker.mark_read("ephemeral-gamma", session_key="s-asm", canonical_id="local/ephemeral-gamma")

    skills[0].content = "Updated body after catalog change."
    assert (await startup_builder.build(ctx)).text == first.text

    assembler.mark_skill_catalog_dirty()
    evicted = compacting_builder.apply_skill_compaction("s-asm")
    assert "ephemeral-gamma" in evicted
    assert tracker.is_resident("class1-alpha", session_key="s-asm")
    assert tracker.is_resident("pinned-beta", session_key="s-asm")
    assert not tracker.is_resident("ephemeral-gamma", session_key="s-asm")

    refreshed = await startup_builder.build(ctx)
    assert "Updated body after catalog change." in refreshed.text


def test_cross_canonical_id_partial_read_never_downgrades_full_residency() -> None:
    tracker = SkillReadTracker()
    tracker.mark_read("alpha", session_key="s1", canonical_id="local/alpha", content_digest="d1", loaded_sections="FULL")
    assert tracker.is_resident("alpha", session_key="s1")
    tracker.mark_read("alpha", session_key="s1", canonical_id="workspace/alpha", content_digest="d1", section="Details")
    assert tracker.is_resident("alpha", session_key="s1")
    assert tracker.has_read("alpha", session_key="s1")
    recs = tracker.records(session_key="s1")
    assert len(recs) == 1
    assert recs[0].loaded_sections == "FULL"


def test_supporting_files_allows_reparse_ancestor_and_rejects_child_reparse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import stat
    from raven.agent.tools.skill_hub import _supporting_files

    skill_dir = tmp_path / "parent" / "my-skill"
    skill_dir.mkdir(parents=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("# My Skill\n", encoding="utf-8")
    good_ref = skill_dir / "good.txt"
    good_ref.write_text("ok", encoding="utf-8")
    bad_ref = skill_dir / "bad.txt"
    bad_ref.write_text("bad", encoding="utf-8")

    real_lstat = os.lstat
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    monkeypatch.setattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, raising=False)

    class _FakeStat:
        def __init__(self, inner: os.stat_result, attrs: int) -> None:
            self._inner = inner
            self.st_mode = inner.st_mode
            self.st_file_attributes = attrs

    def fake_lstat(p, *args, **kwargs):
        st = real_lstat(p, *args, **kwargs)
        pp = Path(p)
        if pp == tmp_path / "parent":
            return _FakeStat(st, reparse_flag)
        if pp == bad_ref:
            return _FakeStat(st, reparse_flag)
        return _FakeStat(st, 0)

    monkeypatch.setattr(os, "lstat", fake_lstat)
    base, files, total = _supporting_files(skill_md, 10)
    assert base is not None
    assert files == ["good.txt"]
    assert total == 1


@pytest.mark.asyncio
async def test_read_project_handles_missing_meta_path(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, "dummy", "# Dummy")
    registry = _make_registry(skills_root)
    meta = SimpleNamespace(
        id="project/proj-skill",
        name="proj-skill",
        source="project",
        content="---\nname: proj-skill\n---\n# Project Skill\nBody.",
        path=None,
    )

    class _FakeProject:
        def enabled(self) -> bool:
            return True

        async def lookup(self, native: str):
            return SimpleNamespace(dirs=[tmp_path]), meta if native == "proj-skill" else None

    tool = ReadSkillTool(registry=registry, skill_forge_cfg=SkillForgeConfig(engine="v2"), project=_FakeProject())
    result = await tool.execute(skill_id="project/proj-skill")
    assert isinstance(result, ToolResult)
    assert "# Project Skill" in result.model_text
    assert result.metadata["base_dir"] is None


@pytest.mark.asyncio
async def test_agent_loop_build_messages_compaction_survival_and_single_boundary(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from raven.agent.loop.organ_glue import OrganGlueMixin
    from raven.config.raven import ContextConfig, ContextCompactionConfig, ContextHistoryConfig
    from raven.context_engine.assembler import ContextAssembler
    from raven.context_engine.history.compacting.runtime import CompactingHistoryBuilder
    from raven.context_engine.segments.render import FrozenSkillCatalogBuilder
    from raven.contracts.context import TokenBudget
    from raven.session.manager import Session
    from raven_skill_kernel.engine import V2SkillEngine

    skills_root = tmp_path / "skills"
    for name in ("class1-alpha", "pinned-beta", "recent-1", "recent-2", "recent-3", "old-4"):
        _write_skill(skills_root, name, f"# {name}\n\nInitial body for {name}.")
    skills = [
        SimpleNamespace(
            canonical_id="local/class1-alpha", id="local/class1-alpha", name="class1-alpha",
            description="Class 1", content="Initial body for class1-alpha.", source="local",
            always=True, inject="full", content_digest="d-c1",
            path=skills_root / "class1-alpha" / "SKILL.md",
        ),
        *[
            SimpleNamespace(
                canonical_id=f"local/{n}", id=f"local/{n}", name=n,
                description=f"Desc {n}", content=f"Body for {n}.", source="local",
                always=False, inject="full", content_digest=f"d-{n}",
                path=skills_root / n / "SKILL.md",
            )
            for n in ("pinned-beta", "recent-1", "recent-2", "recent-3", "old-4")
        ],
    ]
    catalog = SimpleNamespace(registry=SimpleNamespace(list_all=lambda: skills), blocklist=())
    skill_engine = V2SkillEngine()
    startup_builder = FrozenSkillCatalogBuilder(skill_engine, catalog, context_window_tokens=200_000)
    compacting_cfg = ContextConfig(
        pinned_skill_ids=["local/pinned-beta"],
        history=ContextHistoryConfig(
            strategy="compacting",
            compacting=ContextCompactionConfig(
                trigger_ratio_max=0.30,
                trigger_ratio_min=0.20,
                retain_ratio=0.10,
            ),
        ),
    )
    provider = MagicMock()
    provider.chat = AsyncMock(return_value=SimpleNamespace(content="summary", finish_reason="stop", tool_calls=[]))
    compacting_builder = CompactingHistoryBuilder(
        workspace=tmp_path,
        config=compacting_cfg,
        provider=provider,
        model="test-model",
        context_window_tokens=800,
        get_tool_definitions=list,
    )
    assembler = ContextAssembler([startup_builder, compacting_builder], get_tool_definitions=list)
    assembler.skill_engine = skill_engine

    boundary_calls: list[str] = []
    tracker = SkillReadTracker(session_key_provider=lambda: "s-loop")
    assembler.bind_skill_compaction(
        tracker=tracker,
        on_compaction_boundary=boundary_calls.append,
        defer_tracker_eviction=True,
    )

    gate = SkillEnforcementGate(
        tracker,
        rules=(SkillGateRule(skill_name="old-4", tool_name="old4_tool"),),
        include_builtins=False,
    )

    session = Session(key="s-loop")
    for idx in range(10):
        session.add_message("user", f"Turn {idx} " + ("alpha beta gamma " * 25))
        session.add_message("assistant", f"Reply {idx} " + ("delta epsilon zeta " * 25))

    class _Host(OrganGlueMixin):
        def __init__(self) -> None:
            self.context_engine = assembler
            self._skill_engine_mode = "v2"
            self._skill_read_tracker = tracker
            self.context = SimpleNamespace(skills=catalog)
            self.tools = SimpleNamespace(tool_names=lambda: [], schedule_definitions_refresh=lambda sk: None)
            self.workspace = tmp_path
            self.context_window_tokens = 800
            self.memory_config = SimpleNamespace(agent_id=None)
            self._last_injected_skill_ids = None
            self._last_window_parts = {}
            self._last_degraded_segments = []
            self.harness = SimpleNamespace(
                memory=SimpleNamespace(
                    assemble=lambda sk, msgs, budget, turn=None: assembler.assemble(sk, msgs, budget, turn=turn)
                )
            )

        def _context_messages_for_session(self, sess):
            return list(sess.messages)

        def _bind_session_log(self, sk, log_id, msgs):
            return None

        def _make_token_budget(self, selected_skills=None):
            return TokenBudget(
                context_length=800,
                reserved_output=100,
                reserved_tools=50,
                reserved_system=50,
                available_history=600,
            )

        def _supports_vision(self, model):
            return False

        def _describe_tool_name(self):
            return None

        def _inject_runtime_context(self, msgs, **kwargs):
            return None

        def _inject_recovery_block(self, sk, msgs):
            return None

    host = _Host()
    startup_ctx = SimpleNamespace(session_key="s-loop", session_revision=session.revision, read_only=False)
    first_startup = await startup_builder.build(startup_ctx)
    assert "Initial body for class1-alpha." in first_startup.text
    assert tracker.is_resident("class1-alpha", session_key="s-loop")

    for name in ("pinned-beta", "old-4", "recent-1", "recent-2", "recent-3"):
        tracker.mark_read(name, session_key="s-loop", canonical_id=f"local/{name}", content_digest=f"d-{name}")
    assert await gate.adjudicate("old4_tool", {}, session_workdir=tmp_path) is None

    skills[0].content = "Refreshed body after catalog dirty."
    assembler.mark_skill_catalog_dirty()

    messages = await host._assemble_context_messages(
        session=session,
        session_key="s-loop",
        current_message="continue work",
        model="test-model",
    )

    assert boundary_calls == ["s-loop"]
    tail_text = messages[-1]["content"]
    assert "<raven-restored-skills" in tail_text
    assert "</raven-restored-skills>" in tail_text
    for survived in ("recent-1", "recent-2", "recent-3"):
        assert survived in tail_text
        assert tracker.is_resident(survived, session_key="s-loop")
    assert tracker.is_resident("class1-alpha", session_key="s-loop")
    assert tracker.is_resident("pinned-beta", session_key="s-loop")
    assert not tracker.is_resident("old-4", session_key="s-loop")
    assert await gate.adjudicate("old4_tool", {}, session_workdir=tmp_path) is not None

    refreshed = await startup_builder.build(startup_ctx)
    assert "Refreshed body after catalog dirty." in refreshed.text
