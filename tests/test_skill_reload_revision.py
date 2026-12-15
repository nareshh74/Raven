"""Regression: registry revision tracks disk edits cheaply (H1/H3) and
organ_glue router/snapshot cache keys include blocklist (H2)."""
import os
import time
from pathlib import Path

from raven.memory_engine.skill_local.registry import SkillRegistry


def _mk(root: Path, name: str, body: str = "x") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "SKILL.md"
    p.write_text(f"---\nname: {name}\ndescription: d {name}\n---\n{body}\n", encoding="utf-8")
    return p


def _registry(tmp_path: Path, count: int) -> SkillRegistry:
    builtin = tmp_path / "builtin"
    for i in range(count):
        _mk(builtin, f"skill-{i}")
    return SkillRegistry(tmp_path / "ws", builtin_skills_dir=builtin)


def test_revision_bumps_after_skill_edit(tmp_path):
    reg = _registry(tmp_path, 3)
    reg.list_all()
    first = reg.revision()
    p = tmp_path / "builtin" / "skill-1" / "SKILL.md"
    p.write_text(p.read_text() + "more content\n", encoding="utf-8")
    reg._next_disk_check = 0.0
    assert reg.revision() > first


def test_revision_bumps_after_skill_added(tmp_path):
    reg = _registry(tmp_path, 3)
    first = reg.revision()
    _mk(tmp_path / "builtin", "brand-new")
    reg._next_disk_check = 0.0
    assert reg.revision() > first


def test_revision_stable_when_unchanged(tmp_path):
    reg = _registry(tmp_path, 3)
    first = reg.revision()
    reg._next_disk_check = 0.0
    assert reg.revision() == first


def test_warm_check_220_skills_under_10ms(tmp_path):
    reg = _registry(tmp_path, 220)
    reg.revision()  # cold scan
    best = 1.0
    for _ in range(5):
        reg._next_disk_check = 0.0
        t = time.perf_counter()
        reg.revision()
        best = min(best, time.perf_counter() - t)
    assert best < 0.010, f"warm revision check took {best * 1000:.1f} ms"


def test_warm_check_does_not_walk_tree(tmp_path, monkeypatch):
    reg = _registry(tmp_path, 10)
    reg.revision()
    reg._next_disk_check = 0.0

    def boom(*a, **k):
        raise AssertionError("warm check must not walk the tree")

    monkeypatch.setattr(os, "walk", boom)
    reg.revision()


def test_router_cache_key_includes_blocklist():
    import inspect
    from raven.agent.loop.organ_glue import OrganGlueMixin

    src = inspect.getsource(OrganGlueMixin._get_session_skill_router)
    assert "blocked" in src.split("revision = ")[1].split("\n")[0]
    src2 = inspect.getsource(OrganGlueMixin._v2_catalog_snapshot)
    assert "blocked" in src2.split("revision = ")[1].split("\n")[0] or "blocklist" in src2
