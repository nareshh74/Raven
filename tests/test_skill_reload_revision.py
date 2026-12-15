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
    assert reg.refresh() > first


def test_revision_bumps_after_skill_added(tmp_path):
    reg = _registry(tmp_path, 3)
    first = reg.revision()
    _mk(tmp_path / "builtin", "brand-new")
    assert reg.refresh() > first


def test_revision_stable_when_unchanged(tmp_path):
    reg = _registry(tmp_path, 3)
    first = reg.revision()
    assert reg.refresh() == first


def test_warm_check_220_skills_under_10ms(tmp_path):
    reg = _registry(tmp_path, 220)
    reg.list_all()
    times = []
    for _ in range(300):
        t = time.perf_counter()
        reg.revision()
        times.append(time.perf_counter() - t)
    times.sort()
    assert times[150] < 0.010 and times[284] < 0.010, f"p50={times[150]*1000:.2f} p95={times[284]*1000:.2f} ms"
    before = reg.revision()
    p = tmp_path / "builtin" / "skill-7" / "SKILL.md"
    p.write_text(p.read_text() + "edited!", encoding="utf-8")
    assert reg.revision() > before  # a real edit is seen immediately, not a stale no-op


def test_walk_stops_at_cap_during_traversal(tmp_path):
    for i in range(50):
        _mk(tmp_path, f"s{i:02}")
    got = list(SkillRegistry._iter_skill_dirs(tmp_path, limit=7))
    assert len(got) == 7


def _host():
    from types import SimpleNamespace

    from raven.agent.loop.organ_glue import OrganGlueMixin

    class Host(OrganGlueMixin):
        pass

    host = Host()
    host._skill_read_tracker = None
    return host, SimpleNamespace


def _turn(host, ns, history, frozen, live):
    """One turn: assemble history + new user msg, emit changes; return the new msg."""
    skills = {k: ns(content_digest=v, canonical_id=k, name=k, body="b") for k, v in live.items()}
    snap = ns(by_canonical_id=skills)
    msg = {"role": "user", "content": "go"}
    host._append_active_skill_changes("s", "log", [*history, msg], frozen, snap)
    return msg


def _history_of(msg):
    return {"role": "user", "content": msg["content"]}


def test_a_b_a_rollback_with_retained_notice_restores_a():
    host, ns = _host()
    frozen = {"id": "A"}
    b = _turn(host, ns, [], frozen, {"id": "B"})
    assert 'states="id=B"' in b["content"]
    back = _turn(host, ns, [_history_of(b)], frozen, {"id": "A"})
    assert 'states="id=A"' in back["content"]
    # revoked -> restored behaves the same
    rev = _turn(host, ns, [_history_of(b)], frozen, {})
    assert "revoked" in rev["content"]
    assert 'states="id=A"' in _turn(host, ns, [_history_of(rev)], frozen, {"id": "A"})["content"]


def test_silent_trim_without_compaction_marker_reemits():
    host, ns = _host()
    frozen = {"id": "A"}
    first = _turn(host, ns, [], frozen, {"id": "B"})
    assert "active_reload" in first["content"]
    again = _turn(host, ns, [], frozen, {"id": "B"})  # notice no longer in history
    assert 'states="id=B"' in again["content"]
    # and once retained, no duplicate emission
    assert "active_reload" not in _turn(host, ns, [_history_of(first)], frozen, {"id": "B"})["content"]


def test_failed_unpersisted_turn_is_retried():
    host, ns = _host()
    frozen = {"id": "A"}
    _turn(host, ns, [], frozen, {"id": "B"})  # turn emitted but never persisted
    retry = _turn(host, ns, [], frozen, {"id": "B"})
    assert 'states="id=B"' in retry["content"]


def test_warm_check_does_not_walk_tree(tmp_path, monkeypatch):
    reg = _registry(tmp_path, 10)
    reg.refresh()

    def boom(*a, **k):
        raise AssertionError("warm check must not walk the tree")

    monkeypatch.setattr(os, "walk", boom)
    reg.refresh()


def test_router_cache_key_includes_blocklist():
    import inspect
    from raven.agent.loop.organ_glue import OrganGlueMixin

    src = inspect.getsource(OrganGlueMixin._get_session_skill_router)
    assert "blocked" in src.split("revision = ")[1].split("\n")[0]
    src2 = inspect.getsource(OrganGlueMixin._v2_catalog_snapshot)
    assert "blocked" in src2.split("revision = ")[1].split("\n")[0] or "blocklist" in src2
