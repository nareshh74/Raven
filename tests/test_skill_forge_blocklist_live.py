"""The skill blocklist is read from the live config on every ask.

A settings switch writes ``skillForge.blocklist`` to disk; the running catalog
must hide and restore the skill on the next ask without being rebuilt.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from raven.config.live import LiveConfig, skill_blocklist
from raven.memory_engine import LocalSkillCatalog


def _write_skill(root: Path, name: str) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {name} skill\n---\n\nBody.\n", encoding="utf-8")


def _write_config(path: Path, blocklist: list[str]) -> None:
    path.write_text(json.dumps({"skillForge": {"blocklist": blocklist}}), encoding="utf-8")


def test_blocklist_flipped_on_disk_applies_without_a_rebuild(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _write_skill(workspace / "skills", "codeword")
    _write_skill(workspace / "skills", "other")
    cfg = tmp_path / "config.json"
    _write_config(cfg, [])
    live = LiveConfig(cfg)
    catalog = LocalSkillCatalog(
        workspace,
        builtin_skills_dir=tmp_path / "no-builtin",
        start_watcher=False,
        blocklist_reader=lambda: skill_blocklist(live),
    )

    def names() -> set[str]:
        return {m.name for m in catalog.pool._registry.list_all()}

    def hits() -> set[str]:
        """What retrieval actually returns.

        The registry view above is what the pool reads when it builds its
        index; this is the path a turn takes. They are asserted together
        because only the second one fails when the index is stale: the pool
        rebuilds on file events, and a settings switch raises none.
        """
        return {h.name for h in catalog.pool.search("codeword")}

    assert not catalog._is_blocked("codeword")
    assert names() == {"codeword", "other"}
    assert "codeword" in hits()

    _write_config(cfg, ["codeword"])
    assert catalog._is_blocked("codeword")
    assert names() == {"other"}
    assert "codeword" not in hits()

    _write_config(cfg, [])
    assert not catalog._is_blocked("codeword")
    assert names() == {"codeword", "other"}
    assert "codeword" in hits()


def test_without_a_reader_the_config_list_still_applies(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _write_skill(workspace / "skills", "codeword")

    class Config:
        enabled = False
        blocklist = ["CodeWord"]

    catalog = LocalSkillCatalog(workspace, config=Config(), builtin_skills_dir=tmp_path / "nb", start_watcher=False)
    assert catalog._is_blocked("codeword")


def test_skill_blocklist_reads_both_spellings(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps({"skill_forge": {"blocklist": ["A"]}, "skillForge": {"blocklist": ["b"]}}), encoding="utf-8"
    )
    assert skill_blocklist(LiveConfig(cfg)) == frozenset({"a", "b"})


def test_pack_created_after_catalog_start_is_reloaded(tmp_path: Path, monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr("raven.memory_engine.skill_local.registry.time.monotonic", lambda: clock[0])
    pack = tmp_path / "late-pack"
    catalog = LocalSkillCatalog(
        tmp_path / "workspace",
        config=SimpleNamespace(local_dirs=[SimpleNamespace(path=str(pack), enabled=True)], enabled=True),
        builtin_skills_dir=tmp_path / "no-builtin",
        start_watcher=False,
    )
    assert catalog.pool.search("codeword") == []
    _write_skill(pack, "codeword")
    clock[0] += 5.0
    assert [hit.name for hit in catalog.pool.search("codeword")] == ["codeword"]

    (pack / "codeword" / "SKILL.md").unlink()
    clock[0] += 5.0
    assert catalog.pool.search("codeword") == []


def test_catalog_listing_checks_availability_without_per_skill_lookups(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    for index in range(20):
        _write_skill(workspace / "skills", f"probe-{index}")
    catalog = LocalSkillCatalog(
        workspace, builtin_skills_dir=tmp_path / "no-builtin", start_watcher=False,
    )
    monkeypatch.delenv("RAVEN_TEST_MISSING_REQUIREMENT", raising=False)
    unavailable = catalog.registry.get("probe-0")
    unavailable.requires = {"env": ["RAVEN_TEST_MISSING_REQUIREMENT"]}
    unavailable.always = True
    calls = []
    original = catalog.registry.get

    def get(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(catalog.registry, "get", get)
    assert len(catalog.list_skills()) == 19
    assert len(catalog.list_skills(filter_unavailable=False)) == 20
    assert catalog.get_always_skills() == []
    summary = catalog.build_skills_summary()
    assert '<skill available="false">' in summary
    assert "ENV: RAVEN_TEST_MISSING_REQUIREMENT" in summary
    assert calls == []
