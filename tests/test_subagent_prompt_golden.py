"""Phase 0a golden characterization of ``build_subagent_prompt`` (legacy skill engine).

Pins the legacy skill menu and Phase 0b system-prompt invariance.
HLD: docs/design/skill-kernel-v2-hld.md DD-5, DD-6 (Phases 0a and 0b).
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from raven.agent.subagent.backends import raven_loop
from raven.agent.subagent.backends.raven_loop import build_subagent_prompt


@pytest.fixture(autouse=True)
def _isolated_host_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Golden results must never depend on the developer's ``~/.raven/config.json``."""
    import raven.home as rh

    cfg_home = tmp_path / "cfg_home"
    cfg_home.mkdir()
    monkeypatch.setenv("RAVEN_HOME", str(cfg_home))
    monkeypatch.setenv("HOME", str(cfg_home))
    monkeypatch.setenv("USERPROFILE", str(cfg_home))
    monkeypatch.delenv("RAVEN_CONFIG", raising=False)
    monkeypatch.setattr(rh, "_current_config_path", None, raising=False)
    assert rh.get_config_path().resolve().is_relative_to(tmp_path.resolve())
    return cfg_home


def _skill(home: Path, name: str, description: str) -> None:
    folder = home / "skills" / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\nBody of {name}.\n", encoding="utf-8"
    )


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    _skill(h, "zz-alpha", "alpha golden skill")
    _skill(h, "zz-beta", "beta golden skill")
    return h


@pytest.fixture
def work(tmp_path: Path) -> Path:
    w = tmp_path / "work"
    w.mkdir()
    return w


def _headings(prompt: str) -> list[str]:
    return [line for line in prompt.splitlines() if line.startswith("#")]


def test_section_order_and_directories(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    assert _headings(prompt) == ["# Subagent", "## Directories", "## Skills"]
    assert prompt.startswith("# Subagent\n\nYou are a subagent")
    assert prompt.index("## Directories") < prompt.index("## Skills")
    assert f"- Working directory: {work} " in prompt
    assert f"- Agent home: {home} " in prompt
    assert "Your final response will be reported back to the main agent." in prompt


def test_skill_catalog_is_xml_menu_naming_read_skill(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    assert 'Read a skill\'s instructions with read_skill("local/<name>")' in prompt
    assert "<skills>" in prompt
    for name, desc in (("zz-alpha", "alpha golden skill"), ("zz-beta", "beta golden skill")):
        assert f"<name>{name}</name>" in prompt
        assert f"<description>{desc}</description>" in prompt
    # Menu only: bodies are never inlined in the subagent prompt.
    assert "Body of zz-alpha" not in prompt


def test_without_read_skill_tool_menu_points_at_read_file(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_file"}))
    assert "Read SKILL.md with read_file to use a skill." in prompt
    assert "read_skill(" not in prompt


def test_default_tool_names_is_empty_set(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work)
    assert "Read SKILL.md with read_file to use a skill." in prompt


def test_skills_allow_empty_hides_menu(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}), [])
    assert "## Skills" not in prompt
    assert "<skills>" not in prompt
    assert _headings(prompt) == ["# Subagent", "## Directories"]


def test_skills_allow_list_narrows_menu(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}), ["zz-alpha"])
    assert "<name>zz-alpha</name>" in prompt
    assert "<name>zz-beta</name>" not in prompt


def test_skills_allow_unknown_name_hides_menu(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}), ["no-such-skill"])
    assert "## Skills" not in prompt


def test_no_soul_or_memory_sections(home: Path, work: Path) -> None:
    """Legacy subagent prompt carries no SOUL / memory / workspace-bootstrap text."""
    (home / "SOUL.md").write_text("SOUL-SENTINEL", encoding="utf-8")
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    assert "SOUL-SENTINEL" not in prompt


def test_explicit_catalog_wins_over_agent_home(home: Path, work: Path) -> None:
    class _Entry:
        name = "only-in-catalog"

    class _Registry:
        def list_all(self):
            return [_Entry()]

    class _Catalog:
        registry = _Registry()

        def build_skills_summary(self, only=None):
            return "CATALOG:" + ",".join(s.name for s in only)

    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}), catalog=_Catalog())
    assert "CATALOG:only-in-catalog" in prompt
    assert "zz-alpha" not in prompt


def test_system_prompt_is_byte_identical_across_minute_boundary(
    home: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Mock(wraps=datetime)
    monkeypatch.setattr(raven_loop, "datetime", clock)
    start = datetime(2026, 1, 1, 10, 0)

    clock.now.return_value = start
    first = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    clock.now.return_value = start + timedelta(seconds=61)
    second = build_subagent_prompt(home, work, frozenset({"read_skill"}))

    assert hashlib.sha256(first.encode()).hexdigest() == hashlib.sha256(second.encode()).hexdigest()


def test_system_prompt_contains_no_current_time(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    assert "Current Time:" not in prompt
