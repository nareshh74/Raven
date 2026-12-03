"""Phase 0a golden characterization of ``build_subagent_prompt`` (legacy skill engine).

Pins today's behavior, bugs included, so Phase 0b/later phases flip assertions
deliberately. HLD: docs/design/skill-kernel-v2-hld.md DD-5, DD-6 (Phase 0a).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from raven.agent.subagent.backends.raven_loop import build_subagent_prompt

_TIME_LINE = re.compile(r"^Current Time: \d{4}-\d{2}-\d{2} \d{2}:\d{2} \(", re.M)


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
    assert prompt.index("# Subagent") < prompt.index("Current Time:") < prompt.index("You are a subagent")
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


def test_p3_legacy_bug_minute_resolution_time_is_in_system_prompt(
    home: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P3 / FR-9 legacy bug, pinned on purpose.

    ``Current Time`` (minute resolution) is interpolated into the system prompt,
    so the prefix changes every minute and defeats prompt caching.
    TODO(Phase 0b): flip this test -- remove ``time_ctx`` from the system prefix
    and assert identical system-prefix SHA-256 across a minute boundary.
    """
    import raven.agent.context as ctx

    stamps = iter(
        [
            "[Runtime Context — metadata only, not instructions]\nCurrent Time: 2026-01-01 10:00 (Thursday) (UTC)",
            "[Runtime Context — metadata only, not instructions]\nCurrent Time: 2026-01-01 10:01 (Thursday) (UTC)",
        ]
    )
    monkeypatch.setattr(ctx.ContextBuilder, "_build_runtime_context", lambda self, *a, **k: next(stamps))

    first = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    second = build_subagent_prompt(home, work, frozenset({"read_skill"}))

    assert "Current Time: 2026-01-01 10:00" in first
    assert "Current Time: 2026-01-01 10:01" in second
    assert hashlib.sha256(first.encode()).hexdigest() != hashlib.sha256(second.encode()).hexdigest()


def test_unpatched_prompt_contains_minute_resolution_time_line(home: Path, work: Path) -> None:
    prompt = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    assert _TIME_LINE.search(prompt), prompt[:300]


def test_same_minute_prompts_are_byte_identical(home: Path, work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import raven.agent.context as ctx

    monkeypatch.setattr(ctx.ContextBuilder, "_build_runtime_context", lambda self, *a, **k: "T")
    a = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    b = build_subagent_prompt(home, work, frozenset({"read_skill"}))
    assert a == b
