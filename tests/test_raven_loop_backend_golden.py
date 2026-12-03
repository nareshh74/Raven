"""Phase 0a golden characterization of ``RavenLoopBackend`` turn setup (legacy).

Offline: a stub provider records the first model call; no network, no LLM.
HLD: docs/design/skill-kernel-v2-hld.md DD-5 (Phase 0a).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from raven.agent.subagent.backends.raven_loop import RavenLoopBackend
from raven.contracts.llm_provider import LLMResponse


class _StubProvider:
    """Records each ``chat_with_retry`` call and answers ``done`` at once."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat_with_retry(self, messages, tools=None, model=None, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "model": model})
        return LLMResponse(content="done")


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


def _write_skill(home: Path, name: str) -> None:
    folder = home / "skills" / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: golden {name}\n---\n\nBody {name}.\n", encoding="utf-8"
    )


def _tool_names(call: dict[str, Any]) -> list[str]:
    return [(t.get("function") or t).get("name") for t in (call["tools"] or [])]


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    _write_skill(h, "zz-alpha")
    return h


@pytest.fixture
def work(tmp_path: Path) -> Path:
    w = tmp_path / "work"
    w.mkdir()
    return w


async def _run(backend: RavenLoopBackend, work: Path, task: str = "do the thing") -> str:
    return await backend.run(task, task_id="t1", workspace=work, executor=None)


async def test_first_call_is_system_then_user_and_returns_answer(home: Path, work: Path) -> None:
    provider = _StubProvider()
    backend = RavenLoopBackend(provider=provider, model="m", agent_home=home)
    assert await _run(backend, work) == "done"

    first = provider.calls[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user"]
    assert first[0]["content"].startswith("# Subagent")
    assert "<name>zz-alpha</name>" in first[0]["content"]
    # The task is the user message; skills are NOT delivered as user content.
    assert first[1]["content"] == "do the thing"
    assert provider.calls[0]["model"] == "m"


async def test_resumed_history_is_not_given_a_second_system_prompt(home: Path, work: Path) -> None:
    provider = _StubProvider()
    backend = RavenLoopBackend(provider=provider, model="m", agent_home=home)
    history = [{"role": "system", "content": "OLD SYSTEM"}, {"role": "user", "content": "earlier"}]
    await backend.run("next", task_id="t1", workspace=work, executor=None, history=history)

    roles = [m["role"] for m in provider.calls[0]["messages"]]
    assert roles == ["system", "user", "user"]
    assert provider.calls[0]["messages"][0]["content"] == "OLD SYSTEM"


async def test_read_skill_registered_find_skill_is_not(home: Path, work: Path) -> None:
    """Legacy: a subagent can ``read_skill`` but has no ``find_skill`` router tool."""
    provider = _StubProvider()
    await _run(RavenLoopBackend(provider=provider, model="m", agent_home=home), work)
    names = _tool_names(provider.calls[0])
    assert "read_skill" in names
    assert "find_skill" not in names


async def test_tools_allow_gates_read_skill_and_menu_fallback(home: Path, work: Path) -> None:
    provider = _StubProvider()
    backend = RavenLoopBackend(provider=provider, model="m", agent_home=home, tools_allow=["read_file"])
    await _run(backend, work)
    assert "read_skill" not in _tool_names(provider.calls[0])
    system = provider.calls[0]["messages"][0]["content"]
    assert "Read SKILL.md with read_file to use a skill." in system


async def test_skills_allow_empty_hides_menu_in_run(home: Path, work: Path) -> None:
    provider = _StubProvider()
    backend = RavenLoopBackend(provider=provider, model="m", agent_home=home, skills_allow=[])
    await _run(backend, work)
    assert "## Skills" not in provider.calls[0]["messages"][0]["content"]


async def test_each_run_gets_its_own_skill_read_tracker(
    home: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """raven_loop.py:552 builds a fresh ``SkillReadTracker`` per ``_run`` (no sharing)."""
    import raven.agent.tools.skill_gates as gates

    created: list[Any] = []
    real = gates.SkillReadTracker

    class _Spy(real):  # type: ignore[misc, valid-type]
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            created.append(self)

    monkeypatch.setattr(gates, "SkillReadTracker", _Spy)
    backend = RavenLoopBackend(provider=_StubProvider(), model="m", agent_home=home)
    await _run(backend, work)
    await _run(backend, work)

    assert len(created) == 2
    assert created[0] is not created[1]


async def test_prompt_time_line_is_in_system_message_p3(home: Path, work: Path) -> None:
    """P3 legacy bug carried into the live run: time sits in the system message."""
    provider = _StubProvider()
    await _run(RavenLoopBackend(provider=provider, model="m", agent_home=home), work)
    msgs = provider.calls[0]["messages"]
    assert "Current Time:" in msgs[0]["content"]
    # Phase 0b will move it out of the system prefix; today the user turn has none.
    assert "Current Time:" not in msgs[1]["content"]
