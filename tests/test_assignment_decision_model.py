from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from raven.agent.subagent import assignment as asg
from raven.agent.subagent import spawn_tool as spawn_module
from raven.agent.subagent.backends import AgentMeta
from raven.agent.subagent.dag_tool import SubAgentDagTool

NAMES = ["DSH", "Raven-Code", "Raven-General"]
TASK = "Write a PowerShell script to deploy the service"
NO_OVERRIDE = {
    "category": None,
    "heuristic_pick": None,
    "overridden": False,
    "from": None,
    "to": None,
    "pool": None,
    "panic_fallback": False,
    "cooled_override": False,
}


@pytest.fixture
def rows(tmp_path, monkeypatch):
    path = tmp_path / "usage.jsonl"
    monkeypatch.setattr(asg, "_telemetry_path", lambda: path)
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    monkeypatch.setenv("RAVEN_CODING_STATS_PATH", str(tmp_path / "coding-agent-stats.json"))
    monkeypatch.setenv("RAVEN_CODING_PROBE_STATE_PATH", str(tmp_path / "subagent_test_state.json"))

    def read():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    return read


def _decide(monkeypatch, pick=None, reason=None, exc=None):
    async def fake(binding, task, roster, names, info=None, **_):
        if info is not None:
            info.update(model="m1", latency_ms=1.0, confidence=0.9, fallback_reason=reason)
        if exc:
            raise exc
        return pick

    monkeypatch.setattr(asg, "select_specialist_with_decision_model", fake)


async def _assign(requested, task="Plan a trip", names=NAMES, groups=None):
    assigned = await asg.assign_specialist(
        Mock(), kind="spawn", call_id="c1", requested=requested, task_text=task, roster_text="r",
        names=names, groups=groups,
    )
    target, _ = assigned.dispatch(groups or {})
    return target


@pytest.mark.asyncio
async def test_explicit_requested_agent_bypasses_decision_model(monkeypatch, rows):
    called = False

    async def fake(*args, **kwargs):
        nonlocal called
        called = True
        return "Raven-General"

    monkeypatch.setattr(asg, "select_specialist_with_decision_model", fake)
    assert await _assign("DSH") == "DSH"
    assert not called
    row = rows()[0]
    assert (row["outcome"], row["caller_requested_agent"], row["decision_pick"], row["final_agent"]) == (
        "explicit", "DSH", None, "DSH")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"pick": None, "reason": "circuit_open"}, "circuit_open"),
        ({"pick": None, "reason": "timeout"}, "timeout"),
        ({"exc": RuntimeError("boom")}, "error"),
        ({"pick": "not-a-roster-agent"}, "invalid"),
    ],
)
async def test_auto_falls_back_on_decision_failure(monkeypatch, rows, kw, reason):
    _decide(monkeypatch, **kw)
    assert await _assign("auto") == "Raven-General"
    row = rows()[0]
    assert (row["outcome"], row["fallback_reason"], row["final_agent"]) == ("fallback_default", reason, "Raven-General")


@pytest.mark.asyncio
async def test_no_requested_agent_falls_to_generic_then_none(monkeypatch, rows):
    _decide(monkeypatch, pick=None, reason="timeout")
    monkeypatch.setattr(asg, "GENERIC_AGENT", "missing")
    assert await _assign(None) is None
    monkeypatch.setattr(asg, "GENERIC_AGENT", "Raven-General")
    assert await _assign("auto") == "Raven-General"
    assert rows()[-1]["outcome"] == "fallback_default"


@pytest.mark.asyncio
async def test_decision_model_coding_pick_ignores_scoreboard(monkeypatch, rows, tmp_path):
    _decide(monkeypatch, pick="Raven-Code")
    stats = {"version": 1, "categories": {"devops_scripting": {"Raven-Code": {"attempts": 4}}}}
    (tmp_path / "coding-agent-stats.json").write_text(json.dumps(stats), encoding="utf-8")
    assert await _assign(None, TASK) == "Raven-Code"
    assert rows()[0]["coding"] == NO_OVERRIDE


@pytest.mark.asyncio
async def test_stale_probe_failure_does_not_exclude_hermes(monkeypatch, rows, tmp_path):
    _decide(monkeypatch, pick="Hermes Agent")
    verdict = {
        "source": "config",
        "name": "Hermes Agent",
        "fingerprint": "1f7241195b160b0c",
        "ok": False,
        "detail": "Gateway inaccessible: client_elevated",
        "testedAtMs": 1,
    }
    (tmp_path / "subagent_test_state.json").write_text(
        json.dumps({"version": 1, "verdicts": [verdict]}), encoding="utf-8"
    )
    assert await _assign(None, TASK, names=["Hermes Agent", "DSH"]) == "Hermes Agent"
    assert rows()[0]["coding"] == NO_OVERRIDE


def _spawn_tool(tmp_path):
    manager = Mock(workspace=tmp_path)
    manager.list_agents.return_value = [AgentMeta(n, "", True, True) for n in NAMES]
    manager.session_dir_for.return_value = tmp_path
    manager.spawn = AsyncMock(return_value="spawned")
    return spawn_module.SpawnTool(manager, decision_binding=Mock()), manager


@pytest.mark.asyncio
async def test_instance_resume_stays_pinned(monkeypatch, rows, tmp_path):
    select = AsyncMock(return_value="Raven-General")
    monkeypatch.setattr(asg, "select_specialist_with_decision_model", select)
    tool, manager = _spawn_tool(tmp_path)
    monkeypatch.setattr(tool, "_pinned_instance_agent", lambda *a, **k: "DSH")
    assert await tool.execute("T", "do it", node_id="n1", subagent="Raven-Code", instance="h1") == "spawned"
    select.assert_not_called()
    assert manager.spawn.await_args.kwargs["agent"] == "DSH"
    row = rows()[0]
    assert (row["outcome"], row["flag"], row["final_agent"]) == ("pinned", "instance_pinned", "DSH")
    assert row["coding"] == NO_OVERRIDE


@pytest.mark.asyncio
async def test_spawn_explicit_agent_bypasses_model(monkeypatch, rows, tmp_path):
    select = AsyncMock(return_value="Raven-General")
    monkeypatch.setattr(asg, "select_specialist_with_decision_model", select)
    tool, manager = _spawn_tool(tmp_path)
    await tool.execute("T", "Plan a trip", node_id="n2", subagent="DSH")
    select.assert_not_awaited()
    assert manager.spawn.await_args.kwargs["agent"] == "DSH"


@pytest.mark.asyncio
async def test_dag_nodes_call_model_and_fall_back(monkeypatch, rows):
    calls = []

    async def fake(binding, task, roster, names, info=None, **_):
        calls.append(task)
        if "fail" in task:
            if info is not None:
                info["fallback_reason"] = "circuit_open"
            return None
        return "Raven-General"

    monkeypatch.setattr(asg, "select_specialist_with_decision_model", fake)
    dag = SimpleNamespace(
        _active_decision_binding=lambda: Mock(),
        _registry=SimpleNamespace(names=lambda: NAMES, roster_text=lambda: "r"),
        _pinned_node_agent=lambda conv, inst: "DSH" if inst else None,
    )
    nodes = [
        {"id": "a", "prompt_template": "p"},
        {"id": "b", "subagent": "Raven-Code", "prompt_template": "p"},
        {"id": "c", "subagent": "auto", "prompt_template": "fail"},
        {"id": "d", "instance": "h1", "subagent": "Raven-Code", "prompt_template": "p"},
    ]
    out = await SubAgentDagTool._resolve_auto_subagents(dag, nodes)
    assert [n["subagent"] for n in out] == ["Raven-General", "Raven-Code", "Raven-General", "DSH"]
    assert len(calls) == 2
    kinds = {r["call_id"]: r["outcome"] for r in rows()}
    assert kinds == {"a": "routed", "b": "explicit", "c": "fallback_default", "d": "pinned"}
