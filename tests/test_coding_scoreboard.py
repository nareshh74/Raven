"""Cover ACP remote errors and decision-model routing to coding harnesses."""

from unittest.mock import AsyncMock, Mock

import pytest

from raven.acp_client.protocol import AcpRemoteError
from raven.agent.subagent import assignment
from raven.agent.subagent.backends import AgentMeta
from raven.agent.subagent.spawn_tool import SpawnTool

HARNESSES = ["Hermes Agent", "Codex", "DSH", "Claude Code", "GitHub Copilot"]


def test_acp_remote_error_includes_gateway_detail():
    data = {"details": "Gateway inaccessible: client_elevated"}
    error = AcpRemoteError("session/new", -32603, "Internal error", data)
    assert str(error) == "session/new failed: [-32603] Internal error: Gateway inaccessible: client_elevated"
    assert (error.method, error.code, error.message, error.data) == ("session/new", -32603, "Internal error", data)


@pytest.mark.parametrize(
    ("data", "expected_tail"),
    [
        ("plain text", "Internal error: plain text"),
        (["a", "b"], "Internal error"),
        (7, "Internal error"),
        (None, "Internal error"),
        ({"details": 7}, "Internal error"),
        ({"details": "Internal error"}, "Internal error"),
    ],
)
def test_acp_remote_error_handles_non_dict_and_duplicate_data(data, expected_tail):
    error = AcpRemoteError("session/new", -32603, "Internal error", data)
    assert str(error) == f"session/new failed: [-32603] {expected_tail}"


@pytest.mark.asyncio
@pytest.mark.parametrize("chosen", HARNESSES)
async def test_spawn_routes_to_harness_picked_by_decision_model(chosen, monkeypatch, tmp_path):
    decide = AsyncMock(return_value=chosen)
    monkeypatch.setattr(assignment, "select_specialist_with_decision_model", decide)
    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "usage.jsonl")
    monkeypatch.setenv("RAVEN_CODING_STATS_PATH", str(tmp_path / "coding-agent-stats.json"))
    monkeypatch.setenv("RAVEN_CODING_PROBE_STATE_PATH", str(tmp_path / "subagent_test_state.json"))
    manager = Mock(workspace=tmp_path)
    manager.list_agents.return_value = [AgentMeta(name, "", False, True) for name in HARNESSES]
    manager.session_dir_for.return_value = tmp_path
    manager.spawn = AsyncMock(return_value="spawned")
    tool = SpawnTool(manager, decision_binding=Mock())

    assert await tool.execute("Deploy", "Write a PowerShell script to deploy the service", node_id="automatic") == (
        "spawned"
    )
    decide.assert_awaited_once()
    assert decide.await_args.args[3] == HARNESSES
    assert manager.spawn.await_args.kwargs["agent"] == chosen
