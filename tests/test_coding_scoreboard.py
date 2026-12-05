"""Cover coding scoreboard ranking, persistence, and subagent integration."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock

import pytest

from raven.acp_client.protocol import AcpRemoteError
from raven.agent.subagent import manager as manager_module
from raven.agent.subagent import spawn_tool as spawn_module
from raven.agent.subagent.backends import AgentMeta
from raven.agent.subagent.coding_scoreboard import classify_coding_task, record_coding_outcome, select_coding_agent

OPS_TASK = "Write a PowerShell script to deploy the service"
ASSIGN = "raven.agent.subagent.assignment"


@pytest.fixture
def stats_path(tmp_path, monkeypatch):
    path = tmp_path / "coding-agent-stats.json"
    monkeypatch.setenv("RAVEN_CODING_STATS_PATH", str(path))
    monkeypatch.setenv("RAVEN_CODING_PROBE_STATE_PATH", str(tmp_path / "subagent_test_state.json"))
    return path


def test_acp_remote_error_includes_gateway_detail():
    data = {"details": "Gateway inaccessible: client_elevated"}
    error = AcpRemoteError("session/new", -32603, "Internal error", data)
    assert str(error) == "session/new failed: [-32603] Internal error: Gateway inaccessible: client_elevated"
    assert (error.method, error.code, error.message, error.data) == ("session/new", -32603, "Internal error", data)


@pytest.mark.parametrize(
    ("task", "category"),
    [
        ("Implement a Python backend API", "python_backend"),
        ("Build a React component", "frontend_ui"),
        ("Refactor module boundaries", "refactor_architecture"),
        ("Fix failing tests", "bugfix_debugging"),
        (OPS_TASK, "devops_scripting"),
        ("Write a standalone sorting algorithm", "general_coding"),
        ("Implement a binary search tree", "general_coding"),
        ("Write a research report on Python and React", None),
        ("Create a visual design for a web UI", None),
        ("Send an email and add a calendar invite", None),
        ("Draft a blog post about Python", None),
        ("Write a blog post about Python", None),
        ("Write Python code to validate email addresses", "python_backend"),
        ("Write a YouTube video script", None),
        ("Summarize trading positions", None),
        ("Read-only inspection of a Python repo", None),
        ("Inspect Python files for bugs", None),
        ("PR review\n\nInspect Python files for regressions", None),
        ("Fix crash in login flow", "bugfix_debugging"),
    ],
)
def test_classification(task, category):
    assert classify_coding_task(task) == category


def test_corrupt_stats_and_probe_files_degrade_safely(stats_path):
    probe_path = stats_path.with_name("probes.json")
    stats_path.write_text("{not valid json", encoding="utf-8")
    probe_path.write_text('{"verdicts": [{"name": "DSH", "ok": false, "testedAtMs": true}]}', encoding="utf-8")
    assert select_coding_agent(OPS_TASK, ["DSH", "Hermes Agent"], probe_state_path=probe_path) == "DSH"
    stats_path.write_text("[]", encoding="utf-8")
    assert select_coding_agent(OPS_TASK, ["DSH", "Hermes Agent"], probe_state_path=probe_path) == "DSH"
    with pytest.raises(ValueError):
        record_coding_outcome("DSH", OPS_TASK, ok=True, stats_path=stats_path)
    assert stats_path.read_text(encoding="utf-8") == "[]"


def test_scoreboard_respects_policy_fields_from_stats_json(stats_path):
    stats_path.write_text(
        json.dumps(
            {
                "version": 1,
                "ewma_alpha": 0.5,
                "cold_start_min_attempts": 1,
                "cooldown_dispatches": 5,
            }
        ),
        encoding="utf-8",
    )
    record_coding_outcome("DSH", OPS_TASK, ok=True, stats_path=stats_path)
    record_coding_outcome("DSH", OPS_TASK, ok=False, error_text="HTTP 429", stats_path=stats_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["categories"]["devops_scripting"]["DSH"]["ewma_score"] == 0.75
    assert stats["agents"]["DSH"]["cooldown_until_seq"] == 7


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


def test_cold_start_rotates_across_enabled_coding_agents(stats_path):
    roster = ["Raven-Research", "Raven-Code", "DSH", "Hermes Agent"]
    for expected in ["Raven-Code", "DSH", "Hermes Agent"] * 2:
        assert select_coding_agent(OPS_TASK, roster) == expected
        record_coding_outcome(expected, OPS_TASK, ok=True)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["total_dispatches"] == 6
    assert select_coding_agent("Implement a Python API", ["Hermes Agent", "DSH"]) == "DSH"
    assert select_coding_agent("Implement a Python API", ["Hermes Agent"]) == "Hermes Agent"


def test_category_eligibility_and_fallback(stats_path):
    task = "Build a React component"
    roster = ["Hermes Agent", "DSH"]
    assert select_coding_agent(task, roster) == "DSH"
    assert select_coding_agent(task, ["Hermes Agent"]) == "Hermes Agent"
    stats_path.write_text(
        json.dumps({"agents": {"DSH": {"eligible_categories": ["python_backend"]}}}), encoding="utf-8"
    )
    assert select_coding_agent(task, roster) == "Hermes Agent"
    assert select_coding_agent(task, ["DSH"]) is None


def test_cold_start_ties_use_global_attempts_then_last_use(stats_path):
    stats_path.write_text(
        json.dumps(
            {
                "agents": {
                    "DSH": {"global_attempts": 2, "last_used_seq": 2},
                    "Hermes Agent": {"global_attempts": 2, "last_used_seq": 3},
                    "Raven-Code": {"global_attempts": 3, "last_used_seq": 1},
                }
            }
        ),
        encoding="utf-8",
    )
    assert select_coding_agent(OPS_TASK, ["Raven-Code", "Hermes Agent", "DSH"]) == "DSH"


def test_only_latest_explicit_probe_failure_excludes_an_agent(stats_path):
    probe_path = stats_path.with_name("probes.json")
    probe_path.write_text(
        json.dumps(
            {
                "verdicts": [
                    {"name": "DSH", "ok": False, "testedAtMs": 5},
                    {"name": "DSH", "ok": True, "testedAtMs": 4},
                    {"name": "Hermes Agent", "ok": False, "testedAtMs": 2},
                    {"name": "Hermes Agent", "ok": True, "testedAtMs": 3},
                    {"name": "Codex", "ok": None, "testedAtMs": 5},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert select_coding_agent(OPS_TASK, ["DSH", "Hermes Agent"], probe_state_path=probe_path) == "Hermes Agent"
    assert select_coding_agent(OPS_TASK, ["DSH", "Raven-Code"], probe_state_path=probe_path) == "Raven-Code"
    assert select_coding_agent(OPS_TASK, ["DSH", "Codex"], probe_state_path=probe_path) == "Codex"
    assert select_coding_agent(OPS_TASK, ["DSH"], probe_state_path=probe_path) is None


def test_ucb_bonus_and_cooldown_change_warm_ranking(stats_path):
    stats = {
        "total_dispatches": 10,
        "agents": {"DSH": {"cooldown_until_seq": 11}},
        "categories": {
            "devops_scripting": {
                "DSH": {"attempts": 2, "successes": 1, "ewma_score": 0.53},
                "Hermes Agent": {"attempts": 8, "successes": 4, "ewma_score": 0.55},
            }
        },
    }
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    roster = ["Hermes Agent", "DSH"]
    assert select_coding_agent(OPS_TASK, roster) == "Hermes Agent"
    stats["total_dispatches"] = 11
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    assert select_coding_agent(OPS_TASK, roster) == "DSH"
    stats["ucb_c"] = 0
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    assert select_coding_agent(OPS_TASK, roster) == "Hermes Agent"


@pytest.mark.parametrize(
    "error", ["HTTP 429", "402 Payment Required", "Quota", "rate_limited", "usage limit", "exhausted", "credits"]
)
def test_clean_failed_and_quota_outcomes_are_persisted(stats_path, error):
    record_coding_outcome("DSH", OPS_TASK, ok=True, stats_path=stats_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["categories"]["devops_scripting"]["DSH"]["ewma_score"] == 0.65
    record_coding_outcome("DSH", OPS_TASK, ok=False, error_text="broken build")
    record_coding_outcome("DSH", OPS_TASK, ok=False, error_text=error)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["total_dispatches"] == 3
    assert stats["agents"]["DSH"] == {
        "global_attempts": 2,
        "global_successes": 1.0,
        "global_quota_failures": 1,
        "cooldown_until_seq": 6,
        "last_used_seq": 3,
    }
    assert stats["categories"]["devops_scripting"]["DSH"] == {
        "attempts": 2,
        "successes": 1.0,
        "rework_requests": 1,
        "quota_failures": 1,
        "ewma_score": 0.455,
        "last_used_seq": 3,
    }
    assert select_coding_agent(OPS_TASK, ["DSH", "Hermes Agent"]) == "Hermes Agent"


def test_concurrent_outcomes_keep_every_dispatch(stats_path):
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: record_coding_outcome("DSH", OPS_TASK, ok=True), range(12)))
    assert json.loads(stats_path.read_text(encoding="utf-8"))["total_dispatches"] == 12


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task", "chosen", "expected"),
    [
        (OPS_TASK, "Raven-Code", "DSH"),
        (OPS_TASK, "Raven-Research", "Raven-Research"),
        (OPS_TASK, "Raven-Design", "Raven-Design"),
        (OPS_TASK, "Raven-CodeReviewer", "Raven-CodeReviewer"),
        (OPS_TASK, "Raven-CodeTester", "Raven-CodeTester"),
        (OPS_TASK, "Raven-General", "Raven-General"),
        ("Write a YouTube video script", "Raven-Code", "Raven-Code"),
    ],
)
async def test_spawn_routes_only_coding_choices(stats_path, monkeypatch, task, chosen, expected):
    decide = AsyncMock(return_value=chosen)
    monkeypatch.setattr(ASSIGN + ".select_specialist_with_decision_model", decide)
    tool = spawn_module.SpawnTool(Mock())
    roster = [
        AgentMeta(name, "", False, True)
        for name in [
            "DSH",
            "Raven-Code",
            "Raven-Research",
            "Raven-Design",
            "Raven-CodeReviewer",
            "Raven-CodeTester",
            "Raven-General",
        ]
    ]
    assert await tool._auto_select_subagent(Mock(), task, roster) == (expected, None)
    decide.assert_awaited_once()
    assert not stats_path.exists()


@pytest.mark.asyncio
async def test_spawn_falls_back_to_decision_choice_when_router_returns_none(stats_path, monkeypatch):
    monkeypatch.setattr(ASSIGN + ".select_specialist_with_decision_model", AsyncMock(return_value="Raven-Code"))
    monkeypatch.setattr(ASSIGN + ".select_coding_agent", Mock(return_value=None))
    tool = spawn_module.SpawnTool(Mock())
    roster = [AgentMeta(name, "", False, True) for name in ["Raven-Code", "Raven-General"]]
    assert await tool._auto_select_subagent(Mock(), OPS_TASK, roster) == ("Raven-Code", None)


@pytest.mark.asyncio
async def test_spawn_execute_keeps_explicit_agent_and_routes_auto(stats_path, monkeypatch, tmp_path):
    decide = AsyncMock(return_value="Raven-Code")
    monkeypatch.setattr(ASSIGN + ".select_specialist_with_decision_model", decide)
    manager = Mock(workspace=tmp_path)
    manager.list_agents.return_value = [AgentMeta(name, "", False, True) for name in ["DSH", "Raven-Code"]]
    manager.session_dir_for.return_value = tmp_path
    manager.spawn = AsyncMock(return_value="spawned")
    tool = spawn_module.SpawnTool(manager, decision_binding=Mock())
    assert await tool.execute("Deploy", OPS_TASK, node_id="explicit", subagent="Raven-Code") == "spawned"
    decide.assert_awaited_once()
    assert manager.spawn.await_args.kwargs["agent"] == "DSH"
    assert await tool.execute("Deploy", OPS_TASK, node_id="automatic", subagent="auto") == "spawned"
    assert decide.await_count == 2
    assert manager.spawn.await_args.kwargs["agent"] == "DSH"


@pytest.mark.asyncio
async def test_completion_updates_scoreboard_before_delivery_and_only_once(stats_path, monkeypatch, tmp_path):
    manager = manager_module.SubagentManager(Mock(), tmp_path)
    manager.set_submit(Mock())
    inject = Mock(side_effect=[False, True])
    monkeypatch.setattr(manager, "_inject", inject)
    monkeypatch.setattr(manager_module.remote_runs, "annotate", Mock())
    origin = {"agent": "DSH", "session_key": "cli:test", "channel": "cli", "chat_id": "test"}
    args = ("dispatch", "Deploy", OPS_TASK, "Error: HTTP 429", origin, "error")
    assert not await manager._announce_result(*args)
    assert json.loads(stats_path.read_text(encoding="utf-8"))["agents"]["DSH"]["global_quota_failures"] == 1
    assert await manager._announce_result(*args)
    assert json.loads(stats_path.read_text(encoding="utf-8"))["total_dispatches"] == 1


@pytest.mark.asyncio
async def test_completion_announces_even_when_scoreboard_write_fails(stats_path, monkeypatch, tmp_path):
    manager = manager_module.SubagentManager(Mock(), tmp_path)
    manager.set_submit(Mock())
    monkeypatch.setattr(manager, "_inject", Mock(return_value=True))
    monkeypatch.setattr(manager_module, "record_coding_outcome", Mock(side_effect=OSError("disk full")))
    origin = {"agent": "DSH", "session_key": "cli:test", "channel": "cli", "chat_id": "test"}
    assert await manager._announce_result("dispatch", "Deploy", OPS_TASK, "done", origin, "ok") is True
