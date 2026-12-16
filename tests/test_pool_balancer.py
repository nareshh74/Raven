import asyncio
import time
from pathlib import Path

import pytest

from raven.agent.subagent import assignment, pool_balancer as pb
from raven.agent.subagent.pool_balancer import (
    CODING_POOL_DESCRIPTION, CODING_POOL_NAME, CodingPoolBalancer, Outcome, OutcomeKind, classify_outcome,
)

G = {"Raven-Code": "mp", "Claude Code": "gh", "Codex": "gh", "GitHub Copilot": "gd", "DSH": "vp", "Hermes Agent": "gc"}


@pytest.mark.parametrize("data", [
    {"details": {"reason": "model_not_found"}},
    {"details": {"message": "HTTP 400: model is deprecated"}},
    {"error": {"message": "invalid model configuration"}},
])
def test_acp_internal_error_retains_permanent_model_fault(data):
    from raven.acp_client.protocol import AcpRemoteError

    outcome = classify_outcome(AcpRemoteError("session/prompt", -32603, "Internal error", data))
    assert outcome.kind == OutcomeKind.HARNESS_FAULT
    assert outcome.is_auth_fault
    balancer = CodingPoolBalancer()
    lease, _ = balancer.reserve({"Hermes Agent": "hermes"})
    balancer.release(lease, outcome)
    assert balancer.snapshot()["harness_cool"]["Hermes Agent"] - time.time() > 170


def test_five_then_six_fanout_spreads_groups():
    b = CodingPoolBalancer()
    picks = [b.reserve(G)[0].harness for _ in range(6)]
    assert len({G[p] for p in picks[:5]}) == 5
    assert len(set(picks)) == 6


def test_uneven_load_prefers_idle_harness():
    b = CodingPoolBalancer()
    b.reserve_pinned("Claude Code", "gh"); b.reserve_pinned("Claude Code", "gh")
    b.reserve_pinned("DSH", "vp")
    assert b.reserve({"Codex": "gh", "DSH": "vp"})[0].harness == "Codex"


def test_fairness_with_tied_clock_and_persisted_state(monkeypatch, tmp_path):
    from collections import Counter

    monkeypatch.setattr(pb.time, "time_ns", lambda: 100)
    groups = {"Claude Code": "github", "Codex": "github", "Hermes Agent": "github",
              "GitHub Copilot": "copilot", "DSH": "versatile", "Raven-Code": "ghe"}
    path = tmp_path / "state.json"
    b = CodingPoolBalancer(path)
    counts = Counter()
    for i in range(120):
        if i == 60:
            b = CodingPoolBalancer(path)
        lease, _ = b.reserve(groups)
        counts[lease.harness] += 1
        b.release(lease)
    assert counts == {name: 20 for name in groups}
    leases = [b.reserve(groups)[0] for _ in range(6)]
    assert len({lease.harness for lease in leases}) == 6
    assert len({lease.group for lease in leases[:4]}) == 4


def test_pinned_recency_does_not_starve_other_harnesses():
    groups = {"Claude Code": "github", "Codex": "github", "Hermes Agent": "github"}
    b = CodingPoolBalancer()
    picks = []
    for _ in range(30):
        before = b.snapshot()["last_group_ns"].copy()
        pinned, _ = b.reserve_pinned("Claude Code", "github")
        assert b.snapshot()["last_group_ns"] == before
        b.release(pinned)
        lease, _ = b.reserve(groups)
        picks.append(lease.harness)
        b.release(lease)
    assert {"Codex", "Hermes Agent"} <= set(picks)


def test_pinned_takes_lease_and_flags_cooldown():
    b = CodingPoolBalancer()
    lease, _ = b.reserve(G)
    b.release(lease, Outcome(OutcomeKind.GROUP_LIMIT, 100))
    pinned, cooled = b.reserve_pinned(lease.harness, lease.group)
    assert cooled and pinned.harness == lease.harness and b.snapshot()["leases"] == 1


def test_task_fail_no_cooldown_group_limit_floor_and_harness_fault():
    b = CodingPoolBalancer()
    l1, _ = b.reserve(G); b.release(l1, Outcome(OutcomeKind.TASK_FAIL))
    assert not b.snapshot()["group_cool"] and not b.snapshot()["harness_cool"]
    l2, _ = b.reserve(G); b.release(l2, Outcome(OutcomeKind.GROUP_LIMIT, 500))
    assert b.snapshot()["group_cool"][l2.group] - time.time() >= 499
    l3, _ = b.reserve({"X": "x"}); b.release(l3, Outcome(OutcomeKind.HARNESS_FAULT, is_auth_fault=True))
    assert 170 < b.snapshot()["harness_cool"]["X"] - time.time() <= 181
    assert "x" not in b.snapshot()["group_cool"]


def test_panic_fail_open_and_pool_of_one():
    b = CodingPoolBalancer()
    lease, _ = b.reserve({"A": "a"})
    b.release(lease, Outcome(OutcomeKind.GROUP_LIMIT))
    again, panic = b.reserve({"A": "a"})
    assert panic and again.harness == "A"


def test_two_phase_lease_idempotent_release_and_reinsert():
    b = CodingPoolBalancer()
    lease, _ = b.reserve(G, pending_ttl_s=-1)
    assert b.snapshot()["leases"] == 0
    b.activate(lease)
    assert b.snapshot()["active"] == 1
    b.release(lease); b.release(lease)
    assert b.snapshot()["leases"] == 0
    b.activate(lease)
    assert b.snapshot()["leases"] == 0


def test_dynamic_membership_and_removed_harness_release():
    b = CodingPoolBalancer()
    lease, _ = b.reserve({"A": "a"})
    assert b.reserve({"B": "b"})[0].harness == "B"
    b.release(lease)


def test_persistence_and_corrupt_state(tmp_path: Path):
    path = tmp_path / "s.json"
    b = CodingPoolBalancer(path)
    lease, _ = b.reserve({"A": "a"})
    b.release(lease, Outcome(OutcomeKind.GROUP_LIMIT))
    assert "a" in CodingPoolBalancer(path).snapshot()["group_cool"]
    path.write_text("{not json")
    assert CodingPoolBalancer(path).snapshot()["group_cool"] == {}


def test_classify_outcome():
    class E(Exception):
        status_code = 429
        headers = {"Retry-After": "7"}

    assert classify_outcome().kind == OutcomeKind.OK
    out = classify_outcome(E())
    assert out.kind == OutcomeKind.GROUP_LIMIT and out.retry_after_s == 7
    assert classify_outcome(RuntimeError("tests failed: got 429 in output")).kind == OutcomeKind.TASK_FAIL
    assert classify_outcome(RuntimeError("429 tests failed in provider module")).kind == OutcomeKind.TASK_FAIL
    assert classify_outcome(AssertionError("test expected Unauthorized")).kind == OutcomeKind.TASK_FAIL
    assert classify_outcome(ConnectionError()).kind == OutcomeKind.HARNESS_FAULT


def test_acp_infra_errors_are_harness_faults():
    from raven.acp_client.protocol import AcpConnectionError, AcpTimeoutError
    for exc in (AcpConnectionError("spawn failed"), AcpTimeoutError("initialize timed out", method="initialize")):
        out = classify_outcome(exc)
        assert out.kind == OutcomeKind.HARNESS_FAULT and not out.is_auth_fault and out.retry_after_s is None
    assert classify_outcome(RuntimeError("stdout: 429")).kind == OutcomeKind.TASK_FAIL
    assert classify_outcome(ValueError("assertion failed")).kind == OutcomeKind.TASK_FAIL
    for exc in (AcpConnectionError("spawn failed"), AcpTimeoutError("timed out", method="initialize")):
        b = CodingPoolBalancer()
        lease, _ = b.reserve(G)
        b.release(lease, classify_outcome(exc))
        snap = b.snapshot()
        assert 0 < snap["harness_cool"][lease.harness] - time.time() <= 25
        assert not snap["group_cool"]


@pytest.mark.parametrize(("code", "message", "data", "kind", "auth"), [
    (429, "Internal error", None, OutcomeKind.GROUP_LIMIT, False),
    (402, "Payment required", None, OutcomeKind.GROUP_LIMIT, False),
    (401, "Internal error", None, OutcomeKind.HARNESS_FAULT, True),
    (502, "Internal error", None, OutcomeKind.HARNESS_FAULT, False),
    (-32603, "Gateway connection failed", None, OutcomeKind.HARNESS_FAULT, False),
    (-32603, "Internal error", {"details": "not connected to any AI provider"}, OutcomeKind.HARNESS_FAULT, False),
    (-32603, "Internal error", {"message": "unexpected status 401 Unauthorized"}, OutcomeKind.HARNESS_FAULT, True),
    (-32603, "Internal error", {"details": {"code": 429}}, OutcomeKind.GROUP_LIMIT, False),
    (-32603, "Internal error", {"details": {"code": "insufficient_quota"}}, OutcomeKind.GROUP_LIMIT, False),
    (-32000, "Task failed", {"reason": "Provider rate limit reached"}, OutcomeKind.GROUP_LIMIT, False),
    (-32000, "Task failed", {"error_code": "Quota exceeded"}, OutcomeKind.GROUP_LIMIT, False),
    (-32000, "Task failed", {"type": "Invalid API key"}, OutcomeKind.HARNESS_FAULT, True),
    (-32000, "Task failed", {"details": {"status": "billing"}}, OutcomeKind.GROUP_LIMIT, False),
    (-32000, "Task failed", {"code": 502, "message": "quota exceeded"}, OutcomeKind.GROUP_LIMIT, False),
    (-32603, "Provider rate limit reached", None, OutcomeKind.GROUP_LIMIT, False),
    (-32603, "Internal error", {"details": {"code": 504}}, OutcomeKind.HARNESS_FAULT, False),
    (-32000, "Task failed", {"details": "429 tests failed in provider module"}, OutcomeKind.TASK_FAIL, False),
    (-32099, "turn_failed", None, OutcomeKind.HARNESS_FAULT, False),
    ("-32099", "turn_failed", None, OutcomeKind.HARNESS_FAULT, False),
    (-32603, "Internal error", None, OutcomeKind.HARNESS_FAULT, False),
    (-32603, "Internal error", {"details": "502 Bad Gateway"}, OutcomeKind.HARNESS_FAULT, False),
    (-32000, "500 Internal Server Error", None, OutcomeKind.HARNESS_FAULT, False),
    (-32000, "502 Bad Gateway", None, OutcomeKind.HARNESS_FAULT, False),
    (-32000, "503 Service Unavailable", None, OutcomeKind.HARNESS_FAULT, False),
    (-32000, "504 Gateway Timeout", None, OutcomeKind.HARNESS_FAULT, False),
    (-32000, "529 Overloaded", None, OutcomeKind.HARNESS_FAULT, False),
    (-32000, "failure", {"http_status": 529}, OutcomeKind.HARNESS_FAULT, False),
    (-32603, "Internal error", {"details": {"status": 401, "http_status": 429}}, OutcomeKind.GROUP_LIMIT, False),
    (-32603, "Internal error", {"details": {"status": 401, "http_status": 502}}, OutcomeKind.HARNESS_FAULT, True),
    (-32000, "Task failed", {"message": "test expected Unauthorized"}, OutcomeKind.TASK_FAIL, False),
    (-32000, "rate limit tests failed", None, OutcomeKind.TASK_FAIL, False),
    (-32000, "Task failed", {"details": "test expected invalid API key and quota exceeded"}, OutcomeKind.TASK_FAIL, False),
])
def test_acp_remote_error_classification(code, message, data, kind, auth):
    from raven.acp_client.protocol import AcpRemoteError

    try:
        try:
            raise AcpRemoteError("request", code, message, data)
        except AcpRemoteError as exc:
            raise RuntimeError("wrapper") from exc
    except RuntimeError as exc:
        outcome = classify_outcome(exc)
    assert outcome.kind == kind and outcome.is_auth_fault == auth
    b = CodingPoolBalancer()
    lease, _ = b.reserve({"A": "g"})
    b.release(lease, outcome)
    snapshot = b.snapshot()
    assert ("g" in snapshot["group_cool"]) == (kind == OutcomeKind.GROUP_LIMIT)
    assert ("A" in snapshot["harness_cool"]) == (kind == OutcomeKind.HARNESS_FAULT)


@pytest.mark.parametrize("bound", [True, False])
@pytest.mark.parametrize("pool_on", [True, False])
def test_auto_advertised_only_with_decision_binding(pool_on, bound):
    from types import SimpleNamespace

    from raven.agent.subagent.dag_tool import SubAgentDagTool
    from raven.agent.subagent.spawn_tool import SpawnTool

    groups = (lambda names: {name: "g" for name in names}) if pool_on else None
    binding = (lambda: object()) if bound else (lambda: None)
    agents = [SimpleNamespace(name="coder", description="d", stateful=False)]
    spawn_stub = SimpleNamespace(
        _agents=lambda: agents, _workers=lambda: ([], ""), _active_decision_binding=binding,
        _pool_groups=groups, _pool_active=lambda: pool_on)
    dag_stub = SimpleNamespace(
        _worker_table_for=lambda: None, _active_decision_binding=binding, _pool_groups=groups,
        _registry=SimpleNamespace(names=lambda: ["coder"]))
    expected = ["auto", "coder"] if bound else [CODING_POOL_NAME, "coder"] if pool_on else ["coder"]
    for schema in (SpawnTool.parameters.fget(spawn_stub), SubAgentDagTool._node_schema(dag_stub)):
        subagent = schema["properties"]["subagent"]
        assert subagent["enum"] == expected
        assert ("subagent" not in schema["required"]) is bound
        assert ("'auto'" in subagent["description"]) is bound
        assert (f"Pass '{CODING_POOL_NAME}'" in subagent["description"]) is (pool_on and not bound)


def test_description_invariants():
    assert len(CODING_POOL_DESCRIPTION) >= 150 and "workspace" in CODING_POOL_DESCRIPTION
    assert "on this host" not in CODING_POOL_DESCRIPTION


def test_scoreboard_absent():
    assert not (Path(assignment.__file__).parent / "coding_scoreboard.py").exists()


def test_pool_name_reserved():
    from raven.config.schema import SubagentsConfig

    with pytest.raises(ValueError):
        SubagentsConfig(agents=[{"name": "coding pool", "type": "acp", "command": "x"}])


def _run(requested, groups, binding=None):
    return asyncio.run(assignment.assign_specialist(
        binding, kind="spawn", call_id="c", requested=requested, task_text="t",
        names=[*G, assignment.GENERIC_AGENT, "Raven-Research"], groups=groups))


def test_decision_down_fallback_routes_to_general(monkeypatch, tmp_path):
    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    pb.reset_coding_pool_balancer()
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    a = _run("auto", G)
    assert a.target == assignment.GENERIC_AGENT
    target, lease = a.dispatch(G)
    assert target == assignment.GENERIC_AGENT and lease is None
    row = (tmp_path / "u.jsonl").read_text()
    assert '"outcome": "fallback_default"' in row and '"pool": null' in row


@pytest.mark.parametrize("kind", ["spawn", "dag"])
@pytest.mark.parametrize("failure", [None, "invalid", "invalid_output", "timeout", "circuit_open", "exception"])
@pytest.mark.asyncio
async def test_invalid_auto_decision_never_balances_pool(monkeypatch, tmp_path, kind, failure):
    from unittest.mock import Mock

    async def select(binding, task, candidates, info=None):
        if failure == "exception":
            raise RuntimeError("decision failed")
        if failure in {"invalid_output", "timeout", "circuit_open"}:
            info["fallback_reason"] = failure
        return "unknown-agent" if failure == "invalid" else None

    monkeypatch.setattr(assignment, "select_specialist_with_decision_model", select)
    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    balancer = Mock(side_effect=AssertionError("fallback must not balance"))
    monkeypatch.setattr(assignment, "get_coding_pool_balancer", balancer)
    a = await assignment.assign_specialist(
        object(), kind=kind, call_id="c", requested="auto", task_text="review code",
        names=[*G, assignment.GENERIC_AGENT], groups=G,
    )
    assert a.target == assignment.GENERIC_AGENT
    assert a.row["outcome"] == "fallback_default"
    assert a.dispatch(G) == (assignment.GENERIC_AGENT, None)


@pytest.mark.parametrize("chosen", [CODING_POOL_NAME, *G])
@pytest.mark.asyncio
async def test_auto_coding_decision_balances_pool(monkeypatch, tmp_path, chosen):
    async def select(binding, task, candidates, info=None):
        return chosen

    monkeypatch.setattr(assignment, "select_specialist_with_decision_model", select)
    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()
    a = await assignment.assign_specialist(
        object(), kind="spawn", call_id="c", requested="auto", task_text="fix code",
        names=[*G, assignment.GENERIC_AGENT], groups=G,
    )
    assert a.target == CODING_POOL_NAME
    target, lease = a.dispatch(G)
    assert target in G and lease is not None
    assert '"selection_mode": "pool_auto"' in (tmp_path / "u.jsonl").read_text()


@pytest.mark.parametrize("kind", ["spawn", "dag"])
@pytest.mark.parametrize("chosen", [
    "Raven-CodeReviewer", "Raven-CodeTester", "Raven-Trader", "Raven-Research", "Raven-Marketer",
])
@pytest.mark.asyncio
async def test_auto_domain_decision_bypasses_pool(monkeypatch, tmp_path, kind, chosen):
    from unittest.mock import Mock

    async def select(binding, task, candidates, info=None):
        return chosen

    monkeypatch.setattr(assignment, "select_specialist_with_decision_model", select)
    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    monkeypatch.setattr(assignment, "get_coding_pool_balancer",
                        Mock(side_effect=AssertionError("domain tasks must not balance")))
    a = await assignment.assign_specialist(
        object(), kind=kind, call_id="c", requested="auto", task_text="domain task",
        names=[*G, assignment.GENERIC_AGENT, chosen], groups=G,
    )
    assert a.target == chosen
    assert a.dispatch(G) == (chosen, None)


def test_explicit_coding_pool_still_balances(monkeypatch, tmp_path):
    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()
    a = _run(CODING_POOL_NAME, G)
    assert a.target == CODING_POOL_NAME
    target, lease = a.dispatch(G)
    assert target in G and lease is not None


def test_explicit_bypasses_selection_but_takes_lease(monkeypatch, tmp_path):
    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()
    a = _run("Codex", G)
    target, lease = a.dispatch(G)
    assert target == "Codex" and lease is not None and lease.group == "gh"


def test_presets_declare_owns():
    from raven.agent.subagent import acp_registry_presets as acp, presets

    for table, keys in ((presets, ("claude_code", "codex", "hermes", "dsh")), (acp, ("github_copilot",))):
        d = getattr(table, "THIRD_PARTY_SUBAGENT_PRESETS", None) or table.ACP_REGISTRY_PRESETS
        for k in keys:
            desc = d[k]["description"]
            assert "owns" in d[k] and len(desc) >= 150 and "workspace" in desc and "on this host" not in desc
            assert "own code changes" in desc
            assert "Not for standalone code review (use Raven-CodeReviewer)" in desc
            assert "standalone test/verification runs (use Raven-CodeTester)" in desc
            assert "non-coding domain tasks" in desc


def test_classify_canonical_llm_error_categories():
    assert classify_outcome("Error calling LLM (billing@omni): quota exceeded").kind == OutcomeKind.GROUP_LIMIT
    assert classify_outcome("Error calling LLM (rate_limit): slow down").kind == OutcomeKind.GROUP_LIMIT
    assert classify_outcome("Error calling LLM (auth): bad key").is_auth_fault is True
    assert classify_outcome("Error calling LLM (server): 502").kind == OutcomeKind.HARNESS_FAULT
    assert classify_outcome("Error calling LLM (first_byte_timeout): timeout").kind == OutcomeKind.HARNESS_FAULT
    assert classify_outcome("Error calling LLM (invalid_request): bad arg").kind == OutcomeKind.TASK_FAIL


@pytest.mark.asyncio
async def test_stage1_collapses_pool_members_into_one_described_candidate(monkeypatch, tmp_path):

    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()

    captured = {}

    async def fake_select(binding, task, candidates, info=None):
        captured.update(task=task, candidates=candidates)
        return CODING_POOL_NAME

    monkeypatch.setattr(assignment, "select_specialist_with_decision_model", fake_select)
    descriptions = {"Claude Code": "claude desc", "Codex": "codex desc", "Raven-Research": "research desc"}
    a = await assignment.assign_specialist(
        object(), kind="spawn", call_id="c1", requested="auto", task_text="fix bug",
        names=list(descriptions),
        groups={"Claude Code": "gh", "Codex": "gh"},
        descriptions=descriptions,
    )
    assert captured["task"] == "fix bug"
    assert captured["candidates"] == [("Raven-Research", "research desc"), (CODING_POOL_NAME, CODING_POOL_DESCRIPTION)]
    assert a.target == CODING_POOL_NAME


@pytest.mark.asyncio
async def test_dag_runner_per_node_leases_and_lazy_dependent_reservation(monkeypatch, tmp_path):
    from raven.agent.subagent.dag_graph import parse_dag_spec
    from raven.agent.subagent.dag_runner import run_dag
    from raven.agent.subagent.prompt_backend import LocalFileBackend

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()
    balancer = pb.get_coding_pool_balancer()

    lease_a, _ = balancer.reserve({"Claude Code": "gh", "DSH": "vp"})
    assert lease_a.harness == "Claude Code"
    assert balancer.snapshot()["pending"] == 1

    observed: dict[str, dict] = {}

    class _Backend:
        def __init__(self, name: str, fail_with: Exception | None = None):
            self.name = name
            self.fail_with = fail_with

        async def run(self, prompt: str, *, task_id: str, **kwargs):
            observed[task_id] = {"agent": self.name, **balancer.snapshot()}
            if self.fail_with is not None:
                raise self.fail_with
            return f"ok from {self.name}"

    backends = {
        "Claude Code": _Backend("Claude Code"),
        "DSH": _Backend("DSH"),
    }

    async def pool_acquire(node, agent_backend):
        lease, _ = balancer.reserve({"Claude Code": "gh", "DSH": "vp"})
        return node.model_copy(update={"subagent": lease.harness}), backends[lease.harness], lease

    spec = parse_dag_spec({
        "task_summary": "test leases",
        "nodes": [
            {"id": "a", "subagent": "Claude Code", "node_summary": "step a", "prompt_template": "step a"},
            {"id": "b", "subagent": "Claude Code", "node_summary": "step b", "depends_on": ["a"], "prompt_template": "step b"},
        ],
    })
    res = await run_dag(
        spec,
        resolve=lambda n: backends[n.subagent],
        backend=LocalFileBackend(),
        workdir=str(tmp_path),
        run_root=str(tmp_path / "run"),
        nodes_root=str(tmp_path / "nodes"),
        history_root=str(tmp_path / "subagents"),
        pool_leases={"a": lease_a},
        pool_acquire=pool_acquire,
    )
    assert res.summary["completed"] == 2
    assert observed["a"]["active"] == 1 and observed["a"]["pending"] == 0
    assert observed["b"]["active"] == 1 and observed["b"]["agent"] == "DSH"
    assert balancer.snapshot()["leases"] == 0


@pytest.mark.asyncio
async def test_dag_runner_429_cools_group_and_skips_dependent_without_lease_leak(monkeypatch, tmp_path):
    from raven.agent.subagent.dag_graph import parse_dag_spec
    from raven.agent.subagent.dag_runner import run_dag
    from raven.agent.subagent.prompt_backend import LocalFileBackend

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()
    balancer = pb.get_coding_pool_balancer()

    class _RateLimit(Exception):
        status_code = 429
        headers = {"Retry-After": "60"}

    lease_a, _ = balancer.reserve({"Claude Code": "gh"})
    acquired_b = False

    class _FailBackend:
        async def run(self, prompt: str, **kwargs):
            raise _RateLimit("too many requests")

    async def pool_acquire(node, agent_backend):
        nonlocal acquired_b
        acquired_b = True
        return node, agent_backend, None

    spec = parse_dag_spec({
        "task_summary": "test 429",
        "nodes": [
            {"id": "a", "subagent": "Claude Code", "node_summary": "step a", "prompt_template": "step a"},
            {"id": "b", "subagent": "Claude Code", "node_summary": "step b", "depends_on": ["a"], "prompt_template": "step b"},
        ],
    })
    res = await run_dag(
        spec,
        resolve=lambda n: _FailBackend(),
        backend=LocalFileBackend(),
        workdir=str(tmp_path),
        run_root=str(tmp_path / "run"),
        nodes_root=str(tmp_path / "nodes"),
        history_root=str(tmp_path / "subagents"),
        pool_leases={"a": lease_a},
        pool_acquire=pool_acquire,
    )
    assert res.summary["failed"] == 1 and res.summary["skipped"] == 1
    assert not acquired_b
    snap = balancer.snapshot()
    assert snap["leases"] == 0
    assert "gh" in snap["group_cool"] and snap["group_cool"]["gh"] - time.time() >= 59


@pytest.mark.asyncio
async def test_dag_resolver_abort_cancels_siblings_and_leaks_zero_leases(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from raven.agent.subagent.dag_tool import SubAgentDagTool, _DagLeaseBox

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()
    cancelled = asyncio.Event()

    async def fake_select(binding, task, candidates, info=None, **_):
        if "boom" in task:
            raise asyncio.CancelledError()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(assignment, "select_specialist_with_decision_model", fake_select)
    dag = SimpleNamespace(
        _active_decision_binding=lambda: object(),
        _registry=SimpleNamespace(names=lambda: ["Claude Code", "DSH"], descriptions=lambda: {}),
        _pinned_node_agent=lambda conv, inst: None,
        _pool_groups=lambda names: {"Claude Code": "gh", "DSH": "vp"},
    )
    box = _DagLeaseBox()
    nodes = [
        {"id": "a", "subagent": "auto", "prompt_template": "boom"},
        {"id": "b", "subagent": "auto", "prompt_template": "slow"},
    ]
    with pytest.raises(asyncio.CancelledError):
        await SubAgentDagTool._resolve_auto_subagents(dag, nodes, lease_box=box)
    assert cancelled.is_set()
    assert not box.all_leases
    assert pb.get_coding_pool_balancer().snapshot()["leases"] == 0


@pytest.mark.parametrize("binding", [None, object()])
def test_tool_schemas_include_coding_pool_guidance(binding):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from raven.agent.subagent.backends import AgentMeta
    from raven.agent.subagent.dag_tool import SubAgentDagTool
    from raven.agent.subagent.pool_balancer import CODING_POOL_GUIDANCE
    from raven.agent.subagent.spawn_tool import SpawnTool

    mgr = Mock()
    names = ["Claude Code", "Raven-Research"]
    groups = {"Claude Code": "claude"}
    mgr.list_agents.return_value = [AgentMeta(name, "d", True, True) for name in names]
    spawn = SpawnTool(mgr, decision_binding=lambda: binding, pool_groups=lambda _: groups)

    dag = SubAgentDagTool.__new__(SubAgentDagTool)
    dag._worker_table_for = lambda: None
    dag._registry = SimpleNamespace(names=lambda: names)
    dag._active_decision_binding = lambda: binding
    dag._pool_groups = lambda _: groups
    for schema in (spawn.parameters, dag._node_schema()):
        subagent = schema["properties"]["subagent"]
        if binding is not None:
            assert subagent["enum"] == ["auto", *names]
            assert CODING_POOL_GUIDANCE in subagent["description"]
        else:
            assert subagent["enum"] == [CODING_POOL_NAME, *names]
            assert "Pass 'auto'" not in subagent["description"]
            assert f"Pass '{CODING_POOL_NAME}'" in subagent["description"]
            assert "owning specialist" in subagent["description"]


@pytest.mark.asyncio
async def test_dag_resolve_defers_dependent_node_leases_and_cancels_cleanly(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from raven.agent.subagent.dag_graph import parse_dag_spec
    from raven.agent.subagent.dag_runner import run_dag
    from raven.agent.subagent.dag_tool import SubAgentDagTool, _DagLeaseBox
    from raven.agent.subagent.prompt_backend import LocalFileBackend

    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    pb.reset_coding_pool_balancer()

    async def fake_select(binding, task, candidates, info=None, **_):
        return CODING_POOL_NAME

    monkeypatch.setattr(assignment, "select_specialist_with_decision_model", fake_select)
    dag = SimpleNamespace(
        _active_decision_binding=lambda: object(),
        _registry=SimpleNamespace(names=lambda: ["Claude Code", "DSH"], descriptions=lambda: {}),
        _pinned_node_agent=lambda conv, inst: None,
        _pool_groups=lambda names: {"Claude Code": "gh", "DSH": "vp"},
    )
    box = _DagLeaseBox()
    nodes = [
        {"id": "root", "subagent": "auto", "node_summary": "first", "prompt_template": "first"},
        {"id": "child", "subagent": "auto", "node_summary": "second", "depends_on": ["root"], "prompt_template": "second"},
    ]
    resolved = await SubAgentDagTool._resolve_auto_subagents(dag, nodes, lease_box=box)
    assert len(box.all_leases) == 1 and "root" in box.node_leases and "child" not in box.node_leases
    assert "child" in box.deferred
    assert pb.get_coding_pool_balancer().snapshot()["pending"] == 1

    cancel = asyncio.Event()
    cancel.set()

    class _NoopBackend:
        async def run(self, prompt: str, **kwargs):
            return "ok"

    spec = parse_dag_spec({"task_summary": "cancelled", "nodes": resolved})
    await run_dag(
        spec,
        resolve=lambda n: _NoopBackend(),
        backend=LocalFileBackend(),
        workdir=str(tmp_path),
        run_root=str(tmp_path / "run"),
        nodes_root=str(tmp_path / "nodes"),
        history_root=str(tmp_path / "subagents"),
        cancel=cancel,
        pool_leases=box.node_leases,
    )
    assert pb.get_coding_pool_balancer().snapshot()["leases"] == 0


def test_live_coding_pool_hot_reload(tmp_path):
    import json
    from raven.config.live import LiveConfig, coding_pool_groups

    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({
        "subagents": {
            "codingPool": {
                "enabled": True,
                "members": ["Claude Code", "Codex", "DSH"],
                "providerGroups": {"Claude Code": "gh", "Codex": "gh", "DSH": "vp"},
                "exclude": ["Codex"],
            }
        }
    }), encoding="utf-8")
    live = LiveConfig(cfg)
    assert coding_pool_groups(live, ["Claude Code", "Codex", "DSH"]) == {"Claude Code": "gh", "DSH": "vp"}
    cfg.write_text(json.dumps({
        "subagents": {
            "codingPool": {
                "enabled": True,
                "members": ["Claude Code", "Codex", "DSH"],
                "providerGroups": {"Claude Code": "gh", "Codex": "gh"},
                "exclude": [],
            }
        }
    }), encoding="utf-8")
    assert coding_pool_groups(live, ["Claude Code", "Codex", "DSH"]) == {
        "Claude Code": "gh", "Codex": "gh", "DSH": "DSH",
    }


def test_classify_infra_errors_vs_task_failures():
    import subprocess

    assert classify_outcome(OSError("spawn failed")).kind == OutcomeKind.HARNESS_FAULT
    assert classify_outcome(subprocess.SubprocessError("x")).kind == OutcomeKind.HARNESS_FAULT
    assert classify_outcome(RuntimeError("model said 429 in stdout")).kind == OutcomeKind.TASK_FAIL
    assert classify_outcome("stdout contains 429").kind == OutcomeKind.TASK_FAIL


def test_binding_none_without_general_does_not_route_to_pool():
    a = asyncio.run(assignment.assign_specialist(
        None, kind="spawn", call_id="c", requested="auto", task_text="t",
        names=["Codex", "DSH"], groups={"Codex": "a", "DSH": "b"},
    ))
    assert a.target is None
    assert a.row["outcome"] == "fallback_default"


def test_pool_acquire_releases_lease_on_cancel_and_rebuild_none(monkeypatch):
    from types import SimpleNamespace

    from raven.agent.subagent.dag_tool import SubAgentDagTool

    bal = CodingPoolBalancer()
    monkeypatch.setattr("raven.agent.subagent.dag_tool.get_coding_pool_balancer", lambda: bal)
    groups = {"Codex": "a", "DSH": "b"}
    asg = assignment.Assignment(CODING_POOL_NAME, {"outcome": "routed", "decision_pick": None, "kind": "dag_node",
        "call_id": "n", "caller_requested_agent": "auto", "decision_model": None, "fallback_reason": None,
        "confidence": None, "latency_ms": 0, "flag": "none"})
    node = SimpleNamespace(id="n", subagent="Codex", instance=None,
                           model_copy=lambda update: SimpleNamespace(**{**vars(node), **update}))
    tool = SimpleNamespace(_pool_groups=lambda names: groups,
                           _registry=SimpleNamespace(names=lambda: list(groups), backend=lambda n: None))

    class Boom:
        async def build(self, n):
            raise asyncio.CancelledError

    for admission in (None, Boom()):
        deferred = {"n": asg}
        acquire = SubAgentDagTool._make_pool_acquire(tool, deferred, admission, frozenset())
        try:
            n2, _, lease = asyncio.run(acquire(node, object()))
            assert n2.subagent == "Codex" and lease.harness == "Codex"
            bal.release(lease)
        except asyncio.CancelledError:
            pass
        assert bal.snapshot()["leases"] == 0


def _spawn_tool(tmp_path, monkeypatch, groups, spawn_impl):
    from unittest.mock import AsyncMock, Mock
    from raven.agent.subagent.backends import AgentMeta
    from raven.agent.subagent.spawn_tool import SpawnTool

    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    pb.reset_coding_pool_balancer()
    mgr = Mock()
    mgr.list_agents.return_value = [AgentMeta(n, "d", True, True) for n in groups]
    mgr.list_agents.return_value.append(AgentMeta(assignment.GENERIC_AGENT, "general", False, False))
    mgr.session_dir_for.return_value = tmp_path / "sess"
    mgr.workspace = tmp_path
    mgr.spawn = AsyncMock(side_effect=spawn_impl)
    return SpawnTool(mgr, decision_binding=lambda: None, pool_groups=lambda names: dict(groups)), mgr


@pytest.mark.asyncio
async def test_spawn_binding_none_pool_active_pinned_and_auto(tmp_path, monkeypatch):
    from raven.agent.subagent.spawn_tool import _LEASE_BOX

    seen = []

    async def spawn(**kw):
        seen.append((kw["agent"], kw.get("pool_lease"), list(_LEASE_BOX.get())))
        return "started"

    tool, _ = _spawn_tool(tmp_path, monkeypatch, G, spawn)
    await tool.execute(subagent="Codex", prompt_template="x", task_summary="s", node_id="n1")
    agent, lease, box = seen[-1]
    assert agent == "Codex" and lease is not None and lease.harness == "Codex" and box == []
    result = await tool.execute(subagent="auto", prompt_template="x", task_summary="s", node_id="n2")
    assert result == "started"
    assert len(seen) == 2
    agent, lease, _ = seen[-1]
    assert agent == assignment.GENERIC_AGENT and lease is None


@pytest.mark.asyncio
async def test_spawn_lease_handoff_not_released_by_execute(tmp_path, monkeypatch):
    async def spawn(**kw):
        raise RuntimeError("post-handoff failure")

    tool, _ = _spawn_tool(tmp_path, monkeypatch, G, spawn)
    with pytest.raises(RuntimeError):
        await tool.execute(subagent="Codex", prompt_template="x", task_summary="s", node_id="n1")
    # manager.spawn owns the lease once called; execute()'s finally must not release it.
    assert pb.get_coding_pool_balancer().snapshot()["leases"] == 1


@pytest.mark.asyncio
async def test_dag_resolve_binding_none_pool_active(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from raven.agent.subagent.dag_tool import SubAgentDagTool, _DagLeaseBox

    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    pb.reset_coding_pool_balancer()
    groups = {"Codex": "a", "DSH": "b"}

    def mk(g):
        return SimpleNamespace(
            _active_decision_binding=lambda: None,
            _registry=SimpleNamespace(names=lambda: [*groups, assignment.GENERIC_AGENT], descriptions=lambda: {}),
            _pinned_node_agent=lambda c, i: None,
            _pool_groups=lambda names: g,
        )

    nodes = [{"id": "p", "subagent": "Codex", "prompt_template": "x"},
             {"id": "q", "subagent": "auto", "prompt_template": "x"}]
    box = _DagLeaseBox()
    out = await SubAgentDagTool._resolve_auto_subagents(mk(groups), nodes, lease_box=box)
    assert out[0]["subagent"] == "Codex" and out[1]["subagent"] == assignment.GENERIC_AGENT
    assert set(box.node_leases) == {"p"}
    assert box.node_leases["p"].harness == "Codex"
    # No pool, no binding: untouched.
    assert await SubAgentDagTool._resolve_auto_subagents(mk({}), nodes) is nodes


@pytest.mark.asyncio
async def test_dag_runner_releases_lease_when_cancelled_before_attempt(tmp_path, monkeypatch):
    from raven.agent.subagent.dag_graph import parse_dag_spec
    from raven.agent.subagent.dag_runner import run_dag
    from raven.agent.subagent.prompt_backend import LocalFileBackend

    bal = pb.reset_coding_pool_balancer() or pb.get_coding_pool_balancer()
    lease, _ = bal.reserve_pinned("Codex", "a")
    monkeypatch.setattr(type(bal), "activate", lambda self, l: (_ for _ in ()).throw(asyncio.CancelledError()))
    spec = parse_dag_spec({"task_summary": "t", "nodes": [
        {"id": "n", "subagent": "Codex", "node_summary": "s", "prompt_template": "x"}]})

    class _B:
        async def run(self, prompt, **kw):
            return "ok"

    try:
        await run_dag(spec, resolve=lambda n: _B(), backend=LocalFileBackend(), workdir=str(tmp_path),
                      run_root=str(tmp_path / "r"), nodes_root=str(tmp_path / "n"),
                      history_root=str(tmp_path / "h"), cancel=asyncio.Event(), pool_leases={"n": lease})
    except asyncio.CancelledError:
        pass
    assert bal.snapshot()["leases"] == 0


def test_pool_acquire_empty_groups_keeps_actual_subagent(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from raven.agent.subagent.dag_tool import SubAgentDagTool

    monkeypatch.setattr(assignment, "_telemetry_path", lambda: tmp_path / "u.jsonl")
    bal = pb.reset_coding_pool_balancer() or pb.get_coding_pool_balancer()
    rows = []
    monkeypatch.setattr(assignment, "record_assignment", rows.append)
    asg = assignment.Assignment(CODING_POOL_NAME, {"outcome": "routed", "decision_pick": None, "kind": "dag_node",
        "call_id": "n", "caller_requested_agent": "auto"})
    node = SimpleNamespace(id="n", subagent="Codex", instance=None)
    tool = SimpleNamespace(_pool_groups=lambda names: {}, _registry=SimpleNamespace(names=lambda: ["Codex"]))
    acquire = SubAgentDagTool._make_pool_acquire(tool, {"n": asg}, None, frozenset())
    n2, _, lease = asyncio.run(acquire(node, object()))
    assert n2.subagent == "Codex" and lease is None and bal.snapshot()["leases"] == 0
    assert all(r.get("final_agent") != CODING_POOL_NAME for r in rows)
