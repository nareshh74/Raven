"""Parent-wake recovery of in-flight spawns / DAG nodes after a gateway restart."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from raven.agent.subagent.dag_store import DagRunStore, record_node_outcome
from raven.agent.subagent.history import nodes_root, session_history_root
from raven.agent.subagent.prompt_backend import LocalFileBackend
from raven.agent.subagent.run_ending import RESTART_CANCEL, classify_ending
from raven.gateway.session_resume import ActiveTurnStore
from raven.session.manager import SessionManager
from raven.spine import Origin
from raven.spine.events import Usage
from raven.spine.runner import TurnOutcome

KEY = "tui:c"


class _Subagents:
    def __init__(self, manager):
        self._m = manager

    def session_dir_for(self, key):
        return self._m.session_dir(key)

    def has_active(self, key):
        return False


def _setup(tmp_path, nodes, *, mode="balanced"):
    manager = SessionManager(tmp_path / "workspace")
    session = manager.get_or_create(KEY)
    session.record({"role": "user", "content": "go"})
    session.record({"role": "assistant", "content": "ok"})
    manager.save(session)
    agent = SimpleNamespace(
        sessions=manager, subagents=_Subagents(manager), _live_config=SimpleNamespace(get=lambda k: mode),
        loop=None,
    )
    root = session_history_root(manager.session_dir(KEY))
    out = nodes_root(manager.session_dir(KEY))
    out.mkdir(parents=True)
    (root / "nodes.json").write_text(json.dumps({"nodes": nodes, "runs": []}), encoding="utf-8")
    store = ActiveTurnStore(tmp_path / "active_turns", activation_token="t", is_owner=lambda: True)
    store.root.mkdir(parents=True)
    return store, agent, root, out


def _now_ms(ago=0):
    return int((time.time() - ago) * 1000)


async def _run(store, agent, **kw):
    sent = []
    await store.recover(agent, sent.append, is_lane_busy=lambda k: False, epoch=1, **kw)
    return sent


@pytest.fixture(autouse=True)
def _no_live(monkeypatch):
    monkeypatch.setattr("raven.agent.subagent.dag_live.live_run_ids", lambda loop: set())


@pytest.mark.asyncio
@pytest.mark.parametrize("has_manifest", [True, False])
async def test_hard_kill_reconciles_all_three_dag_buckets(tmp_path, has_manifest):
    nodes = {
        "a": {"kind": "dag", "run_id": "r", "status": "running", "started_at_ms": _now_ms(5)},
        "b": {"kind": "dag", "run_id": "r", "status": "running", "started_at_ms": _now_ms(5)},
        "c": {"kind": "dag", "run_id": "r", "status": "running", "started_at_ms": _now_ms(5)},
        "d": {"kind": "dag", "run_id": "r", "status": "completed", "started_at_ms": _now_ms(5)},
    }
    store, agent, root, out = _setup(tmp_path, nodes)
    (out / "a.out.md").write_text("done", encoding="utf-8")
    (out / "b.prompt.md").write_text("build", encoding="utf-8")
    dag = DagRunStore(LocalFileBackend(), str(root / "mas_dag"), "r", str(out), str(root))
    graph = [{"id": "b", "subagent": "coder", "node_summary": "build"}]
    if not has_manifest:
        graph.append({"id": "c", "subagent": "reviewer", "depends_on": ["b"]})
    await dag.init(json.dumps({"nodes": graph}))
    if has_manifest:
        await dag.write_manifest({"a": {"status": "completed"}, "b": {"status": "running"},
                                  "c": {"status": "pending"}, "d": {"status": "completed"}})
    sent = await _run(store, agent)
    assert len(sent) == 1 and sent[0].origin is Origin.SUBAGENT
    lines = sent[0].text.splitlines()
    interrupted = lines.index("Interrupted:")
    completed = lines.index("Completed before the restart:")
    pending = lines.index("Never dispatched (pending downstream): c")
    assert lines[interrupted + 1:completed] == ["- b: agent=coder handle=- cwd=- task=build"]
    assert lines[completed + 1:pending] == [f"- a: {out / 'a.out.md'}", "- d"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ack_before_restart", [True, False])
async def test_child_wake_retries_before_consume_and_never_after(tmp_path, ack_before_restart):
    nodes = {"b": {"kind": "spawn", "status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, _ = _setup(tmp_path, nodes)

    def receipt():
        return json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]["resume"]

    assert len(await _run(store, agent)) == 1
    assert receipt()["done"] is False
    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    sent = []
    completion = asyncio.get_running_loop().create_future()

    def submit(request):
        sent.append(request)
        return completion

    await reboot.recover(agent, submit, is_lane_busy=lambda key: False, epoch=2)
    assert len(sent) == 1 and receipt()["attempts"] == 2 and receipt()["done"] is False
    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    agent.sessions.save(session)
    if ack_before_restart:
        completion.set_result(TurnOutcome(usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                                          explicit_reply=False))
        await asyncio.gather(*reboot.acks)
        assert receipt()["done"] is True
    else:
        assert receipt()["done"] is False
        completion.cancel()
        await asyncio.gather(*reboot.acks, return_exceptions=True)

    for token in ("boot-3", "boot-4"):
        restarted = ActiveTurnStore(store.root, activation_token=token, is_owner=lambda: True)
        assert await _run(restarted, agent) == []
        assert receipt()["done"] is True and receipt()["attempts"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("record_in_memory", [True, False])
async def test_child_completion_without_persisted_parent_message_retries(tmp_path, record_in_memory):
    nodes = {"b": {"kind": "spawn", "status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, _ = _setup(tmp_path, nodes)
    sent = []
    completion = asyncio.get_running_loop().create_future()

    def submit(request):
        sent.append(request)
        return completion

    await store.recover(agent, submit, is_lane_busy=lambda key: False, epoch=1)
    assert len(sent) == 1
    if record_in_memory:
        agent.sessions.get_or_create(KEY).record(
            {"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    completion.set_result(TurnOutcome(usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                                      explicit_reply=False))
    await asyncio.gather(*store.acks)
    receipt = json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]["resume"]
    assert receipt["done"] is False
    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    agent.sessions = SessionManager(agent.sessions.workspace)
    resent = await _run(reboot, agent)
    assert len(resent) == 1 and resent[0].text == sent[0].text
    receipt = json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]["resume"]
    assert receipt["done"] is False and receipt["attempts"] == 2


@pytest.mark.asyncio
async def test_graceful_restart_cancel_wakes_but_user_cancel_does_not(tmp_path):
    nodes = {
        "r1": {"status": "cancelled", "ending": {"kind": "cancelled", "cause": "gateway_restart"},
               "started_at_ms": _now_ms(5)},
        "u1": {"status": "cancelled", "ending": {"kind": "cancelled", "cause": "CancelledError"},
               "started_at_ms": _now_ms(5)},
    }
    store, agent, *_ = _setup(tmp_path, nodes)
    sent = await _run(store, agent)
    assert len(sent) == 1 and "r1" in sent[0].text and "u1" not in sent[0].text


@pytest.mark.asyncio
async def test_only_user_cancelled_means_no_wake(tmp_path):
    nodes = {"u1": {"status": "cancelled", "ending": {"kind": "cancelled", "cause": "CancelledError"}}}
    store, agent, *_ = _setup(tmp_path, nodes)
    assert await _run(store, agent) == []


@pytest.mark.asyncio
async def test_stale_ttl_is_skipped(tmp_path):
    nodes = {"b": {"status": "running", "started_at_ms": _now_ms(7 * 3600)}}
    store, agent, *_ = _setup(tmp_path, nodes)
    assert await _run(store, agent) == []


@pytest.mark.asyncio
async def test_manual_autonomy_blocks_wake(tmp_path):
    nodes = {"b": {"status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, *_ = _setup(tmp_path, nodes, mode="manual")
    assert await _run(store, agent) == []


@pytest.mark.asyncio
async def test_quarantine_after_three_attempts(tmp_path):
    nodes = {"b": {"status": "running", "started_at_ms": _now_ms(5),
                   "resume": {"attempts": 3, "done": False}}}
    store, agent, root, _ = _setup(tmp_path, nodes)
    assert await _run(store, agent) == []
    assert json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]["resume"]["quarantined"]


@pytest.mark.asyncio
async def test_rate_cap_defers_without_claiming(tmp_path):
    nodes = {"b": {"status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, _ = _setup(tmp_path, nodes)
    (store.root / "starts.rate").write_text(json.dumps([time.time()] * 10), encoding="utf-8")
    store.reserve_start = lambda: (0.01, None)  # cap hit; retry window tiny
    sent = []
    await store.recover_children(agent, sent.append, is_lane_busy=lambda k: False, epoch=1, deferred={})
    assert sent == []
    assert "resume" not in json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]


@pytest.mark.asyncio
async def test_revoked_store_never_wakes_or_writes(tmp_path):
    nodes = {"b": {"status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, _ = _setup(tmp_path, nodes)
    before = (root / "nodes.json").read_text(encoding="utf-8")
    store.revoked = True
    assert await _run(store, agent) == []
    assert (root / "nodes.json").read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_live_turn_defers_wake(tmp_path):
    nodes = {"b": {"status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, _ = _setup(tmp_path, nodes)
    sent = []
    await store.recover(agent, sent.append, is_lane_busy=lambda k: True, epoch=1)
    assert sent == []
    assert "resume" not in json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]


def test_restart_cancel_ending_is_structural():
    assert classify_ending(asyncio.CancelledError(RESTART_CANCEL)).cause == RESTART_CANCEL
    assert classify_ending(asyncio.CancelledError()).cause == "CancelledError"


@pytest.mark.asyncio
async def test_node_outcome_keeps_claim_fields_and_ending(tmp_path):
    root = str(tmp_path)
    (tmp_path / "nodes.json").write_text(
        json.dumps({"nodes": {"n": {"kind": "spawn", "status": "running"}}, "runs": []}), encoding="utf-8")
    await record_node_outcome(LocalFileBackend(), root, "n", status="cancelled", has_output=False,
                              ended_at_ms=1, ending={"kind": "cancelled", "cause": RESTART_CANCEL})
    entry = json.loads((tmp_path / "nodes.json").read_text(encoding="utf-8"))["nodes"]["n"]
    assert entry["kind"] == "spawn" and entry["ending"]["cause"] == RESTART_CANCEL
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.asyncio
async def test_cancel_all_restart_marks_ending(tmp_path):
    from raven.agent.subagent.manager import SubagentManager

    mgr = SubagentManager.__new__(SubagentManager)
    mgr._running_tasks, mgr._cancel_reasons, mgr._restart_cancel = {}, {}, False
    mgr._dispatch_closed = False

    async def blocker():
        await asyncio.sleep(30)

    task = asyncio.create_task(blocker())
    mgr._running_tasks["t"] = task
    seen = []

    async def fake_finish(tid, reason):
        seen.append(tid)

    mgr._unprompted_trailing, mgr._unprompted_held, mgr._record_tasks = {}, {}, set()
    mgr._finish_unstarted = fake_finish
    await mgr.cancel_all(reason="x", restart=True)
    assert mgr._restart_cancel is True and task.cancelled()
    await mgr.cancel_all(reason="again")  # a repeat disposal never downgrades
    assert mgr._restart_cancel is True
