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
    monkeypatch.setattr("raven.acp_client.remote_runs.pending", lambda: [])


@pytest.mark.asyncio
@pytest.mark.parametrize("has_manifest", [True, False])
async def test_hard_kill_reconciles_all_three_dag_buckets(tmp_path, has_manifest):
    nodes = {
        "a": {"kind": "dag", "run_id": "r", "status": "completed", "started_at_ms": _now_ms(5)},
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
    session.record({"role": "assistant", "content": "Recovered the interrupted child."})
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
@pytest.mark.parametrize("reply", ["missing", "later", "completed"])
async def test_saved_inbound_wake_requires_its_own_reply(tmp_path, reply):
    nodes = {"b": {"kind": "spawn", "status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, _ = _setup(tmp_path, nodes)
    store.write({"session_key": KEY, "turn_id": "parent", "started_at": time.time(),
                 "surface": "tui", "activation_token": "t", "tool_dispatched": False,
                 "attempts": 0, "state": "running", "park_reason": None,
                 "owner_pid": 0, "owner_epoch": 1})
    sent = await _run(store, agent)
    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    if reply == "later":
        session.record({"role": "user", "content": "An unrelated later question."})
        session.record({"role": "assistant", "content": "An unrelated answer."})
    elif reply == "completed":
        session.record({"role": "assistant", "content": "Recovered the interrupted child."})
    agent.sessions.save(session)

    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    resent = await _run(reboot, agent)
    receipt = json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]["resume"]
    if reply == "completed":
        assert resent == [] and receipt["done"] is True
        assert reboot._read(KEY) is None
        return
    assert len(resent) == 1 and resent[0].origin is Origin.SUBAGENT
    assert receipt["done"] is False and receipt["attempts"] == 2
    assert reboot._read(KEY) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["running", "cancelled"])
async def test_partial_dag_output_never_completes_a_running_claim(tmp_path, status):
    nodes = {"b": {"kind": "dag", "run_id": "r", "status": status, "started_at_ms": _now_ms(5),
                   "ending": {"kind": "cancelled", "cause": "gateway_restart"}}}
    store, agent, root, out = _setup(tmp_path, nodes)
    (out / "b.out.md").write_text("Provisional, not judged.", encoding="utf-8")
    dag = DagRunStore(LocalFileBackend(), str(root / "mas_dag"), "r", str(out), str(root))
    await dag.init(json.dumps({"nodes": [{"id": "b", "subagent": "coder"}]}))
    await dag.write_manifest({"b": {"status": "completed"}})

    sent = await _run(store, agent)
    assert len(sent) == 1 and "Interrupted:" in sent[0].text
    assert "Completed before the restart:" not in sent[0].text
    from raven.agent.subagent.dag_store import read_session_nodes

    claims = await read_session_nodes(LocalFileBackend(), str(root))
    assert claims.state["b"] == "cancelled"
    assert not claims.is_readable("b")
    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    assert len(await _run(reboot, agent)) == 1


@pytest.mark.asyncio
async def test_reconciling_a_dag_claim_does_not_refresh_its_missing_start_time(tmp_path):
    nodes = {"b": {"kind": "dag", "run_id": "r", "status": "running"}}
    store, agent, root, out = _setup(tmp_path, nodes)
    (out / "b.prompt.md").write_text("work", encoding="utf-8")
    assert await _run(store, agent) == []
    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    assert await _run(reboot, agent) == []
    assert json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["b"]["status"] == "cancelled"


@pytest.mark.asyncio
async def test_remote_pickup_owned_spawn_is_not_interrupted(tmp_path, monkeypatch):
    nodes = {"remote": {"kind": "spawn", "status": "running", "started_at_ms": _now_ms(5)},
             "local": {"kind": "spawn", "status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, _ = _setup(tmp_path, nodes)
    monkeypatch.setattr("raven.acp_client.remote_runs.pending",
                        lambda: [SimpleNamespace(task_id="remote", session_key=KEY)])
    sent = await _run(store, agent)
    assert len(sent) == 1 and "- local:" in sent[0].text and "- remote:" not in sent[0].text
    registry = json.loads((root / "nodes.json").read_text(encoding="utf-8"))
    assert "resume" not in registry["nodes"]["remote"]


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
async def test_disabled_auto_resume_scans_and_writes_nothing(tmp_path):
    from raven.config.raven import SessionsConfig
    from raven.gateway.session_resume import schedule_session_resume

    nodes = {"b": {"kind": "spawn", "status": "running", "started_at_ms": _now_ms(5)}}
    _, agent, root, _ = _setup(tmp_path, nodes)
    before = (root / "nodes.json").read_bytes()
    sent = []
    await schedule_session_resume(
        agent, sent.append, lifecycle=SimpleNamespace(handle=object(), activation_token="t", epoch=1),
        config=SimpleNamespace(sessions=SessionsConfig()), is_lane_busy=lambda k: False)
    assert sent == [] and (root / "nodes.json").read_bytes() == before
    assert getattr(agent, "_active_turn_store", None) is None


@pytest.mark.asyncio
async def test_real_inflight_spawn_graceful_shutdown_persists_cause_and_reboot_wakes_once(tmp_path, monkeypatch):
    from raven.agent.subagent import manager as manager_mod
    from raven.agent.subagent.manager import SubagentManager

    store, agent, root, _ = _setup(tmp_path, {})
    entered = asyncio.Event()

    class _Backend:
        streams = False

        async def run(self, task, **kwargs):
            entered.set()
            await asyncio.Event().wait()

    class _Registry:
        def __init__(self, backend):
            self._b = backend

        def backend(self, name):
            return self._b

        def backends(self):
            return [self._b]

        def get(self, name):
            return None

    class _Executor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(manager_mod, "build_executor", lambda *a, **k: _Executor())
    mgr = SubagentManager(provider=SimpleNamespace(get_default_model=lambda: "m"),
                          workspace=tmp_path / "workspace", session_dir=agent.sessions.session_dir,
                          max_concurrent=1)
    mgr.registry = _Registry(_Backend())
    mgr.set_submit(lambda req: None)
    await mgr.spawn(task="work", task_summary="poster", agent="Coder", session_key=KEY,
                    origin_channel="tui", origin_chat_id="default")
    await asyncio.wait_for(entered.wait(), 5)
    (task_id,) = list(mgr._running_tasks)

    await mgr.cancel_all(reason="restart", restart=True)  # shutdown itself must persist the cause

    entry = json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"][task_id]
    assert entry["status"] == "cancelled" and entry["ending"]["cause"] == RESTART_CANCEL

    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    sent = await _run(reboot, agent)
    assert len(sent) == 1 and task_id in sent[0].text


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


def _completed_dag(tmp_path, *, finalized):
    nodes = {n: {"kind": "dag", "run_id": "r", "status": "completed", "started_at_ms": _now_ms(9),
                 "ended_at_ms": _now_ms(5)} for n in ("a", "b")}
    store, agent, root, out = _setup(tmp_path, nodes)
    for n in nodes:
        (out / f"{n}.out.md").write_text("done", encoding="utf-8")
    if finalized:
        reg = json.loads((root / "nodes.json").read_text(encoding="utf-8"))
        reg["runs"] = [{"run_id": "r", "summary": "2 completed", "nodes": ["a", "b"]}]
        (root / "nodes.json").write_text(json.dumps(reg), encoding="utf-8")
    return store, agent, root, out


@pytest.mark.asyncio
async def test_completed_but_unfinalized_dag_wakes_until_parent_replies(tmp_path):
    store, agent, root, out = _completed_dag(tmp_path, finalized=False)
    sent = await _run(store, agent)
    assert len(sent) == 1 and sent[0].origin is Origin.SUBAGENT
    lines = sent[0].text.splitlines()
    assert "completed before the restart, but the run was never finalized" in sent[0].text
    done = lines.index("Completed before the restart:")
    assert lines[done + 1:done + 3] == [f"- a: {out / 'a.out.md'}", f"- b: {out / 'b.out.md'}"]

    # Inbound wake saved, no assistant reply: still owed.
    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    agent.sessions.save(session)
    boot3 = ActiveTurnStore(store.root, activation_token="boot-3", is_owner=lambda: True)
    assert len(await _run(boot3, agent)) == 1

    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "assistant", "content": "Collected the DAG outputs."})
    agent.sessions.save(session)
    boot4 = ActiveTurnStore(store.root, activation_token="boot-4", is_owner=lambda: True)
    assert await _run(boot4, agent) == []


@pytest.mark.asyncio
async def test_flushed_nodes_then_crash_before_finalize_wake_until_acknowledged(tmp_path):
    from raven.agent.subagent.dag_runner import _flush_completed

    nodes = {n: {"kind": "dag", "run_id": "r", "status": "running", "started_at_ms": _now_ms(9)} for n in "ab"}
    store, agent, root, out = _setup(tmp_path, nodes)
    dag = DagRunStore(LocalFileBackend(), str(root / "mas_dag"), "r", str(out), str(root))
    await dag.init(json.dumps({"nodes": [{"id": "a", "subagent": "x"}, {"id": "b", "subagent": "x"}]}))
    for n in "ab":
        (out / f"{n}.out.md").write_text("done", encoding="utf-8")
        await _flush_completed(dag, n)  # real flush; the crash lands before _finalize

    def receipts():
        reg = json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]
        return {n: reg[n]["resume"] for n in "ab"}

    sent = await _run(store, agent)
    assert len(sent) == 1 and "never finalized" in sent[0].text
    assert all(r["attempts"] == 1 and r["done"] is False for r in receipts().values())

    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    session.record({"role": "assistant", "content": "Collected."})
    agent.sessions.save(session)
    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    assert await _run(reboot, agent) == []
    assert all(r["done"] is True for r in receipts().values())


@pytest.mark.asyncio
async def test_restart_skipped_pending_node_stays_retryable_until_acknowledged(tmp_path):
    nodes = {"c": {"kind": "dag", "run_id": "r", "status": "running", "started_at_ms": _now_ms(5)}}
    store, agent, root, out = _setup(tmp_path, nodes)
    dag = DagRunStore(LocalFileBackend(), str(root / "mas_dag"), "r", str(out), str(root))
    await dag.init(json.dumps({"nodes": [{"id": "c", "subagent": "reviewer"}]}))
    await dag.write_manifest({"c": {"status": "pending"}})
    assert len(await _run(store, agent)) == 1
    reg = json.loads((root / "nodes.json").read_text(encoding="utf-8"))["nodes"]["c"]
    assert reg["status"] == "skipped"  # recovery rewrote it; the unanswered wake must still retry
    reboot = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    sent = await _run(reboot, agent)
    assert len(sent) == 1 and "pending downstream): c" in sent[0].text


@pytest.mark.asyncio
async def test_finalized_completed_dag_never_wakes(tmp_path):
    store, agent, _, _ = _completed_dag(tmp_path, finalized=True)
    assert await _run(store, agent) == []


@pytest.mark.asyncio
async def test_unfinalized_dag_with_auto_resume_off_writes_nothing(tmp_path):
    from raven.config.raven import SessionsConfig
    from raven.gateway.session_resume import schedule_session_resume

    _, agent, root, _ = _completed_dag(tmp_path, finalized=False)
    before = (root / "nodes.json").read_bytes()
    sent = []
    await schedule_session_resume(
        agent, sent.append, lifecycle=SimpleNamespace(handle=object(), activation_token="t", epoch=1),
        config=SimpleNamespace(sessions=SessionsConfig()), is_lane_busy=lambda k: False)
    assert sent == [] and (root / "nodes.json").read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("notice", [
    {"content": "(turn interrupted by gateway restart)", "turn_ended": {"status": "interrupted_restart"}},
    {"content": "(turn failed: boom)", "turn_ended": {"status": "failed", "reason": "boom"}},
])
async def test_broken_turn_notice_does_not_acknowledge_wake(tmp_path, notice):
    store, agent, root, _ = _completed_dag(tmp_path, finalized=False)
    sent = await _run(store, agent)
    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    session.record({"role": "assistant", **notice})
    agent.sessions.save(session)
    boot2 = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    assert len(await _run(boot2, agent)) == 1
    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "assistant", "content": "Collected."})
    agent.sessions.save(session)
    boot3 = ActiveTurnStore(store.root, activation_token="boot-3", is_owner=lambda: True)
    assert await _run(boot3, agent) == []
    assert await _run(ActiveTurnStore(store.root, activation_token="boot-4", is_owner=lambda: True), agent) == []


_TOOL_ROWS = [
    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "x", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize("notice", [
    {"content": "(turn interrupted by gateway restart)", "turn_ended": {"status": "interrupted_restart"}},
    {"content": "(turn failed: boom)", "turn_ended": {"status": "failed", "reason": "boom"}},
])
async def test_streamed_partial_plus_broken_notice_does_not_acknowledge_wake(tmp_path, notice, with_tools):
    store, agent, root, _ = _completed_dag(tmp_path, finalized=False)
    sent = await _run(store, agent)
    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    for row in _TOOL_ROWS if with_tools else []:
        session.record(dict(row))
    session.record({"role": "assistant", "content": "Half an ans"})
    session.record({"role": "assistant", **notice})
    agent.sessions.save(session)
    boot2 = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    retry = await _run(boot2, agent)
    assert len(retry) == 1
    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": retry[0].text})
    session.record({"role": "assistant", "content": "Collected."})
    agent.sessions.save(session)
    for n in (3, 4):
        assert await _run(ActiveTurnStore(store.root, activation_token=f"boot-{n}", is_owner=lambda: True), agent) == []


@pytest.mark.asyncio
async def test_restart_cancelled_all_completed_dag_wakes_until_acknowledged(tmp_path):
    store, agent, root, out = _completed_dag(tmp_path, finalized=True)
    reg = json.loads((root / "nodes.json").read_text(encoding="utf-8"))
    reg["runs"] = [{"run_id": "r", "summary": "2 completed", "nodes": ["a", "b"],
                    "ending": {"kind": "cancelled", "cause": RESTART_CANCEL}}]
    (root / "nodes.json").write_text(json.dumps(reg), encoding="utf-8")
    sent = await _run(store, agent)
    assert len(sent) == 1
    assert str(out / "a.out.md") in sent[0].text and str(out / "b.out.md") in sent[0].text

    # Crash before the parent replies: retried.
    boot2 = ActiveTurnStore(store.root, activation_token="boot-2", is_owner=lambda: True)
    assert len(await _run(boot2, agent)) == 1

    session = agent.sessions.get_or_create(KEY)
    session.record({"role": "user", "origin": str(Origin.SUBAGENT), "content": sent[0].text})
    session.record({"role": "assistant", "content": "Collected."})
    agent.sessions.save(session)
    boot3 = ActiveTurnStore(store.root, activation_token="boot-3", is_owner=lambda: True)
    assert await _run(boot3, agent) == []
