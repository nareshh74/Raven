"""Crash recovery is fenced, transcript-first, and never replays unknown tool outcomes."""

import asyncio
import importlib
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from raven.config.raven import SessionsConfig
from raven.session.manager import SessionManager
from raven.spine import ChatType, Origin, Source, TurnRequest


def _module():
    assert importlib.util.find_spec("raven.gateway.session_resume"), "recovery module is missing"
    return importlib.import_module("raven.gateway.session_resume")


def _request(**changes):
    return replace(TurnRequest(
        origin=Origin.USER, source=Source("tui", "c", "u", ChatType.DM, surface="web"),
        conversation="tui:c", text="Continue the task", turn_id="turn-1",
    ), **changes)


def _setup(tmp_path):
    module = _module()
    owner = {"token": "blue"}
    store = module.ActiveTurnStore(
        tmp_path / "active_turns", activation_token="blue",
        is_owner=lambda: owner["token"] == store.activation_token,
    )
    manager = SessionManager(tmp_path / "workspace")
    session = manager.get_or_create("tui:c")
    session.record({"role": "user", "content": "Continue the task"})
    manager.save(session)
    agent = SimpleNamespace(sessions=manager, _live_config=SimpleNamespace(get=lambda key: "balanced"))
    store.write_running(_request())
    return store, agent, owner


def test_config_is_opt_in_and_strict():
    assert SessionsConfig().auto_resume is False
    assert SessionsConfig.model_validate({"autoResume": True}).auto_resume is True
    for value in ("true", 1, [], None):
        with pytest.raises(ValueError):
            SessionsConfig.model_validate({"autoResume": value})
    with pytest.raises(ValueError):
        SessionsConfig.model_validate({"autoResumeRetries": 4})


@pytest.mark.asyncio
async def test_recovery_claim_is_durable_before_dispatch(tmp_path):
    store, agent, _ = _setup(tmp_path)
    seen = []

    def submit(req):
        marker = store.scan()[0]
        assert marker["attempts"] == 1
        assert marker["activation_token"] == "blue"
        assert req.resume_continuation and req.text == ""
        seen.append(req)

    await store.recover(agent, submit, is_lane_busy=lambda key: False, epoch=1)
    assert len(seen) == 1
    session = agent.sessions.get_or_create("tui:c")
    assert sum(row["role"] == "user" for row in session.messages) == 1
    assert any(row.get("turn_ended", {}).get("status") == "resumed" for row in session.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["mutating_tool", "manual_autonomy", "open_question", "stale_ttl"])
async def test_unsafe_turns_park_without_dispatch(tmp_path, reason):
    store, agent, _ = _setup(tmp_path)
    marker = store.scan()[0]
    session = agent.sessions.get_or_create("tui:c")
    if reason == "mutating_tool":
        store.mark_tool_dispatched("tui:c")
    elif reason == "manual_autonomy":
        session.metadata["autopilot_mode"] = "manual"
        agent.sessions.save(session)
    elif reason == "open_question":
        session.pending_clarification = {"question": "Which account?"}
        agent.sessions.save(session)
    else:
        marker["started_at"] = time.time() - 7 * 3600
        store.write(marker)
    launched = []
    await store.recover(agent, launched.append, is_lane_busy=lambda key: False, epoch=1)
    assert launched == []
    marker = store.scan()[0]
    assert marker["state"] == "parked_mutating" and marker["park_reason"] == reason
    assert any(row.get("turn_ended", {}).get("status") == "parked_mutating"
               for row in agent.sessions.get_or_create("tui:c").messages)


@pytest.mark.asyncio
async def test_three_crashes_quarantine_on_fourth_boot(tmp_path):
    store, agent, _ = _setup(tmp_path)
    calls = []

    def crash(req):
        calls.append(req)
        raise RuntimeError("injected hydration crash")

    for attempt in range(1, 4):
        await store.recover(agent, crash, is_lane_busy=lambda key: False, epoch=1)
        assert store.scan()[0]["attempts"] == attempt
    await store.recover(agent, crash, is_lane_busy=lambda key: False, epoch=1)
    assert len(calls) == 3
    assert store.scan()[0]["state"] == "quarantined_poison"


@pytest.mark.asyncio
async def test_terminal_transcript_prevents_resurrection(tmp_path):
    store, agent, _ = _setup(tmp_path)
    session = agent.sessions.get_or_create("tui:c")
    session.record({"role": "assistant", "content": "Done"})
    agent.sessions.save(session)
    calls = []
    await store.recover(agent, calls.append, is_lane_busy=lambda key: False, epoch=1)
    assert calls == [] and store.scan() == []


def test_telegram_and_ephemeral_exclusion_and_scrub(tmp_path, monkeypatch):
    store, agent, _ = _setup(tmp_path)
    store.clear("tui:c", "turn-1")
    telegram = replace(_request().source, channel="telegram", surface="web")
    store.write_running(_request(source=telegram))
    assert store.scan() == []
    store.write_running(_request())
    monkeypatch.setenv("RAVEN_STATE_MODE", "fork-prod")
    assert _module().ephemeral_lane()
    _module().scrub_active_turns(tmp_path)
    assert not store.root.exists()


def test_corrupt_markers_are_preserved_as_quarantine(tmp_path):
    store, _, _ = _setup(tmp_path)
    corrupt = store.root / ("a" * 24 + ".json")
    corrupt.write_text("", encoding="utf-8")
    (store.root / "abandoned.tmp").write_text("partial", encoding="utf-8")
    assert len(store.scan()) == 1
    assert corrupt.with_suffix(".corrupt").exists()
    assert not (store.root / "abandoned.tmp").exists()


@pytest.mark.asyncio
async def test_revoked_token_cannot_write_or_dispatch(tmp_path):
    store, agent, owner = _setup(tmp_path)
    owner["token"] = "green"
    with pytest.raises(RuntimeError, match="ownership"):
        await store.io(store.mark_tool_dispatched, "tui:c")
    calls = []
    await store.recover(agent, calls.append, is_lane_busy=lambda key: False, epoch=2)
    assert calls == []


@pytest.mark.asyncio
async def test_detach_waits_for_cancelled_thread_io(tmp_path):
    import threading

    store, _, _ = _setup(tmp_path)
    started, release = threading.Event(), threading.Event()

    def blocked():
        started.set()
        release.wait(2)

    task = asyncio.create_task(store.io(blocked))
    await asyncio.to_thread(started.wait, 1)
    task.cancel()
    drain = asyncio.create_task(store.pause(epoch=1))
    await asyncio.sleep(0.01)
    assert not drain.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task  # the cancel is delivered only after the thread finished
    await drain
    assert not store.inflight_io


@pytest.mark.asyncio
async def test_recovery_bounds_concurrency_and_start_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(_module(), "_START_WINDOW", 1.0)
    store, agent, _ = _setup(tmp_path)
    for index in range(1, 12):
        key = f"tui:c{index}"
        session = agent.sessions.get_or_create(key)
        session.record({"role": "user", "content": "Continue the task"})
        agent.sessions.save(session)
        store.write_running(_request(conversation=key, source=replace(_request().source, chat_id=f"c{index}")))
    active = peak = started = 0
    two_active = asyncio.Event()

    async def submit(req):
        nonlocal active, peak, started
        active += 1
        started += 1
        peak = max(peak, active)
        if active == 2:
            two_active.set()
        await asyncio.wait_for(two_active.wait(), 30)
        active -= 1

    await store.recover(agent, submit, is_lane_busy=lambda key: False, epoch=1)
    assert peak == 2 and started == 12  # the 12th was deferred past the window, not dropped
    assert sum(marker["attempts"] for marker in store.scan()) == 12


@pytest.mark.asyncio
@pytest.mark.parametrize("age,expected", [(6 * 3600 - 1, 1), (6 * 3600 + 1, 0)])
async def test_stale_boundary(tmp_path, monkeypatch, age, expected):
    store, agent, _ = _setup(tmp_path)
    now = time.time()
    monkeypatch.setattr(_module(), "time", SimpleNamespace(time=lambda: now, monotonic=time.monotonic))
    marker = store.scan()[0]
    marker["started_at"] = now - age
    store.write(marker)
    calls = []
    await store.recover(agent, calls.append, is_lane_busy=lambda key: False, epoch=1)
    assert len(calls) == expected


def test_semconv_keeps_interrupted_restart_in_progress(monkeypatch):
    from raven.observability import semconv

    attrs: dict = {}
    span = SimpleNamespace(set=lambda values: attrs.update(values), artifact=lambda *_a, **_k: None)
    req = _request()
    monkeypatch.setattr("raven.acp_client.remote.leaving", lambda: True)
    semconv.turn(span, {"req": req}, None, asyncio.CancelledError())
    assert attrs["turn.in_progress"] is True

    attrs.clear()
    monkeypatch.setattr("raven.acp_client.remote.leaving", lambda: False)
    semconv.turn(span, {"req": req}, None, asyncio.CancelledError())
    assert attrs["turn.in_progress"] is False


def test_persisted_work_excludes_active_turns_and_replay_silences_resume_notices(tmp_path):
    from raven.acp.replay import _turn_ended
    from raven.gateway.lifecycle import persisted_work
    from raven.session.manager import SYNTHETIC_INTERRUPTED_KEY, repair_dangling_tool_calls

    store, _, _ = _setup(tmp_path)
    marker = store.scan()[0]
    marker.update(state="parked_mutating", park_reason="mutating_tool")
    store.write(marker)
    assert persisted_work([tmp_path]) == {"watch_work": 0, "remote_runs": 0, "dag_store": 0}
    for status in ("interrupted_restart", "resumed", "parked_mutating", "quarantined_poison"):
        assert _turn_ended({"status": status, "reason": "mutating_tool"}) == []
    repaired = repair_dangling_tool_calls(
        [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "exec"}}]}],
        mark_synthetic=True,
    )
    assert repaired[1]["content"] == "[interrupted] outcome unknown; ask user before retrying"
    assert repaired[1][SYNTHETIC_INTERRUPTED_KEY] is True


@pytest.mark.asyncio
async def test_cooldown_defers_then_resumes_and_survives_restart(tmp_path, monkeypatch):
    store, agent, _ = _setup(tmp_path)
    module = _module()
    monkeypatch.setattr(module, "_START_WINDOW", 1.0)
    for index in range(1, 12):
        key = f"tui:c{index}"
        session = agent.sessions.get_or_create(key)
        session.record({"role": "user", "content": "Continue the task"})
        agent.sessions.save(session)
        store.write_running(_request(conversation=key, source=replace(_request().source, chat_id=f"c{index}")))
    seen = []

    def submit(req):
        seen.append(req.conversation)
        # Terminal answer so the marker clears and the deferred pass doesn't re-run it.
        session = agent.sessions.get_or_create(req.conversation)
        session.record({"role": "assistant", "content": "done"})
        agent.sessions.save(session)
        store.delete(req.conversation)

    await store.recover(agent, submit, is_lane_busy=lambda key: False, epoch=1)
    assert len(seen) == 12 and len(set(seen)) == 12  # >10 deferred, then resumed after the window
    # A fresh store (process restart) sees the persisted stamps and enforces the cap.
    fresh = module.ActiveTurnStore(store.root, activation_token="blue", is_owner=lambda: True)
    assert [fresh.reserve_start()[0] for _ in range(10)].count(0.0) <= 10
    assert fresh.reserve_start()[0] > 0


@pytest.mark.asyncio
async def test_third_failed_attempt_quarantines_immediately(tmp_path):
    from raven.spine.events import TurnFailed

    store, agent, _ = _setup(tmp_path)
    marker = store.scan()[0]
    marker["attempts"] = 2
    store.write(marker)

    class Handle:
        async def result(self):
            return TurnFailed.__new__(TurnFailed)

    await store.recover(agent, lambda req: Handle(), is_lane_busy=lambda key: False, epoch=1)
    assert store.scan()[0]["state"] == "quarantined_poison"
    assert any(r.get("turn_ended", {}).get("status") == "quarantined_poison"
               for r in agent.sessions.get_or_create("tui:c").messages)


@pytest.mark.asyncio
async def test_notices_publish_live_after_persisting(tmp_path):
    store, agent, _ = _setup(tmp_path)
    events = []

    async def publish(key, event):
        events.append((key, event))

    store.publish = publish
    await store.recover(agent, lambda req: None, is_lane_busy=lambda key: False, epoch=1)
    assert events and events[0][0] == "tui:c" and events[0][1]["type"] == "notice"
    assert events[0][1]["payload"]["kind"] == "session_resume"


def test_only_confirmed_overflow_is_parked():
    module = _module()
    assert module.is_context_overflow(RuntimeError("maximum context length is 8192 tokens"))
    assert not module.is_context_overflow(RuntimeError("redis connection reset"))


@pytest.mark.asyncio
async def test_disabled_recovery_never_touches_marker_dir(tmp_path):
    module = _module()
    blocker = tmp_path / "lane"
    blocker.write_text("not a directory")  # any marker mkdir would fail
    agent = SimpleNamespace()
    lifecycle = SimpleNamespace(handle=object(), activation_token="t", epoch=1)
    import raven.home as home

    orig = home.get_lane_dir
    home.get_lane_dir = lambda: blocker
    try:
        await module.schedule_session_resume(
            agent, lambda r: None, lifecycle=lifecycle,
            config=SimpleNamespace(sessions=SessionsConfig()), is_lane_busy=lambda k: False,
        )
    finally:
        home.get_lane_dir = orig
    assert getattr(agent, "_active_turn_store", None) is None


@pytest.mark.asyncio
async def test_live_turn_racing_recovery_keeps_its_marker_and_wastes_nothing(tmp_path):
    store, agent, _ = _setup(tmp_path)
    live = store.scan()[0]
    busy = {"v": False}
    events = []

    async def publish(key, event):
        events.append(event)

    store.publish = publish

    def is_busy(key):
        # The new user turn lands between recovery's busy check and its claim.
        if busy["v"]:
            return True
        busy["v"] = True
        marker = {**live, "turn_id": "turn-2", "tool_dispatched": True}
        store.write(marker)
        return False

    await store.recover(agent, lambda req: pytest.fail("must not dispatch"), is_lane_busy=is_busy, epoch=1)
    disk = store.scan()[0]
    assert disk["turn_id"] == "turn-2" and disk["tool_dispatched"] is True and disk["attempts"] == 0
    assert events == [] and not (store.root / "starts.rate").exists()
    assert not any(r.get("turn_ended", {}).get("status") == "resumed"
                   for r in agent.sessions.get_or_create("tui:c").messages)


@pytest.mark.asyncio
async def test_busy_after_claim_refunds_attempt_and_slot(tmp_path):
    store, agent, _ = _setup(tmp_path)
    calls = iter([False, False, False, True])
    await store.recover(agent, lambda req: pytest.fail("no"), is_lane_busy=lambda k: next(calls, True), epoch=1)
    assert store.scan()[0]["attempts"] == 0
    assert json.loads((store.root / "starts.rate").read_text()) == []


def test_corrupt_rate_file_fails_closed(tmp_path):
    store, _, _ = _setup(tmp_path)
    (store.root / "starts.rate").write_text("{not json")
    assert store.reserve_start()[0] > 0
    assert store.reserve_start()[0] > 0  # still closed: not silently reset to an empty budget


@pytest.mark.asyncio
async def test_sync_submit_error_on_third_attempt_quarantines_now(tmp_path):
    store, agent, _ = _setup(tmp_path)
    marker = store.scan()[0]
    marker["attempts"] = 2
    store.write(marker)

    def boom(req):
        raise RuntimeError("dispatch failed")

    await store.recover(agent, boom, is_lane_busy=lambda k: False, epoch=1)
    assert store.scan()[0]["state"] == "quarantined_poison"


@pytest.mark.asyncio
async def test_quarantine_never_clobbers_newer_or_parked_state(tmp_path):
    store, agent, _ = _setup(tmp_path)
    stale = store.scan()[0]
    session = agent.sessions.get_or_create("tui:c")
    # newer turn
    store.write({**stale, "turn_id": "turn-9"})
    await store._quarantine(agent, session, stale)
    assert store.scan()[0]["state"] == "running" and store.scan()[0]["turn_id"] == "turn-9"
    # tool dispatched in-turn
    store.write({**stale, "tool_dispatched": True, "state": "parked_mutating"})
    await store._quarantine(agent, session, stale)
    assert store.scan()[0]["state"] == "parked_mutating"
    # context overflow park
    store.write({**stale, "state": "parked_mutating", "park_reason": "context_overflow"})
    await store._quarantine(agent, session, stale)
    assert store.scan()[0]["park_reason"] == "context_overflow"


def test_overflow_uses_provider_classification():
    module = _module()
    assert module.is_context_overflow(RuntimeError("This model's maximum context length is 8192 tokens"))
    for exc in (RuntimeError("redis connection reset"), TypeError("x"), ValueError("tokens"),
                RuntimeError("HTTP 500 server error"), RuntimeError("401 unauthorized")):
        assert not module.is_context_overflow(exc)


@pytest.mark.asyncio
async def test_notices_are_session_scoped_and_persisted_before_publish(tmp_path):
    store, agent, _ = _setup(tmp_path)
    other = agent.sessions.get_or_create("tui:d")
    other.record({"role": "user", "content": "x"})
    agent.sessions.save(other)
    order, ids = [], []

    async def publish(key, event):
        rows = agent.sessions.get_or_create(key).messages
        order.append(any(r.get("turn_ended", {}).get("notice_id") == event["payload"]["notice_id"] for r in rows))
        ids.append(event["payload"]["notice_id"])

    store.publish = publish
    for key in ("tui:c", "tui:d"):
        session = agent.sessions.get_or_create(key)
        await store.notify(agent, session, {"turn_id": "turn-1"}, "resumed")
    assert order == [True, True] and len(set(ids)) == 2


@pytest.mark.asyncio
async def test_ephemeral_disabled_startup_never_touches_lane_dir(tmp_path, monkeypatch):
    module = _module()
    blocker = tmp_path / "lane"
    blocker.write_text("file")
    monkeypatch.setenv("RAVEN_STATE_MODE", "fork-prod")
    monkeypatch.setattr("raven.home.get_lane_dir", lambda: blocker)
    life = SimpleNamespace(handle=object(), activation_token="t", epoch=1)
    await module.schedule_session_resume(
        SimpleNamespace(), lambda r: None, lifecycle=life,
        config=SimpleNamespace(sessions=SessionsConfig()), is_lane_busy=lambda k: False)


@pytest.mark.asyncio
async def test_reschedule_rebinds_or_detaches_by_config(tmp_path, monkeypatch):
    module = _module()
    monkeypatch.setattr("raven.home.get_lane_dir", lambda: tmp_path)
    life = SimpleNamespace(handle=object(), activation_token="t", epoch=1)
    old = SimpleNamespace()
    on = SimpleNamespace(sessions=SessionsConfig(auto_resume=True))
    await module.schedule_session_resume(old, lambda r: None, lifecycle=life, config=on, is_lane_busy=lambda k: False)
    first = old._active_turn_store
    assert first is not None
    new = SimpleNamespace()  # reload: fresh agent, old generation's store drained first
    await module.pause_session_resume(old, epoch=1)
    await module.schedule_session_resume(new, lambda r: None, lifecycle=life, config=on, is_lane_busy=lambda k: False)
    assert new._active_turn_store is not None and new._active_turn_store is not first
    await module.pause_session_resume(new, epoch=1)
    off = SimpleNamespace(sessions=SessionsConfig(auto_resume=False))
    await module.schedule_session_resume(new, lambda r: None, lifecycle=life, config=off, is_lane_busy=lambda k: False)
    assert new._active_turn_store is None


@pytest.mark.asyncio
async def test_subscribe_replays_recent_resume_notices():
    from raven.rpc.subscriptions import SubscriptionEmitter

    emitter = SubscriptionEmitter(send_frame=lambda *a, **k: None)
    event = {"type": "notice", "payload": {"kind": "session_resume", "notice_id": "k|t|resumed||2"}}
    await emitter.emit("tui:c", event)
    assert emitter._resume_notices["tui:c"] == [event]


@pytest.mark.parametrize("bad", ["{}", '"bad"', "null", "[true]", '["x"]'])
def test_malformed_rate_file_fails_closed(tmp_path, bad):
    store, _, _ = _setup(tmp_path)
    (store.root / "starts.rate").write_text(bad)
    wait, reservation = store.reserve_start()
    assert wait > 0 and reservation is None


def test_refund_removes_exactly_its_reservation(tmp_path):
    store, _, _ = _setup(tmp_path)
    _, first = store.reserve_start()
    _, second = store.reserve_start()
    store.refund_start(first)
    assert json.loads((store.root / "starts.rate").read_text()) == [second]


def test_clear_is_scoped_to_its_turn(tmp_path):
    store, _, _ = _setup(tmp_path)
    store.write({**store.scan()[0], "turn_id": "turn-2"})
    store.clear("tui:c", "turn-1")  # the finishing old turn must not delete the newer live marker
    assert store.scan()[0]["turn_id"] == "turn-2"
    store.clear("tui:c", "turn-2")
    assert store.scan() == []


@pytest.mark.asyncio
async def test_live_turn_admission_waits_for_recovery_notice_persistence(tmp_path):
    store, agent, _ = _setup(tmp_path)
    order = []
    original = store._notice

    def slow_notice(*a, **k):
        order.append("notice-start")
        time.sleep(0.2)
        result = original(*a, **k)
        order.append("notice-end")
        return result

    store._notice = slow_notice

    async def live_turn():
        await asyncio.sleep(0.05)
        async with store.admit("tui:c"):  # what turn_path holds from load to marker
            order.append("live-loaded")

    await asyncio.gather(
        store.recover(agent, lambda req: None, is_lane_busy=lambda k: False, epoch=1), live_turn())
    assert order == ["notice-start", "notice-end", "live-loaded"]


def test_overflow_survives_answerless_wrapping():
    from raven.spine.turn import AnswerlessTurnError

    module = _module()
    assert module.is_context_overflow(AnswerlessTurnError("failed", error_category="context_overflow"))
    assert not module.is_context_overflow(AnswerlessTurnError("failed", error_category="network"))
    try:
        try:
            raise RuntimeError("This model's maximum context length is 8192 tokens")
        except RuntimeError as inner:
            raise AnswerlessTurnError("failed") from inner
    except AnswerlessTurnError as wrapped:
        assert module.is_context_overflow(wrapped)


@pytest.mark.asyncio
async def test_resume_notice_buffer_is_not_doubled_and_is_pruned():
    from raven.rpc.subscriptions import SubscriptionEmitter

    emitter = SubscriptionEmitter(send_frame=lambda *a, **k: None)
    event = {"type": "notice", "payload": {"kind": "session_resume", "notice_id": "n1"}}
    await emitter.emit("tui:c", {"type": "turn.started", "payload": {"turn_id": "t"}})
    await emitter.emit("tui:c", event)  # open turn: its replay buffer carries it
    assert "tui:c" not in emitter._resume_notices
    await emitter.emit("tui:c", {"type": "message.complete", "payload": {}})
    await emitter.emit("tui:d", event)
    assert emitter._resume_notices["tui:d"] == [event]
    await emitter.emit("tui:d", {"type": "message.start", "payload": {"turn_id": "t2"}})
    await emitter.emit("tui:d", {"type": "message.complete", "payload": {}})
    await emitter.emit("tui:d", {"type": "message.start", "payload": {"turn_id": "t3"}})
    await emitter.emit("tui:d", {"type": "message.complete", "payload": {}})
    assert "tui:d" not in emitter._resume_notices  # pruned once a later turn completes


def test_scan_serializes_against_marker_writes(tmp_path):
    import threading

    store, _, _ = _setup(tmp_path)
    live_tmp = store.root / "x.tmp"
    live_tmp.write_text("in flight")
    with store._lock:  # a writer mid-transaction
        t = threading.Thread(target=store.scan)
        t.start()
        t.join(0.2)
        assert t.is_alive() and live_tmp.exists()  # scan waits; it cannot delete the live tmp
    t.join(2)
    assert not t.is_alive()


@pytest.mark.asyncio
async def test_quarantine_defers_to_a_live_turn(tmp_path):
    store, agent, _ = _setup(tmp_path)
    marker = store.scan()[0]
    session = agent.sessions.get_or_create("tui:c")
    await store._quarantine(agent, session, marker, is_lane_busy=lambda k: True)
    assert store.scan()[0]["state"] == "running"
    assert not any(r.get("turn_ended") for r in agent.sessions.get_or_create("tui:c").messages)


@pytest.mark.asyncio
async def test_quarantine_waits_for_admission_hold(tmp_path):
    store, agent, _ = _setup(tmp_path)
    marker = store.scan()[0]
    session = agent.sessions.get_or_create("tui:c")
    async with store.admit("tui:c"):
        task = asyncio.create_task(store._quarantine(agent, session, marker))
        await asyncio.sleep(0.05)
        assert not task.done()
    await task


@pytest.mark.asyncio
async def test_notice_before_turn_start_survives_until_a_later_turn_completes():
    from raven.rpc.subscriptions import SubscriptionEmitter

    emitter = SubscriptionEmitter(send_frame=lambda *a, **k: None)
    event = {"type": "notice", "payload": {"kind": "session_resume", "notice_id": "n1"}}
    await emitter.emit("tui:c", event)
    await emitter.emit("tui:c", {"type": "turn.started", "payload": {"turn_id": "t"}})
    assert emitter._resume_notices["tui:c"] == [event]
    await emitter.emit("tui:c", {"type": "message.complete", "payload": {}})
    assert emitter._resume_notices["tui:c"] == [event]  # the recovery turn's own completion keeps it
    await emitter.emit("tui:c", {"type": "message.start", "payload": {}})
    await emitter.emit("tui:c", {"type": "message.complete", "payload": {}})
    assert "tui:c" not in emitter._resume_notices


@pytest.mark.asyncio
async def test_retired_store_barrier_blocks_attach_and_drain_until_io_ends(tmp_path, monkeypatch):
    import threading

    module = _module()
    monkeypatch.setattr("raven.home.get_lane_dir", lambda: tmp_path)
    monkeypatch.setattr(module, "drain_retired", module.drain_retired)
    gate = threading.Event()
    old = module.ActiveTurnStore(tmp_path / "old", activation_token="t", is_owner=lambda: True)
    task = asyncio.create_task(old.io(gate.wait, 10))
    await asyncio.sleep(0.05)
    real = asyncio.wait

    async def fast(tasks, timeout=None, **k):
        return await real(tasks, timeout=0.05 if timeout else None, **k)

    monkeypatch.setattr(asyncio, "wait", fast)
    with pytest.raises(TimeoutError):
        await old.pause(epoch=1)
    assert old in module.RETIRED
    life = SimpleNamespace(handle=object(), activation_token="t", epoch=1)
    cfg = SimpleNamespace(sessions=SessionsConfig(auto_resume=True))
    agent = SimpleNamespace()
    orig = module.drain_retired
    async def quick(timeout=0.1):
        await orig(0.1)
    monkeypatch.setattr(module, "drain_retired", quick)
    with pytest.raises(TimeoutError):
        await module.schedule_session_resume(agent, lambda r: None, lifecycle=life, config=cfg, is_lane_busy=lambda k: False)
    assert getattr(agent, "_active_turn_store", None) is None
    with pytest.raises(TimeoutError):
        await module.pause_session_resume(SimpleNamespace(), epoch=1)
    gate.set()
    await task
    await module.pause_session_resume(SimpleNamespace(), epoch=1)  # barrier now empty
    assert old not in module.RETIRED
    await module.schedule_session_resume(agent, lambda r: None, lifecycle=life, config=cfg, is_lane_busy=lambda k: False)
    assert agent._active_turn_store is not None
    await module.pause_session_resume(agent, epoch=1)


@pytest.mark.asyncio
async def test_cancelled_recovery_keeps_the_session_gate_until_notice_thread_ends(tmp_path):
    import threading

    store, agent, _ = _setup(tmp_path)
    session = agent.sessions.get_or_create("tui:c")
    release, started = threading.Event(), threading.Event()
    original = store._notice

    def slow(*a, **k):
        started.set()
        release.wait(5)
        return original(*a, **k)

    store._notice = slow

    async def recovery():
        async with store.session_lock("tui:c"):
            await store.notify(agent, session, {"turn_id": "turn-1"}, "resumed")

    task = asyncio.create_task(recovery())
    await asyncio.to_thread(started.wait, 2)
    task.cancel()
    entered = []

    async def live():
        async with store.admit("tui:c"):
            entered.append(release.is_set())

    waiter = asyncio.create_task(live())
    await asyncio.sleep(0.1)
    assert not entered  # gate still held: the thread has not finished
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await waiter
    assert entered == [True]


@pytest.mark.asyncio
async def test_notice_emitted_before_a_late_subscriber_survives_recovery_completion():
    from raven.rpc.subscriptions import SubscriptionEmitter

    emitter = SubscriptionEmitter(send_frame=lambda *a, **k: None)
    event = {"type": "notice", "payload": {"kind": "session_resume", "notice_id": "n1"}}
    await emitter.emit("tui:c", event)
    await emitter.emit("tui:c", {"type": "turn.started", "payload": {}})
    await emitter.emit("tui:c", event)  # same id again inside the open turn's buffer
    await emitter.emit("tui:c", {"type": "message.complete", "payload": {}})  # recovery turn done
    sub_id = await emitter.register("tui:c")
    got = [e for e in emitter._by_id[sub_id].queue._queue if e.get("type") == "notice"]
    assert len(got) == 1
    await emitter.emit("tui:c", {"type": "message.start", "payload": {}})
    await emitter.emit("tui:c", {"type": "message.complete", "payload": {}})  # a later turn completes
    assert "tui:c" not in emitter._resume_notices


@pytest.mark.asyncio
async def test_resume_done_counter_is_cleaned_on_eviction_and_close():
    from raven.rpc.subscriptions import SubscriptionEmitter

    emitter = SubscriptionEmitter(send_frame=lambda *a, **k: None)
    event = {"type": "notice", "payload": {"kind": "session_resume", "notice_id": "n"}}
    for i in range(66):
        await emitter.emit(f"s{i}", event)
    assert set(emitter._resume_done) <= set(emitter._resume_notices) and len(emitter._resume_notices) == 64
    await emitter.close_session("s65")
    assert "s65" not in emitter._resume_done and "s65" not in emitter._resume_notices


@pytest.mark.asyncio
async def test_in_construction_prepare_blocks_drain_until_it_finishes(tmp_path, monkeypatch):
    import threading

    module = _module()
    monkeypatch.setattr("raven.home.get_lane_dir", lambda: tmp_path)
    gate = threading.Event()
    real = module.ActiveTurnStore.prepare

    def slow(self):
        gate.wait(5)
        real(self)

    monkeypatch.setattr(module.ActiveTurnStore, "prepare", slow)
    life = SimpleNamespace(handle=object(), activation_token="t", epoch=1)
    cfg = SimpleNamespace(sessions=SessionsConfig(auto_resume=True))
    agent = SimpleNamespace()
    task = asyncio.create_task(module.schedule_session_resume(
        agent, lambda r: None, lifecycle=life, config=cfg, is_lane_busy=lambda k: False, start=False))
    await asyncio.sleep(0.1)
    assert getattr(agent, "_active_turn_store", None) is None  # not attached yet
    with pytest.raises(TimeoutError):
        await module.drain_retired(0.1)  # demotion would refuse to release the lock here
    gate.set()
    await task
    await module.drain_retired(1)
    assert agent._active_turn_store.worker is None  # start=False: no recovery until admission opens
    module.start_session_recovery(agent, lambda r: None, is_lane_busy=lambda k: False)
    assert agent._active_turn_store.worker is not None
    await module.pause_session_resume(agent, epoch=1)


@pytest.mark.asyncio
async def test_run_turn_cache_load_waits_for_recovery_notice_save(tmp_path):
    import threading

    store, agent, _ = _setup(tmp_path)
    session = agent.sessions.get_or_create("tui:c")
    release, started = threading.Event(), threading.Event()
    original = store._notice

    def slow(*a, **k):
        started.set()
        release.wait(5)
        return original(*a, **k)

    store._notice = slow
    async def recover():
        async with store.session_lock("tui:c"):  # recovery holds the gate around the notice
            await store.notify(agent, session, {"turn_id": "turn-1"}, "resumed")

    rec = asyncio.create_task(recover())
    await asyncio.to_thread(started.wait, 2)
    loaded = asyncio.create_task(store.load_session(agent.sessions, "tui:c"))  # what run_turn now does
    await asyncio.sleep(0.1)
    assert not loaded.done()
    release.set()
    await rec
    fresh = await loaded
    assert any(r.get("turn_ended", {}).get("status") == "resumed" for r in fresh.messages)


@pytest.mark.asyncio
async def test_notice_between_run_turn_load_and_process_message_refetch_is_clean(tmp_path):
    """main.py only reads metadata/messages from its load; process_message re-fetches under the gate."""
    from raven.session.manager import SessionWriterConflictError  # noqa: F401  (must not be raised)

    store, agent, _ = _setup(tmp_path)
    await store.load_session(agent.sessions, "tui:c")  # run_turn's read-only load
    async with store.session_lock("tui:c"):  # recovery lands in the gap
        await store.notify(agent, agent.sessions.get_or_create("tui:c"), {"turn_id": "turn-1"}, "resumed")
    async with store.session_lock("tui:c"):  # process_message's own admission + fetch
        again = agent.sessions.get_or_create("tui:c")
        again.record({"role": "user", "content": "next"})
        agent.sessions.save(again)  # no SessionWriterConflictError
    final = agent.sessions.get_or_create("tui:c")
    assert sum(1 for r in final.messages if r.get("turn_ended", {}).get("status") == "resumed") == 1
    assert final.messages[-1]["content"] == "next"


@pytest.mark.asyncio
async def test_subscribe_ack_names_latest_notice_even_after_the_replay_tail_prunes():
    from raven.rpc.methods.turn import turn_subscribe
    from raven.rpc.subscriptions import SubscriptionEmitter

    emitter = SubscriptionEmitter(send_frame=lambda *a, **k: None)
    assert "latest_resume_notice_id" not in await turn_subscribe({"session_key": "s"}, emitter=emitter)
    await emitter.emit("s", {"type": "notice", "payload": {"kind": "session_resume", "notice_id": "n1"}})
    for _ in range(2):
        await emitter.emit("s", {"type": "message.complete"})
    assert "s" not in emitter._resume_notices  # pruned
    assert (await turn_subscribe({"session_key": "s"}, emitter=emitter))["latest_resume_notice_id"] == "n1"
    await emitter.close_session("s")
    assert emitter.latest_resume_notice_id("s") is None


@pytest.mark.asyncio
async def test_disabled_reload_still_waits_on_retired_store_drain(tmp_path, monkeypatch):
    module = _module()
    monkeypatch.setattr("raven.home.get_lane_dir", lambda: tmp_path)
    monkeypatch.setattr(module, "ephemeral_lane", lambda: False)
    stalled = SimpleNamespace(inflight_io={object()})
    monkeypatch.setattr(module, "RETIRED", [stalled])
    cfg = SimpleNamespace(sessions=SessionsConfig(auto_resume=False))
    life = SimpleNamespace(handle=object(), activation_token="t", epoch=1)
    monkeypatch.setattr(module, "drain_retired", lambda timeout=5.0: _raise_timeout())
    with pytest.raises(TimeoutError):
        await module.schedule_session_resume(SimpleNamespace(), lambda r: None, lifecycle=life, config=cfg,
                                             is_lane_busy=lambda k: False)


async def _raise_timeout():
    raise TimeoutError


@pytest.mark.asyncio
async def test_deliver_text_save_waits_for_recovery_notice(tmp_path):
    import threading

    store, agent, _ = _setup(tmp_path)
    session = agent.sessions.get_or_create("tui:c")
    release, started = threading.Event(), threading.Event()
    original = store._notice

    def slow(*a, **k):
        started.set()
        release.wait(5)
        return original(*a, **k)

    store._notice = slow

    async def recover():
        async with store.session_lock("tui:c"):
            await store.notify(agent, session, {"turn_id": "turn-1"}, "resumed")

    async def deliver():  # what deliver_text does under the gate
        async with store.session_lock("tui:c"):
            s = agent.sessions.get_or_create("tui:c")
            s.record({"role": "assistant", "content": "delivered"})
            agent.sessions.save(s)

    rec = asyncio.create_task(recover())
    await asyncio.to_thread(started.wait, 2)
    dlv = asyncio.create_task(deliver())
    await asyncio.sleep(0.1)
    assert not dlv.done()
    release.set()
    await rec
    await dlv
    final = agent.sessions.get_or_create("tui:c")
    assert any(r.get("turn_ended", {}).get("status") == "resumed" for r in final.messages)
    assert final.messages[-1]["content"] == "delivered"


@pytest.mark.asyncio
async def test_recovery_skips_a_session_with_a_live_turn_on_any_scheduler(tmp_path):
    store, agent, _ = _setup(tmp_path)
    store.enter_turn("tui:c")  # a runtime-submitted turn in this process is inside process_message
    submitted = []
    await store.recover(agent, lambda r: submitted.append(r), is_lane_busy=lambda k: False, epoch=1)
    assert submitted == []
    session = agent.sessions.get_or_create("tui:c")
    assert not any("turn_ended" in r for r in session.messages)  # no notice clobbering the live turn
    await store._quarantine(agent, session, store.scan()[0], lambda k: False)
    assert not any("turn_ended" in r for r in agent.sessions.get_or_create("tui:c").messages)
    store.leave_turn("tui:c")
    assert not store.is_in_flight("tui:c")


@pytest.mark.asyncio
async def test_in_flight_count_returns_to_zero_when_a_turn_raises(tmp_path):
    from raven.agent.loop.turn_path import _TurnLeave

    store, _, _ = _setup(tmp_path)
    holder = [_TurnLeave(store, "tui:c")]
    store.enter_turn("tui:c")
    store.enter_turn("tui:c")  # a second origin (subagent) on the same key
    try:
        raise RuntimeError("turn failed")
    except RuntimeError:
        holder.pop().release()  # the wrapper's finally
    assert store.is_in_flight("tui:c")
    store.leave_turn("tui:c")
    assert not store.is_in_flight("tui:c")


def test_mid_turn_gate_release_keeps_the_in_flight_count_until_the_wrapper_finally(tmp_path):
    import asyncio as _a
    from raven.agent.loop.turn_path import _TurnLeave

    store, _, _ = _setup(tmp_path)
    store.enter_turn("tui:c")
    holder = [_a.Lock(), _TurnLeave(store, "tui:c")]
    for held in [h for h in holder if not isinstance(h, _TurnLeave)]:
        holder.remove(held)
    assert store.is_in_flight("tui:c")
    holder.pop().release()
    assert not store.is_in_flight("tui:c")
