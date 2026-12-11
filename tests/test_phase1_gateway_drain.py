"""SG-9: standby role, SIGBREAK, and gateway.drain_status/demote/promote RPCs."""

import asyncio
import os
import signal

import pytest
import typer
from types import SimpleNamespace
from typer.testing import CliRunner

# Cold lock/fsync/import reads on Windows count as idle time, not test waiting.
pytestmark = pytest.mark.slow


@pytest.fixture
def lane(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    for name in ("RAVEN_CONFIG_READONLY", "RAVEN_GATEWAY_ROLE"):
        monkeypatch.delenv(name, raising=False)
    from raven.config.readonly import set_config_readonly
    from raven.proactive_engine.schedulers import tick_ledger

    tick_ledger._epoch = 0
    yield tmp_path
    from raven.acp_client import remote

    set_config_readonly(None)
    os.environ.pop("RAVEN_GATEWAY_ROLE", None)
    remote.staying()
    tick_ledger._epoch = 0
    tick_ledger.resume_claims(epoch=0)


class _Dispatcher:
    def __init__(self):
        self.handlers = {}

    def register(self, name, handler):
        self.handlers[name] = handler


def _lifecycle(lane, role="active", quiesce_ok=True, snapshot=None, activate=None, detach=None):
    from raven.gateway import lock
    from raven.gateway.lifecycle import GatewayLifecycle

    async def quiesce(_grace):
        return quiesce_ok

    async def _noop():
        pass

    return GatewayLifecycle(
        role=role, handle=lock.acquire(now=1) if role == "active" else None,
        snapshot=lambda: snapshot or {"active_turns": 0, "local_dags": 0},
        roots=lambda: [lane / "lane"], quiesce=quiesce, activate=activate or _noop, detach=detach,
    )


def test_role_flag_exists():
    from raven.cli.gateway_commands import register

    import re

    app = typer.Typer()
    register(app)
    out = CliRunner().invoke(app, ["gateway", "--help"]).output
    assert "--role" in re.sub(r"\[[0-9;]*m", "", out)


def test_standby_holds_no_lock_pauses_claims_and_is_readonly(lane):
    from raven.config.readonly import is_config_readonly
    from raven.gateway import lock
    from raven.gateway.lifecycle import set_gateway_role
    from raven.proactive_engine.schedulers import tick_ledger

    lc = _lifecycle(lane, role="standby")
    set_gateway_role("standby")
    assert lc.handle is None
    assert not tick_ledger.autonomous_schedules_enabled()
    assert is_config_readonly()
    lock.acquire(now=1).close()  # the active owner is unaffected by a standby


def test_standby_rejects_lock_handle(lane):
    from raven.gateway import lock
    from raven.gateway.lifecycle import GatewayLifecycle

    handle = lock.acquire(now=1)
    try:
        with pytest.raises(ValueError):
            GatewayLifecycle(role="standby", handle=handle, snapshot=dict, roots=list, quiesce=None, activate=None)
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_sigbreak_handler_installed_and_stops(monkeypatch):
    from raven.gateway.lifecycle import install_shutdown_signals

    handlers = {}
    monkeypatch.setattr(signal, "SIGBREAK", 21, raising=False)
    monkeypatch.setattr(signal, "signal", lambda n, cb: handlers.setdefault(n, cb))
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *a: (_ for _ in ()).throw(NotImplementedError()))
    stopped = asyncio.Event()
    restore = install_shutdown_signals(loop, stopped.set)
    try:
        assert 21 in handlers and signal.SIGTERM in handlers
        handlers[21](21, None)
        await asyncio.sleep(0)
        assert stopped.is_set()
    finally:
        restore()


def test_shutdown_grace_floor():
    from raven.config.schema import GatewayConfig

    assert GatewayConfig(shutdown_grace=10).shutdown_grace == 10  # old configs stay valid
    assert GatewayConfig().shutdown_grace >= 30.0


@pytest.mark.asyncio
async def test_rpcs_drain_status_demote_promote_epoch(lane):
    from raven.config.readonly import is_config_readonly
    from raven.gateway import lock
    from raven.rpc.control import register_control_methods
    from raven.rpc.errors import RpcError
    from raven.proactive_engine.schedulers import tick_ledger

    (lane / "lane" / "watch_work").mkdir(parents=True)
    (lane / "lane" / "watch_work" / "w.json").write_text('{"status": "running"}')
    lc = _lifecycle(lane, snapshot={"active_turns": 1, "local_dags": 2})
    d = _Dispatcher()
    register_control_methods(d, channel_manager=None, lifecycle=lc)  # the one canonical registration path
    assert {"gateway.drain_status", "gateway.demote", "gateway.promote"} <= set(d.handlers)
    try:
        st = await d.handlers["gateway.drain_status"]({})
        assert st["role"] == "active" and st["holds_lock"] and st["epoch"] == 1
        assert st["active_turns"] == 1 and st["local_dags"] == 2 and st["watch_work"] == 1
        assert st["drained"] is False

        down = await d.handlers["gateway.demote"]({})
        assert down["ok"] and down["role"] == "standby" and not down["holds_lock"]
        assert lock.read_status(now=2) is None
        assert is_config_readonly() and not tick_ledger.autonomous_schedules_enabled()

        up = await d.handlers["gateway.promote"]({})
        assert up["ok"] and up["role"] == "active" and up["epoch"] == 2
        assert not is_config_readonly() and tick_ledger.autonomous_schedules_enabled()

        await d.handlers["gateway.demote"]({})
        assert (await d.handlers["gateway.promote"]({"epoch": 3}))["epoch"] == 3
        await d.handlers["gateway.demote"]({})
        with pytest.raises(RpcError, match="epoch"):
            await d.handlers["gateway.promote"]({"epoch": 9})
    finally:
        lc.close()


@pytest.mark.asyncio
async def test_demote_leaves_remote_agents_running(lane):
    from raven.acp_client import remote

    lc = _lifecycle(lane)
    try:
        assert (await lc.demote())["ok"]
        assert remote.leaving()
        await lc.promote()
        assert not remote.leaving()
    finally:
        lc.close()
        remote.staying()


@pytest.mark.asyncio
async def test_demote_busy_keeps_lock(lane):
    from raven.gateway import lock

    lc = _lifecycle(lane, quiesce_ok=False)
    try:
        r = await lc.demote()
        assert r["ok"] is False and r["reason"] == "busy"
        assert lock.read_status(now=2) is not None
    finally:
        lc.close()


class _StrictDispatcher(_Dispatcher):
    def register(self, name, handler):
        if name in self.handlers:
            raise ValueError(f"duplicate {name}")
        super().register(name, handler)


def test_gateway_registration_has_no_duplicate_methods(lane):
    from raven.rpc.control import register_control_methods

    d = _StrictDispatcher()
    register_control_methods(d, channel_manager=None, lifecycle=_lifecycle(lane))
    assert "gateway.promote" in d.handlers
    import raven.cli.gateway_commands as gc
    import inspect

    assert "register_lifecycle_methods" not in inspect.getsource(gc)


@pytest.mark.asyncio
async def test_standby_promote_releases_readonly_and_starts_schedulers(lane):
    from raven.config.readonly import is_config_readonly
    from raven.gateway.lifecycle import set_gateway_role
    from raven.proactive_engine.schedulers import tick_ledger

    seen = {}

    async def activate():
        seen["enabled"] = tick_ledger.autonomous_schedules_enabled()
        seen["published"] = True  # the gateway's _activate publishes the endpoint here

    lc = _lifecycle(lane, role="standby", activate=activate)
    set_gateway_role("standby")
    assert is_config_readonly()
    try:
        up = await lc.promote()
        assert up["role"] == "active"
        assert seen == {"enabled": True, "published": True}  # claims resume BEFORE start()
        assert not is_config_readonly()
    finally:
        lc.close()


@pytest.mark.asyncio
async def test_promote_keeps_explicit_readonly_env(lane, monkeypatch):
    from raven.config.readonly import is_config_readonly
    from raven.gateway.lifecycle import set_gateway_role

    monkeypatch.setenv("RAVEN_CONFIG_READONLY", "1")
    set_gateway_role("active")
    assert is_config_readonly()


@pytest.mark.asyncio
async def test_demote_detaches_remote_runs_and_reports_page_questions(lane):
    calls = []

    async def detach():
        calls.append("detach")

    lc = _lifecycle(
        lane, detach=detach,
        snapshot={"active_turns": 0, "local_dags": 3, "page_questions": 2, "any_turn_in_flight": 1},
    )
    try:
        st = await lc.drain_status()
        assert st["page_questions"] == 2 and st["local_dags"] == 3 and not st["drained"]
        await lc.demote()
        assert calls == ["detach"]
    finally:
        lc.close()


def test_drain_status_result_accepts_page_fields():
    from raven.rpc.control import DrainStatusResult

    r = DrainStatusResult(
        role="active", epoch=1, active_turns=0, local_dags=0, page_questions=1, any_turn_in_flight=0,
        watch_work=0, remote_runs=0, dag_store=0, drained=False, holds_lock=True,
    )
    assert r.page_questions == 1


@pytest.mark.asyncio
async def test_oncall_watcher_idles_on_standby_then_ticks_after_promote(lane, monkeypatch):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents/raven-oncall/plugins/oncall-flow"))
    from oncall_flow.watcher import OpsEventWatcher
    from raven.gateway.lifecycle import set_gateway_role

    ticks = []
    w = OpsEventWatcher(SimpleNamespace(campaign_dirs=lambda: []), poll_interval=0.05)

    async def tick():
        ticks.append(1)
        return []

    monkeypatch.setattr(w, "tick", tick)
    lc = _lifecycle(lane, role="standby")
    set_gateway_role("standby")
    await w.start(SimpleNamespace(wake_scheduler=object()))
    try:
        assert w.running  # not dead on a standby boot
        await asyncio.sleep(0.3)
        assert ticks == []
        await lc.promote()
        for _ in range(60):
            if ticks:
                break
            await asyncio.sleep(0.1)
        assert ticks
    finally:
        await w.stop()
        lc.close()


@pytest.mark.asyncio
async def test_demote_drains_markers_before_releasing_lock(tmp_path, monkeypatch):
    """The lock must stay held while marker I/O is still blocked."""
    from raven.gateway import lifecycle as lc

    order, closed = [], []
    gate = asyncio.Event()

    async def quiesce(_):
        return True

    async def drain():
        order.append("drain-start")
        await gate.wait()
        order.append("drain-end")

    class Handle:
        def close(self):
            closed.append(len(order))

    monkeypatch.setattr(lc.lock, "_read_payload", lambda p: SimpleNamespace(epoch=1), raising=False)
    monkeypatch.setattr(lc.lock, "_lock_path", lambda: tmp_path / "gateway.lock", raising=False)
    monkeypatch.setattr(lc, "persisted_work", lambda roots: {}, raising=False)
    monkeypatch.setattr(lc, "checkpoint_wals", lambda roots: None, raising=False)
    life = lc.GatewayLifecycle(
        role="active", handle=Handle(), snapshot=lambda: {}, roots=lambda: [tmp_path],
        quiesce=quiesce, activate=quiesce, checkpoint=lambda: None, drain=drain,
    )
    task = asyncio.create_task(life.demote(grace=0.1))
    await asyncio.sleep(0.05)
    assert order == ["drain-start"] and not closed and life.handle is not None
    gate.set()
    assert (await task)["ok"] is True
    assert closed == [2]


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_resume", [True, False])
async def test_inflight_turn_keeps_fenced_writes_through_demotion(tmp_path, monkeypatch, auto_resume):
    """An admitted turn's marker/tool writes succeed until it quiesces; only then is the token revoked."""
    from raven.config.raven import SessionsConfig
    from raven.gateway import lifecycle as lc
    from raven.gateway.session_resume import (
        ActiveTurnStore, pause_session_resume, schedule_session_resume, stop_session_recovery,
    )

    monkeypatch.setattr(lc.lock, "_read_payload", lambda p: SimpleNamespace(epoch=1), raising=False)
    monkeypatch.setattr(lc.lock, "_lock_path", lambda: tmp_path / "gateway.lock", raising=False)
    monkeypatch.setattr(lc, "persisted_work", lambda roots: {}, raising=False)
    monkeypatch.setattr("raven.home.get_lane_dir", lambda: tmp_path)
    agent = SimpleNamespace()
    cfg = SimpleNamespace(sessions=SessionsConfig(auto_resume=auto_resume))
    turn_done, results = asyncio.Event(), []
    box = {}

    async def quiesce(_):
        await turn_done.wait()  # quiescence == the in-flight turn finished
        return True

    async def noop():
        return None

    async def detach():
        await stop_session_recovery(agent)

    async def drain():
        await pause_session_resume(agent, epoch=1)

    life = lc.GatewayLifecycle(
        role="active", handle=type("H", (), {"close": lambda s: None})(), snapshot=lambda: {},
        roots=lambda: [tmp_path], quiesce=quiesce, activate=noop, checkpoint=lambda: None,
        detach=detach, drain=drain,
    )
    box["life"] = life
    await schedule_session_resume(agent, lambda r: None, lifecycle=life, config=cfg, is_lane_busy=lambda k: False)
    store = getattr(agent, "_active_turn_store", None)
    assert (store is not None) is auto_resume

    async def turn():
        # Mid-turn marker/tool operations while demotion is under way.
        await asyncio.sleep(0.05)
        if store is not None:
            await store.io(store.mark_tool_dispatched, "tui:c")
            results.append("tool-marked")
        turn_done.set()

    t = asyncio.create_task(turn())
    down = await life.demote(grace=0.1)
    await t
    assert down["ok"] is True
    assert results == (["tool-marked"] if auto_resume else [])
    assert life.activation_token == ""


@pytest.mark.asyncio
async def test_promote_after_timed_out_demote_keeps_the_live_turns_fence(tmp_path, monkeypatch):
    from raven.config.raven import SessionsConfig
    from raven.gateway import lifecycle as lc
    from raven.gateway.session_resume import schedule_session_resume

    monkeypatch.setattr(lc.lock, "_read_payload", lambda p: SimpleNamespace(epoch=1), raising=False)
    monkeypatch.setattr(lc.lock, "_lock_path", lambda: tmp_path / "gateway.lock", raising=False)
    monkeypatch.setattr(lc, "persisted_work", lambda roots: {}, raising=False)
    monkeypatch.setattr("raven.home.get_lane_dir", lambda: tmp_path)
    agent = SimpleNamespace()
    cfg = SimpleNamespace(sessions=SessionsConfig(auto_resume=True))

    async def never(_):
        return False  # the live turn outlives the demotion: quiesce times out

    async def noop():
        return None

    life = lc.GatewayLifecycle(
        role="active", handle=type("H", (), {"close": lambda s: None})(), snapshot=lambda: {},
        roots=lambda: [tmp_path], quiesce=never, activate=noop, checkpoint=lambda: None,
    )
    await schedule_session_resume(agent, lambda r: None, lifecycle=life, config=cfg, is_lane_busy=lambda k: False)
    store = agent._active_turn_store
    from raven.spine import ChatType, Origin, Source, TurnRequest

    store.write_running(TurnRequest(origin=Origin.USER, source=Source("tui", "c", "u", ChatType.DM, surface="web"),
                                    conversation="tui:c", text="x", turn_id="t1"))
    token = life.activation_token
    assert (await life.demote(grace=0.1))["ok"] is False
    assert (await life.promote())["ok"] is True
    assert life.activation_token == token
    await schedule_session_resume(agent, lambda r: None, lifecycle=life, config=cfg, is_lane_busy=lambda k: True)
    assert agent._active_turn_store is store
    await store.io(store.mark_tool_dispatched, "tui:c")  # the surviving turn's write still lands
    assert store.scan()[0]["tool_dispatched"] is True
    await store.pause(epoch=1)


@pytest.mark.asyncio
async def test_failed_promote_after_timed_out_demote_keeps_the_fence(tmp_path, monkeypatch):
    from raven.gateway import lifecycle as lc

    monkeypatch.setattr(lc.lock, "_read_payload", lambda p: SimpleNamespace(epoch=1), raising=False)
    monkeypatch.setattr(lc.lock, "_lock_path", lambda: tmp_path / "gateway.lock", raising=False)
    monkeypatch.setattr(lc, "persisted_work", lambda roots: {}, raising=False)

    async def never(_):
        return False

    async def broken():
        raise RuntimeError("activation failed")

    life = lc.GatewayLifecycle(
        role="active", handle=type("H", (), {"close": lambda s: None})(), snapshot=lambda: {},
        roots=lambda: [tmp_path], quiesce=never, activate=broken, checkpoint=lambda: None,
    )
    token = life.activation_token
    assert (await life.demote(grace=0.1))["ok"] is False
    with pytest.raises(RuntimeError):
        await life.promote()
    assert life.handle is not None and life.activation_token == token


@pytest.mark.asyncio
async def test_reload_drain_timeout_aborts_the_swap_and_keeps_the_old_store(tmp_path, monkeypatch):
    from raven.gateway.session_resume import ActiveTurnStore, pause_session_resume
    import threading

    store = ActiveTurnStore(tmp_path / "a", activation_token="t", is_owner=lambda: True)
    agent = SimpleNamespace(_active_turn_store=store)
    gate = threading.Event()
    task = asyncio.create_task(store.io(gate.wait, 10))
    await asyncio.sleep(0.05)
    real_wait = asyncio.wait

    async def fast(tasks, timeout=None, **k):
        return await real_wait(tasks, timeout=0.05, **k)

    monkeypatch.setattr(asyncio, "wait", fast)
    with pytest.raises(TimeoutError):
        await pause_session_resume(agent, epoch=1)
    assert agent._active_turn_store is store  # not detached: the swap is aborted before replacement
    gate.set()
    await task


@pytest.mark.asyncio
async def test_failed_fresh_promote_keeps_token_while_an_admitted_turn_runs(tmp_path, monkeypatch):
    from raven.gateway import lifecycle as lc

    monkeypatch.setattr(lc.lock, "acquire", lambda **k: type("H", (), {"close": lambda s: None})(), raising=False)
    monkeypatch.setattr(lc.lock, "_read_payload", lambda p: SimpleNamespace(epoch=2), raising=False)
    monkeypatch.setattr(lc.lock, "_lock_path", lambda: tmp_path / "l", raising=False)
    monkeypatch.setattr(lc, "persisted_work", lambda roots: {}, raising=False)
    stopped = []

    async def busy(_):
        return False  # an admitted turn is still running

    async def broken():
        raise RuntimeError("activation failed")

    async def pause():
        stopped.append("admission")

    life = lc.GatewayLifecycle(role="standby", handle=None, snapshot=lambda: {}, roots=lambda: [tmp_path],
                               quiesce=busy, activate=broken, deactivate=pause)
    with pytest.raises(RuntimeError):
        await life.promote()
    assert stopped == ["admission"] and life.activation_token  # fence survives the live turn


@pytest.mark.asyncio
async def test_admission_is_sealed_until_activation_finishes(tmp_path, monkeypatch):
    import os

    from raven.gateway import lifecycle as lc

    monkeypatch.setattr(lc.lock, "acquire", lambda **k: type("H", (), {"close": lambda s: None})(), raising=False)
    monkeypatch.setattr(lc.lock, "_read_payload", lambda p: SimpleNamespace(epoch=2), raising=False)
    monkeypatch.setattr(lc.lock, "_lock_path", lambda: tmp_path / "l", raising=False)
    monkeypatch.setattr(lc, "persisted_work", lambda roots: {}, raising=False)
    monkeypatch.setattr(lc, "checkpoint_wals", lambda roots: None, raising=False)
    seen = {}
    agent = SimpleNamespace(_active_turn_store=None)

    async def activate():
        seen["role"] = os.environ["RAVEN_GATEWAY_ROLE"]
        seen["sealed"] = os.environ.get("RAVEN_ADMISSION_SEALED")
        agent._active_turn_store = object()

    async def quiet(_):
        return True

    life = lc.GatewayLifecycle(role="standby", handle=None, snapshot=lambda: {}, roots=lambda: [tmp_path],
                               quiesce=quiet, activate=activate)
    await life.promote()
    assert seen["role"] == "active" and seen["sealed"] == "1"  # the scheduler rejects submits while sealed
    assert os.environ["RAVEN_GATEWAY_ROLE"] == "active" and agent._active_turn_store is not None
    assert "RAVEN_ADMISSION_SEALED" not in os.environ


@pytest.mark.asyncio
async def test_recovery_starts_only_after_admission_opens(tmp_path, monkeypatch):
    import os

    from raven.gateway import lifecycle as lc

    monkeypatch.setattr(lc.lock, "acquire", lambda **k: type("H", (), {"close": lambda s: None})(), raising=False)
    monkeypatch.setattr(lc.lock, "_read_payload", lambda p: SimpleNamespace(epoch=2), raising=False)
    monkeypatch.setattr(lc.lock, "_lock_path", lambda: tmp_path / "l", raising=False)
    monkeypatch.setattr(lc, "persisted_work", lambda roots: {}, raising=False)
    seen = {}

    async def noop():
        return None

    async def quiet(_):
        return True

    async def started():
        seen["sealed"] = os.environ.get("RAVEN_ADMISSION_SEALED")

    life = lc.GatewayLifecycle(role="standby", handle=None, snapshot=lambda: {}, roots=lambda: [tmp_path],
                               quiesce=quiet, activate=noop, on_active=started)
    await life.promote()
    assert seen["sealed"] is None  # recovery's submit would be accepted
