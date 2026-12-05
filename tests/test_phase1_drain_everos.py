"""Focused config, dependency lifecycle, and gateway handoff regression tests."""

import asyncio
import json
import signal

import pytest


@pytest.fixture
def lane(tmp_path, monkeypatch):
    from raven.config import write_gate
    from raven.proactive_engine.schedulers import tick_ledger

    tick_ledger.reset_for_tests()
    write_gate.set_config_readonly(None)
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    monkeypatch.delenv("RAVEN_CONFIG_READONLY", raising=False)
    monkeypatch.delenv("RAVEN_GATEWAY_ROLE", raising=False)
    monkeypatch.delenv("RAVEN_MANAGED_BY", raising=False)
    monkeypatch.delenv("RAVEN_EVEROS_MODE", raising=False)
    try:
        yield tmp_path
    finally:
        tick_ledger.reset_for_tests()
        write_gate.set_config_readonly(None)


def test_lane_lock_epoch_increments_and_rejects_stale_owner(lane):
    from raven.gateway import lock

    first = lock.acquire(now=1)
    try:
        assert lock.read_status(now=1).epoch == 1
        with pytest.raises(lock.GatewayAlreadyRunningError):
            lock.acquire(now=2)
    finally:
        first.close()
    with pytest.raises(ValueError, match="epoch"):
        lock.acquire(now=2, epoch=1)
    second = lock.acquire(now=3, epoch=2)
    try:
        assert lock.read_status(now=3).epoch == 2
    finally:
        second.close()


def test_drain_inventory_includes_persisted_remote_work(lane):
    from raven.gateway.lifecycle import persisted_work

    root = lane / "lane"
    (root / "machines" / "runs").mkdir(parents=True)
    (root / "machines" / "runs" / "remote.json").write_text('{"task": "remote"}')
    (root / "watch_work").mkdir()
    (root / "watch_work" / "watch.json").write_text('{"status": "running"}')
    nodes = root / "sessions" / "tui" / "chat" / "subagents"
    nodes.mkdir(parents=True)
    (nodes / "nodes.json").write_text(
        json.dumps({"nodes": {"live": {"status": "running", "run_id": "dag"},
                              "done": {"status": "completed"}}})
    )
    result = persisted_work([root])
    assert result == {"watch_work": 1, "remote_runs": 1, "dag_store": 1}


@pytest.mark.asyncio
async def test_demote_checkpoints_before_release_and_promotes_next_epoch(lane):
    from raven.gateway import lock
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.proactive_engine.schedulers import tick_ledger

    events = []

    async def quiesce(grace):
        events.append("quiesce")
        return True

    async def activate():
        events.append("activate")

    def checkpoint():
        assert lock.read_status(now=1) is not None
        events.append("checkpoint")

    lifecycle = GatewayLifecycle(
        role="active", handle=lock.acquire(now=1), snapshot=lambda: {"active_turns": 0, "local_dags": 0},
        roots=lambda: [lane / "lane"], quiesce=quiesce, activate=activate, checkpoint=checkpoint,
    )
    try:
        assert (await lifecycle.demote())["ok"]
        assert events == ["quiesce", "checkpoint"]
        assert lock.read_status(now=2) is None
        assert not tick_ledger.autonomous_schedules_enabled()
        assert (await lifecycle.promote(epoch=2))["epoch"] == 2
        assert events[-1] == "activate"
        assert tick_ledger.autonomous_schedules_enabled()
    finally:
        lifecycle.close()
        tick_ledger.resume_claims(epoch=2)


@pytest.mark.asyncio
async def test_demote_busy_keeps_lock_and_claims_paused(lane):
    from raven.gateway import lock
    from raven.gateway.lifecycle import GatewayLifecycle

    async def busy(grace):
        return False

    async def activate():
        pass

    lifecycle = GatewayLifecycle(
        role="active", handle=lock.acquire(now=1), snapshot=lambda: {"active_turns": 1, "local_dags": 0},
        roots=lambda: [], quiesce=busy, activate=activate,
    )
    try:
        result = await lifecycle.demote()
        assert result["ok"] is False
        assert result["reason"] == "busy"
        assert lock.read_status(now=2) is not None
    finally:
        lifecycle.close()


@pytest.mark.asyncio
async def test_sigbreak_schedules_graceful_stop(monkeypatch):
    from raven.gateway.lifecycle import install_shutdown_signals

    handlers = {}
    monkeypatch.setattr(signal, "SIGBREAK", 21, raising=False)
    monkeypatch.setattr(signal, "signal", lambda number, callback: handlers.setdefault(number, callback))
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *args: (_ for _ in ()).throw(NotImplementedError()))
    stopped = asyncio.Event()
    restore = install_shutdown_signals(loop, stopped.set)
    try:
        handlers[21](21, None)
        await asyncio.sleep(0)
        assert stopped.is_set()
    finally:
        restore()
