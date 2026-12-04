"""Regression tests for idle ACP worker resource reclamation."""

import asyncio
import time

import pytest

from raven.acp_client import protocol
from raven.acp_client.pool import AcpConnectionPool, _Connection, _SessionElicitors, _SessionRouter

_BUDGET = 60.0
_REOPENS = {"agentCapabilities": {"loadSession": True}}
_REPORTS_RESIDENT = {"agentCapabilities": {"loadSession": True, "_meta": {"raven.residentWork": True}}}


class _Worker:
    def __init__(self) -> None:
        self.name = "agent"
        self.alive = True
        self.busy = False
        self.idle_seconds = 2 * _BUDGET

    async def close(self) -> None:
        self.alive = False


def _hold(pool, cwd, worker, *, initialize=None, session_id=None):
    router = _SessionRouter(worker.name)
    if session_id is not None:
        router.seen.add(session_id)
    connection = _Connection(worker, router, _SessionElicitors(worker.name), initialize=initialize)
    connection.leased_at = time.monotonic() - 2 * _BUDGET
    pool._connections.setdefault(worker.name, {})[("", cwd, 0)] = connection
    return connection


async def test_idle_workers_close_in_parallel_without_reaping_live_sessions():
    pool = AcpConnectionPool()
    started = set()
    all_started = asyncio.Event()

    class IdleWorker(_Worker):
        async def close(self) -> None:
            started.add(self)
            if len(started) == 4:
                all_started.set()
            await all_started.wait()
            await super().close()

    idle_workers = [IdleWorker() for _ in range(4)]
    for index, worker in enumerate(idle_workers):
        _hold(pool, f"idle-{index}", worker)

    pinned = _hold(pool, "non-reopening", _Worker(), session_id="retained")
    active = _hold(pool, "active", _Worker(), initialize=_REOPENS, session_id="active")
    busy = _hold(pool, "busy", _Worker(), initialize=_REOPENS)
    busy.client.busy = True

    async with active.session_lock("active"):
        assert await asyncio.wait_for(pool.close_idle(_BUDGET), timeout=2) == ["agent"] * 4

    assert all(not worker.alive for worker in idle_workers)
    assert pool.live("agent") == [pinned, active, busy]


async def test_one_teardown_failure_does_not_prevent_later_reclamation():
    pool = AcpConnectionPool()

    class FailingWorker(_Worker):
        async def close(self) -> None:
            raise RuntimeError("failed to close")

    _hold(pool, "broken", FailingWorker())
    later_worker = _Worker()
    _hold(pool, "later", later_worker)

    with pytest.raises(RuntimeError, match="failed to close"):
        await pool.close_idle(_BUDGET)

    assert not later_worker.alive
    assert not pool.connections("agent")


@pytest.mark.parametrize("activity", ["request", "turn"])
async def test_work_started_during_resident_probe_prevents_teardown(activity):
    pool = AcpConnectionPool()

    class ReportingWorker(_Worker):
        async def request(self, method, params, *, timeout):
            assert method == protocol.RESIDENT_WORK_METHOD
            if activity == "request":
                self.busy = True
            else:
                await connection.session_lock("live").acquire()
            return {"resident": False}

    worker = ReportingWorker()
    connection = _hold(pool, "residents", worker, initialize=_REPORTS_RESIDENT, session_id="live")

    assert await pool.close_idle(_BUDGET) == []
    assert pool.live("agent") == [connection]
