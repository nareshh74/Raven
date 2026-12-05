"""Regression tests for recall backoff and probe isolation."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from raven_everos import backend as mod
from raven_everos.backend import EverosBackend, ServiceState
from raven_everos.server import ProbeVerdict


def make_backend(adapter):
    ctx = MagicMock()
    ctx.config = {"base_url": "http://localhost:18791"}
    ctx.services.agent_id = "default"
    ctx.services.user_id = "default"
    return EverosBackend(ctx, adapter=adapter)


@pytest.mark.asyncio
async def test_backoff_health_cannot_reset_and_success_resets(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    adapter = MagicMock()
    adapter.search = AsyncMock(side_effect=httpx.ReadTimeout("hung"))
    backend = make_backend(adapter)
    for delay in (10, 30, 60, 300, 300):
        await backend.recall("q", user_id="u", top_k=5)
        assert backend._recall_retry_at == now[0] + delay
        calls = adapter.search.await_count
        backend._apply_probe(ProbeVerdict.OK)
        await backend.recall("q", user_id="u", top_k=5)
        assert adapter.search.await_count == calls
        now[0] = backend._recall_retry_at
    adapter.search.side_effect = None
    adapter.search.return_value = None
    backend._apply_probe(ProbeVerdict.OK)
    await backend.recall("q", user_id="u", top_k=5)
    assert backend._recall_failures == 0
    adapter.search.side_effect = httpx.ReadTimeout("again")
    await backend.recall("q", user_id="u", top_k=5)
    assert backend._recall_retry_at == now[0] + 10


@pytest.mark.asyncio
async def test_only_one_canary_and_cancellation_releases_it(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    adapter = MagicMock()
    adapter.search = AsyncMock(side_effect=httpx.ReadTimeout("hung"))
    backend = make_backend(adapter)
    await backend.recall("q", user_id="u", top_k=5)
    backend._apply_probe(ProbeVerdict.OK)
    now[0] = backend._recall_retry_at
    started, release = asyncio.Event(), asyncio.Event()

    async def search(**kwargs):
        started.set()
        await release.wait()
        return None

    adapter.search.side_effect = search
    task = asyncio.create_task(backend.recall("q", user_id="u", top_k=5))
    await started.wait()
    calls = adapter.search.await_count
    assert await backend.recall("q", user_id="u", top_k=5) == []
    assert adapter.search.await_count == calls
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not backend._recall_canary
    assert backend._recall_failures == 1
    release.set()
    await backend.recall("q", user_id="u", top_k=5)
    assert backend._recall_failures == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
async def test_service_status_opens_breaker(status):
    adapter = MagicMock()
    request = httpx.Request("POST", "http://localhost/search")
    adapter.search = AsyncMock(side_effect=httpx.HTTPStatusError("error", request=request, response=httpx.Response(status, request=request)))
    backend = make_backend(adapter)
    await backend.recall("q", user_id="u", top_k=5)
    await backend.recall("q", user_id="u", top_k=5)
    assert adapter.search.await_count == 1
    assert backend._recall_failures == 1


@pytest.mark.asyncio
async def test_failed_canary_request_advances_backoff(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    adapter = MagicMock()
    adapter.search = AsyncMock(side_effect=httpx.ReadTimeout("hung"))
    backend = make_backend(adapter)
    await backend.recall("q", user_id="u", top_k=5)
    backend._apply_probe(ProbeVerdict.OK)
    now[0] = backend._recall_retry_at
    request = httpx.Request("POST", "http://localhost/search")
    adapter.search.side_effect = httpx.HTTPStatusError("invalid", request=request, response=httpx.Response(422, request=request))
    await backend.recall("bad", user_id="u", top_k=5)
    assert backend._recall_failures == 2
    assert backend._recall_retry_at == now[0] + 30
    adapter.search.side_effect = None
    adapter.search.return_value = None
    await backend.recall("valid", user_id="u", top_k=5)
    assert backend._recall_failures == 2
    now[0] = backend._recall_retry_at
    await backend.recall("valid", user_id="u", top_k=5)
    assert backend._recall_failures == 0


@pytest.mark.asyncio
async def test_probe_executor_limits_workers_after_cancellation(monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    calls = []

    def probe(_url):
        calls.append(1)
        if len(calls) == 2:
            loop.call_soon_threadsafe(started.set)
        release.wait(timeout=5)
        return ProbeVerdict.OK

    monkeypatch.setattr("raven_everos.server.probe_health", probe)
    backend = make_backend(MagicMock())
    tasks = [asyncio.create_task(backend._probe_once()) for _ in range(2)]
    try:
        await asyncio.wait_for(started.wait(), 2)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await backend._probe_once()
        assert len(calls) == 2
    finally:
        release.set()
        await backend.stop()


@pytest.mark.asyncio
async def test_stop_cancels_probe_shuts_pool_and_rejects_late_work(monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()

    def probe(_url):
        loop.call_soon_threadsafe(started.set)
        try:
            release.wait(timeout=5)
            return ProbeVerdict.OK
        finally:
            finished.set()

    monkeypatch.setattr("raven_everos.server.probe_health", probe)
    adapter = MagicMock()
    adapter.search = AsyncMock()
    backend = make_backend(adapter)
    backend._state = ServiceState.UNRESPONSIVE
    backend._probe_task = asyncio.create_task(backend._probe_once())
    try:
        await asyncio.wait_for(started.wait(), 2)
        executor = backend._probe_executor
        await backend.stop()
        assert backend._probe_task.cancelled()
        with pytest.raises(RuntimeError, match="shutdown"):
            executor.submit(lambda: None)
        await backend._probe_once()
        assert backend._probe_executor is None
        assert await backend.recall("q", user_id="u", top_k=5) == []
        adapter.search.assert_not_awaited()
    finally:
        release.set()
        assert finished.wait(timeout=2)
    assert backend._state is ServiceState.UNRESPONSIVE


@pytest.mark.asyncio
async def test_stale_success_does_not_close_breaker(monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def search(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            return None
        raise httpx.ReadTimeout("hung")

    adapter = MagicMock()
    adapter.search = AsyncMock(side_effect=search)
    backend = make_backend(adapter)
    stale = asyncio.create_task(backend.recall("old", user_id="u", top_k=5))
    await started.wait()
    await backend.recall("q", user_id="u", top_k=5)
    release.set()
    await stale
    assert backend._recall_failures == 1


@pytest.mark.asyncio
async def test_backoff_expiry_requires_health_readiness(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    adapter = MagicMock()
    adapter.search = AsyncMock(side_effect=httpx.ReadTimeout("hung"))
    backend = make_backend(adapter)
    monkeypatch.setattr(backend, "_kick_probe", lambda: None)
    await backend.recall("q", user_id="u", top_k=5)
    now[0] = backend._recall_retry_at
    await backend.recall("q", user_id="u", top_k=5)
    assert adapter.search.await_count == 1
    backend._apply_probe(ProbeVerdict.OK)
    adapter.search.side_effect = None
    adapter.search.return_value = None
    await backend.recall("q", user_id="u", top_k=5)
    assert adapter.search.await_count == 2
    assert backend._recall_failures == 0


@pytest.mark.asyncio
async def test_store_breaker_skips_writes_then_recovers(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
    adapter = MagicMock()
    adapter.memorize = AsyncMock(side_effect=httpx.ReadTimeout("hung"))
    backend = make_backend(adapter)
    backend._state = ServiceState.READY
    backend._flush_every_turns = 2
    msgs = [{"role": "user", "content": "hi"}]
    assert await backend.store("s", msgs) is False
    assert backend._store_retry_at == now[0] + 10
    backend._state = ServiceState.READY
    calls = adapter.memorize.await_count
    turn_counts = backend._turn_counts.copy()
    last_is_final = backend._last_is_final.copy()
    assert await backend.store("s", msgs) is False
    assert adapter.memorize.await_count == calls  # skipped while open
    assert backend._turn_counts == turn_counts
    assert backend._last_is_final == last_is_final
    now[0] += 10
    adapter.memorize.side_effect = None
    backend._state = ServiceState.READY
    assert await backend.store("s", msgs) is True
    assert backend._store_failures == 0
    assert backend._turn_counts["s"] == turn_counts["s"] + 1
    assert adapter.memorize.call_args.kwargs["is_final"] is True
