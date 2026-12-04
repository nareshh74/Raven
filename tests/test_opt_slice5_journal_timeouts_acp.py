"""Focused regression tests for Slice 5 optimizations (journal, HTTP timeouts, ACP pool/agent)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from raven.acp_client import acp_agent as acp_agent_mod
from raven.acp_client import journal as journal_mod
from raven.acp_client import pool as pool_mod
from raven.acp_client.journal import FrameJournal
from raven.acp_client.pool import AcpConnectionPool, _Connection, _SessionElicitors, _SessionRouter
from raven.providers.base import GenerationSettings
from raven.providers.binding import ModelBinding
from raven.providers.pool import ProviderPool
from raven.routing import fetcher as fetcher_mod


def test_journal_precomputes_marker_and_batches_flushes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "batch.jsonl"
    j = FrameJournal(path, max_bytes=4096)
    expected_marker = json.dumps({"_type": journal_mod.MARKER, journal_mod._TRUNCATED: 4096}, ensure_ascii=False) + "\n"
    assert j._marker == expected_marker
    assert j._marker_bytes == len(expected_marker.encode("utf-8"))

    flush_count = 0
    real_open = j._open

    def tracked_open():
        handle = real_open()
        if handle is not None and not getattr(handle, "_tracked", False):
            real_flush = handle.flush

            def counting_flush():
                nonlocal flush_count
                flush_count += 1
                return real_flush()

            handle.flush = counting_flush  # type: ignore[method-assign]
            handle._tracked = True  # type: ignore[attr-defined]
        return handle

    monkeypatch.setattr(j, "_open", tracked_open)

    j.note("in", frame={"method": "session/update", "params": {"text": "a"}})
    j.note("in", frame={"method": "session/update", "params": {"text": "b"}})
    assert flush_count == 0
    assert j._buffered_bytes > 0

    j.note("err", text="stderr line")
    assert flush_count == 1
    assert j._buffered_bytes == 0

    j.note("in", frame={"method": "session/update", "params": {"text": "c"}})
    assert flush_count == 1
    j.flush()
    assert flush_count == 2
    assert j._buffered_bytes == 0

    j.note("in", frame={"method": "session/update", "params": {"text": "d"}})
    j.close()
    assert flush_count >= 3

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 5
    assert j.offset == len(path.read_bytes())


def test_journal_flushes_on_truncation_marker(tmp_path: Path) -> None:
    path = tmp_path / "trunc.jsonl"
    j = FrameJournal(path, max_bytes=200)
    for i in range(10):
        j.note("in", frame={"method": "session/update", "params": {"i": i, "pad": "x" * 40}})
    assert j._full is True
    assert j._buffered_bytes == 0
    raw = path.read_bytes()
    assert len(raw) <= 200
    assert raw == path.read_bytes()
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    assert records[-1]["_type"] == journal_mod.MARKER
    assert records[-1][journal_mod._TRUNCATED] == 200
    j.close()


async def test_provider_pool_decision_clients_have_bounded_timeout_and_limits() -> None:
    from raven.config.schema import Config

    pool = ProviderPool(Config())

    class _DummyProvider:
        tls_verify = True

        async def decision_credentials(self) -> tuple[str, dict[str, str]]:
            return "https://example.invalid/v1", {"Authorization": "Bearer tok"}

    binding = ModelBinding(model="gpt-4o-mini", provider=_DummyProvider(), provider_name="openai")
    ctx = await pool.decision_transport(binding)
    client = ctx.client
    assert isinstance(client, httpx.AsyncClient)
    assert client.timeout.connect == 10.0
    assert client.timeout.read == 60.0
    assert client.timeout.write == 10.0
    assert client.timeout.pool == 10.0
    assert pool._decision_clients[True] is client
    await pool.aclose()
    assert client.is_closed
    assert pool._decision_clients == {}


async def test_litellm_verify_off_client_sets_explicit_httpx_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    from raven.providers.litellm_provider import LiteLLMProvider

    provider = LiteLLMProvider(
        api_key="test-key",
        api_base="https://local-proxy.invalid/v1",
        default_model="openai/gpt-4o-mini",
        tls_verify=False,
    )
    provider.generation = GenerationSettings(timeout=90.0, first_byte_timeout=15.0)
    client = provider._prebuilt_openai_client()
    http_client = client._client
    assert isinstance(http_client, httpx.AsyncClient)
    assert http_client.timeout.connect == 15.0
    assert http_client.timeout.read == 90.0
    assert http_client.timeout.write == 15.0
    assert http_client.timeout.pool == 15.0
    await http_client.aclose()


async def test_routing_fetcher_uses_bounded_httpx_client_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        async def __aenter__(self) -> "_FakeClient":
            return self

        async def __aexit__(self, *exc: Any) -> None:
            captured["closed"] = True

    async def _empty_leaderboard(client: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(fetcher_mod.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(fetcher_mod, "fetch_leaderboard", _empty_leaderboard)

    result = await fetcher_mod.build_benchmark_data()
    assert result == {}
    assert captured["closed"] is True
    timeout = captured["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 10.0
    assert timeout.read == fetcher_mod.FETCH_TIMEOUT_S
    assert timeout.write == 10.0
    assert timeout.pool == 10.0
    limits = captured["limits"]
    assert isinstance(limits, httpx.Limits)
    assert limits.max_connections == fetcher_mod.FETCH_CONCURRENCY + 2


async def test_acp_agent_mcp_open_parallelizes_and_cleans_up_on_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = acp_agent_mod.AcpAgentBackend(
        name="agent",
        command=["echo"],
        cwd=None,
        env={},
    )
    backend.mcp_source = SimpleNamespace(executor_provider=None)
    monkeypatch.setattr(acp_agent_mod, "bridge_command", lambda path=None: ["raven", "mcp-bridge"])
    monkeypatch.setattr(backend, "_adapter_path", lambda: "/usr/bin")

    servers = [
        SimpleNamespace(name="s1", config={"url": "http://1"}, scope="a"),
        SimpleNamespace(name="s2", config={"url": "http://2"}, scope="b"),
    ]
    grant = SimpleNamespace(
        granted=servers,
        disabled_tools=(),
        with_endpoints=lambda paths: SimpleNamespace(for_acp=lambda argv: [{"paths": paths, "argv": argv}]),
    )

    started = set()
    both_started = asyncio.Event()
    closed_nodes: list[str] = []

    class _FakeEndpoints:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def open(self, node_id: str, name: str, config: Any, *, http_auth: Any = None) -> str:
            started.add(name)
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=1.0)
            return f"/tmp/{name}"

        async def close(self, node_id: str) -> None:
            closed_nodes.append(node_id)

    async def _fake_auth(name: str, config: Any, *, scope: Any = None) -> str:
        return f"auth-{name}"

    monkeypatch.setattr(acp_agent_mod, "McpEndpoints", _FakeEndpoints)
    monkeypatch.setattr(acp_agent_mod, "_bridged_auth", _fake_auth)

    async with backend._mcp_endpoints("node-ok", grant) as stanzas:
        assert stanzas == [{"paths": {"s1": "/tmp/s1", "s2": "/tmp/s2"}, "argv": ["raven", "mcp-bridge"]}]
    assert closed_nodes == ["node-ok"]

    closed_nodes.clear()

    class _PartialFailEndpoints(_FakeEndpoints):
        async def open(self, node_id: str, name: str, config: Any, *, http_auth: Any = None) -> str:
            if name == "s2":
                raise RuntimeError("boom-s2")
            return f"/tmp/{name}"

    monkeypatch.setattr(acp_agent_mod, "McpEndpoints", _PartialFailEndpoints)
    with pytest.raises(RuntimeError, match="boom-s2"):
        async with backend._mcp_endpoints("node-fail", grant):
            pass
    assert closed_nodes == ["node-fail"]


async def test_pool_responsive_probe_ttl_hit_expiry_and_error_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr(pool_mod.time, "monotonic", lambda: now)
    monkeypatch.setattr(pool_mod, "_PROBE_CACHE_TTL_S", 3.0)

    class _Client:
        def __init__(self) -> None:
            self.name = "agent"
            self.alive = True
            self.prompting = False
            self.idle_seconds = pool_mod._STALE_AFTER_S + 10.0
            self.probes = 0
            self.next_result: Any = True

        async def probe(self, timeout: float) -> bool:
            self.probes += 1
            if isinstance(self.next_result, BaseException):
                raise self.next_result
            return bool(self.next_result)

    client = _Client()
    conn = _Connection(client, _SessionRouter("agent"), _SessionElicitors("agent"))

    assert await AcpConnectionPool._responsive(conn) is True
    assert client.probes == 1

    now += 1.5
    assert await AcpConnectionPool._responsive(conn) is True
    assert client.probes == 1

    now += 2.0
    assert await AcpConnectionPool._responsive(conn) is True
    assert client.probes == 2

    now += 3.5
    client.next_result = False
    assert await AcpConnectionPool._responsive(conn) is False
    assert client.probes == 3
    assert conn._last_probe_ok_at is None

    client.next_result = True
    assert await AcpConnectionPool._responsive(conn) is True
    assert client.probes == 4

    now += 3.5
    client.next_result = RuntimeError("probe-err")
    with pytest.raises(RuntimeError, match="probe-err"):
        await AcpConnectionPool._responsive(conn)
    assert conn._last_probe_ok_at is None

    client.alive = False
    conn._last_probe_ok_at = now
    assert await AcpConnectionPool._responsive(conn) is False
    assert conn._last_probe_ok_at is None


async def test_pool_idle_reaper_deadline_sleep_and_immediate_wake(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = AcpConnectionPool()
    monkeypatch.setattr(pool_mod, "_IDLE_CHECK_MIN_S", 0.01)
    monkeypatch.setattr(pool_mod, "_IDLE_CHECK_MAX_S", 30.0)
    monkeypatch.setattr(AcpConnectionPool, "_idle_budget", staticmethod(lambda: 10.0))

    class _Worker:
        def __init__(self, idle_s: float) -> None:
            self.name = "agent"
            self.alive = True
            self.busy = False
            self.idle_seconds = idle_s
            self.closed = False

        async def close(self) -> None:
            self.closed = True
            self.alive = False

    worker = _Worker(idle_s=2.0)
    conn = _Connection(worker, _SessionRouter("agent"), _SessionElicitors("agent"))
    conn.leased_at = time.monotonic() - 2.0
    pool._connections["agent"] = {("", "", ""): conn}

    loop = asyncio.get_running_loop()
    sleep_s = pool._next_idle_sleep(loop, 10.0)
    assert 7.0 <= sleep_s <= 8.5

    pool._watch_idle()
    task = pool._idle_tasks[loop]
    await asyncio.sleep(0.02)
    assert not task.done()

    t0 = time.monotonic()
    await pool.close_all()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert worker.closed is True
    assert loop not in pool._idle_wakes


async def test_pool_idle_sleep_skips_non_closable_and_backs_off_resident_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = AcpConnectionPool()
    monkeypatch.setattr(pool_mod, "_IDLE_CHECK_MIN_S", 1.0)
    monkeypatch.setattr(pool_mod, "_IDLE_CHECK_MAX_S", 60.0)
    budget = 120.0
    expected_max_wait = 30.0
    loop = asyncio.get_running_loop()

    class _Worker:
        def __init__(self, *, busy: bool = False, resident: bool = False) -> None:
            self.name = "agent"
            self.alive = True
            self.busy = busy
            self.idle_seconds = 500.0
            self.resident = resident
            self.resident_calls = 0

        async def request(self, method: str, params: dict[str, Any], *, timeout: float) -> dict[str, Any]:
            self.resident_calls += 1
            return {"resident": self.resident}

        async def close(self) -> None:
            self.alive = False

    def _conn(worker: _Worker, *, initialize: dict[str, Any] | None = None, seen: tuple[str, ...] = ()) -> _Connection:
        router = _SessionRouter("agent")
        for sid in seen:
            router.seen.add(sid)
        c = _Connection(worker, router, _SessionElicitors("agent"), initialize=initialize)
        c.leased_at = time.monotonic() - 500.0
        return c

    busy_conn = _conn(_Worker(busy=True), initialize={"agentCapabilities": {"loadSession": True}})
    pool._connections["busy"] = {("", "", ""): busy_conn}
    assert pool._next_idle_sleep(loop, budget) == expected_max_wait
    pool._connections.clear()

    held_conn = _conn(_Worker(), initialize={"agentCapabilities": {"loadSession": True}})
    async with held_conn.session_lock("s1"):
        pool._connections["held"] = {("", "", ""): held_conn}
        assert pool._next_idle_sleep(loop, budget) == expected_max_wait
    pool._connections.clear()

    stateless_conn = _conn(_Worker(), initialize={"agentCapabilities": {}}, seen=("s1",))
    pool._connections["no-reopen"] = {("", "", ""): stateless_conn}
    assert pool._next_idle_sleep(loop, budget) == expected_max_wait
    pool._connections.clear()

    resident_worker = _Worker(resident=True)
    resident_conn = _conn(
        resident_worker,
        initialize={
            "agentCapabilities": {
                "loadSession": True,
                "_meta": {"raven.residentWork": True},
            }
        },
    )
    pool._connections["resident"] = {("", "", ""): resident_conn}
    assert await pool.close_idle(budget) == []
    assert resident_worker.resident_calls == 1
    assert resident_conn._idle_backoff_until is not None
    sleep_after_close = pool._next_idle_sleep(loop, budget)
    assert 25.0 <= sleep_after_close <= expected_max_wait


def test_journal_frames_flushes_buffered_updates_and_bind_respects_full(tmp_path: Path) -> None:
    path = tmp_path / "frames.jsonl"
    j = FrameJournal(path, max_bytes=4096)
    start = j.offset
    j.note("in", frame={"method": "session/update", "params": {"text": "buffered-tail"}})
    assert j._buffered_bytes > 0

    conn = SimpleNamespace(initialize={"agentInfo": {"name": "stub"}}, handshake_bytes=0)
    frames = acp_agent_mod.AcpAgentBackend._frames(j, conn, "s1", start)
    assert j._buffered_bytes == 0
    raw = path.read_bytes()
    assert frames["end"] == len(raw)
    sliced = raw[frames["start"] : frames["end"]].decode("utf-8")
    assert "buffered-tail" in sliced
    j.close()

    full_path = tmp_path / "full_bind.jsonl"
    jf = FrameJournal(full_path, max_bytes=200)
    for i in range(10):
        jf.note("in", frame={"method": "session/update", "params": {"i": i, "pad": "x" * 40}})
    assert jf._full is True
    size_before = full_path.stat().st_size
    offset_before = jf.offset
    jf.bind({"task_id": "t-after-full"})
    assert full_path.stat().st_size == size_before
    assert jf.offset == offset_before
    records = [json.loads(line) for line in full_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sum(1 for r in records if r["_type"] == journal_mod.MARKER) == 1
    jf.close()


async def test_pool_idle_loop_atomic_exit_allows_clean_rewatch(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = AcpConnectionPool()
    monkeypatch.setattr(AcpConnectionPool, "_idle_budget", staticmethod(lambda: 10.0))
    loop = asyncio.get_running_loop()

    pool._watch_idle()
    first_task = pool._idle_tasks[loop]
    await first_task
    assert loop not in pool._idle_tasks
    assert loop not in pool._idle_wakes

    class _Worker:
        name = "agent"
        alive = True
        busy = False
        idle_seconds = 0.0

        async def close(self) -> None:
            self.alive = False

    conn = _Connection(_Worker(), _SessionRouter("agent"), _SessionElicitors("agent"))
    pool._connections["agent"] = {("", "", ""): conn}
    pool._watch_idle()
    second_task = pool._idle_tasks[loop]
    assert second_task is not first_task
    assert not second_task.done()
    assert loop in pool._idle_wakes

    await pool.close_all()
    assert loop not in pool._idle_tasks
    assert loop not in pool._idle_wakes
