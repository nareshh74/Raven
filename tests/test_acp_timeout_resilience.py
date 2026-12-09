"""Regressions for the ACP timeout-resilience fixes (transport, pool, status tracking)."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from loguru import logger

from raven.acp import protocol as server_protocol
from raven.acp_client import client as client_mod
from raven.acp_client import fork_template as fork_template_mod
from raven.acp_client import pool as pool_mod
from raven.acp_client import protocol as client_protocol
from raven.acp_client.acp_agent import AcpAgentBackend
from raven.acp_client.client import AcpClient
from raven.acp_client.pool import AcpConnectionPool, _ConnectionRetiredError, _SessionRouter
from raven.acp_client.protocol import (
    AcpRemoteError,
    AcpTimeoutError,
    AcpTransportError,
    read_stdout_line,
)
from raven.agent.subagent import manager as manager_mod


def _frame(kind: str, status):
    update = {"sessionUpdate": kind, "toolCallId": "c1"}
    if status is not None:
        update["status"] = status
    return {"method": "session/update", "params": {"sessionId": "s", "update": update}}


def _client():
    client = AcpClient(name="t", endpoint=MagicMock())
    client._session_last_activity["s"] = 1.0
    return client


def _open(client):
    return client._session_open_tools.get("s", set())


@pytest.mark.parametrize("status", ["cancelled", "canceled", "error", "completed", "failed", " Cancelled "])
def test_terminal_statuses_close_the_tool(status):
    client = _client()
    client._note_session_frame("s", _frame("tool_call", "in_progress"))
    assert _open(client) == {"c1"}
    client._note_session_frame("s", _frame("tool_call_update", status))
    assert not _open(client)


@pytest.mark.parametrize("status", [None, ""])
def test_an_update_without_status_never_reopens_a_closed_tool(status):
    client = _client()
    client._note_session_frame("s", _frame("tool_call", "completed"))
    client._note_session_frame("s", _frame("tool_call_update", status))
    assert not _open(client)


def test_an_initial_tool_call_without_status_opens_the_tool():
    client = _client()
    client._note_session_frame("s", _frame("tool_call", None))
    assert _open(client) == {"c1"}


async def test_stdin_drain_timeout_raises_transport_error(monkeypatch):
    monkeypatch.setattr(client_mod, "_STDIN_DRAIN_TIMEOUT_S", 0.05)
    proc = MagicMock()
    proc.stdin.is_closing.return_value = False

    async def hang():
        await asyncio.sleep(30)

    proc.stdin.drain = hang
    endpoint = client_mod._ProcessEndpoint.__new__(client_mod._ProcessEndpoint)
    endpoint.proc = proc
    endpoint.describe = lambda: "stub"
    with pytest.raises(AcpTransportError):
        await endpoint.write(b"x\n")


async def test_oversized_line_is_skipped_and_next_frame_survives():
    reader = asyncio.StreamReader(limit=64)
    reader.feed_data(b"a" * 500 + b"\n" + b'{"ok":1}\n')
    reader.feed_eof()
    with pytest.raises(ValueError):
        await read_stdout_line(reader)
    assert await read_stdout_line(reader) == b'{"ok":1}\n'


class _Conn:
    def __init__(self):
        self.client = MagicMock()
        self.dispatches = 0
        self.retired = False
        self.loop = None


async def test_retire_closes_idle_connection_at_once_and_defers_for_siblings():
    pool = AcpConnectionPool()
    ended = []

    async def end(conn):
        ended.append(conn)

    pool._end = end
    idle, busy = _Conn(), _Conn()
    pool._connections["a"] = {("1", "", ""): idle}
    await pool.retire("a", idle.client)
    assert ended == [idle] and not pool._connections.get("a")

    pool._connections["b"] = {("1", "", ""): busy}
    async with pool.dispatch("b", busy):
        await pool.retire("b", busy.client)
        assert busy.retired and ended == [idle]  # sibling turn still running
        assert not pool._connections["b"]  # never handed out again
    assert ended == [idle, busy]


def test_prompt_budget_key_uses_raven_namespace():
    assert client_protocol.PROMPT_BUDGET_KEY == "raven.promptBudgetSeconds"
    assert server_protocol.PROMPT_BUDGET_KEY == "raven.promptBudgetSeconds"


async def test_forked_endpoint_stdin_drain_timeout_raises_transport_error(monkeypatch):
    monkeypatch.setattr(fork_template_mod, "_STDIN_DRAIN_TIMEOUT_S", 0.05)
    stdin = MagicMock()
    stdin.is_closing.return_value = False

    async def hang():
        await asyncio.sleep(30)

    stdin.drain = hang
    endpoint = fork_template_mod.ForkedEndpoint.__new__(fork_template_mod.ForkedEndpoint)
    endpoint.pid = 42
    endpoint._stdin = stdin
    with pytest.raises(AcpTransportError):
        await endpoint.write(b"x\n")


async def test_oversized_line_hitting_eof_without_newline_does_not_loop():
    reader = asyncio.StreamReader(limit=64)
    reader.feed_data(b"a" * 500)
    reader.feed_eof()
    with pytest.raises(ValueError):
        await asyncio.wait_for(read_stdout_line(reader), timeout=1.0)
    assert await asyncio.wait_for(read_stdout_line(reader), timeout=1.0) == b""


async def test_close_retired_cancellation_keeps_connection_for_close_all():
    pool = AcpConnectionPool()
    started = asyncio.Event()
    release = asyncio.Event()
    ended: list[_Conn] = []

    async def end(conn):
        started.set()
        await release.wait()
        ended.append(conn)

    pool._end = end
    conn = _Conn()
    pool._connections["a"] = {("1", "", ""): conn}

    retire_task = asyncio.create_task(pool.retire("a", conn.client))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    retire_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await retire_task

    assert conn in pool._retired.get("a", set())
    assert conn not in pool._closing_retired

    release.set()
    await pool.close_all()
    assert ended == [conn]
    assert not pool._retired


async def test_dispatch_rejects_already_retired_connection():
    pool = AcpConnectionPool()
    conn = _Conn()
    conn.retired = True
    with pytest.raises(_ConnectionRetiredError):
        async with pool.dispatch("a", conn):
            pass
    assert conn.dispatches == 0


async def test_acquire_logs_retired_distinctly_from_unresponsive(monkeypatch):
    pool = AcpConnectionPool()
    loop = asyncio.get_running_loop()
    slot = (
        pool_mod._binding_key(None),
        pool_mod._cwd_key(None),
        pool_mod._loop_token(loop),
    )
    key = pool_mod.launch_key(command="stub", cwd=None, env=None)

    class _HeldConn(_Conn):
        def __init__(self):
            super().__init__()
            self.client = SimpleNamespace(close=AsyncMock())
            self.alive = True
            self.launch_key = key
            self.config_key = key
            self.loop = loop
            self.leased_at = 0.0
            self._last_probe_ok_at = None
            self._idle_backoff_until = None

    conn = _HeldConn()
    pool._connections["a"] = {slot: conn}

    async def responsive(existing):
        await pool.retire("a", existing.client)
        return True

    async def stop_launch(**_kwargs):
        raise RuntimeError("relaunch")

    monkeypatch.setattr(pool, "_responsive", responsive)
    monkeypatch.setattr(pool, "_end", AsyncMock())
    monkeypatch.setattr("raven.acp_client.pool.npx_fetch.ensure_fetched", AsyncMock())
    monkeypatch.setattr("raven.acp_client.pool.AcpClient.launch", stop_launch)

    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
    try:
        with pytest.raises(RuntimeError, match="relaunch"):
            await pool.acquire(name="a", command="stub")
    finally:
        logger.remove(sink)

    assert any("connection was retired" in m for m in messages)
    assert not any("connection is unresponsive" in m for m in messages)
    conn.client.close.assert_not_awaited()


class _StubClient:
    def __init__(self, request_fn):
        self.request = request_fn


async def test_settle_session_caps_budget_and_ignores_remote_error():
    pool = SimpleNamespace(retire=AsyncMock())
    backend = AcpAgentBackend(name="a", command="true", pool=pool)
    seen_timeouts: list[float] = []

    async def request(method, params, *, timeout=None, **_kwargs):
        seen_timeouts.append(timeout)
        raise AcpRemoteError(method, -32601, "method not found")

    client = _StubClient(request)
    await backend._settle_session(
        client,
        "s1",
        mode="high",
        session_model=None,
        session_effort=None,
        budget=120.0,
    )
    assert seen_timeouts == [15.0]
    pool.retire.assert_not_awaited()


@pytest.mark.parametrize(
    "exc",
    [AcpTimeoutError("timed out", method="session/set_mode"), AcpTransportError("stdin drain timed out")],
)
async def test_settle_session_retires_and_raises_on_timeout_or_transport_error(exc):
    pool = SimpleNamespace(retire=AsyncMock())
    backend = AcpAgentBackend(name="a", command="true", pool=pool)
    seen_timeouts: list[float] = []

    async def request(method, params, *, timeout=None, **_kwargs):
        seen_timeouts.append(timeout)
        raise exc

    client = _StubClient(request)
    with pytest.raises(type(exc)):
        await backend._settle_session(
            client,
            "s1",
            mode="high",
            session_model=None,
            session_effort=None,
            budget=90.0,
        )
    assert seen_timeouts == [15.0]
    pool.retire.assert_awaited_once_with("a", client)


async def test_session_new_transport_error_retires_connection():
    pool = SimpleNamespace(retire=AsyncMock(), drop=AsyncMock())
    backend = AcpAgentBackend(name="a", command="true", pool=pool)
    client = _StubClient(AsyncMock(side_effect=AcpTransportError("stdin full")))

    with pytest.raises(AcpTransportError):
        await backend._open_session(
            client,
            cwd="/tmp",
            skey="skey",
            handle="h1",
            budget=30.0,
            mcp_servers=[],
        )
    pool.retire.assert_awaited_once_with("a", client)
    pool.drop.assert_not_awaited()


async def test_session_cancel_transport_error_marks_unsettled_and_retires_backend(tmp_path):
    pool = AcpConnectionPool()
    ended: list[object] = []

    async def end(conn):
        ended.append(conn)

    pool._end = end

    endpoint = MagicMock()
    endpoint.returncode = None
    endpoint.stays = False
    endpoint.offline = False
    endpoint.write = AsyncMock(side_effect=AcpTransportError("stdin wedged"))
    client = AcpClient(name="a", endpoint=endpoint)
    client._closed = False
    client._reader = MagicMock(done=lambda: False)
    prompt_entered = asyncio.Event()

    async def fake_request(method, params=None, *, cancel_session=None, **_kwargs):
        if method == "session/new":
            return {"sessionId": "sess-1"}
        if method == "session/prompt":
            future = asyncio.get_running_loop().create_future()
            prompt_entered.set()
            try:
                await future
            except asyncio.CancelledError:
                await client._cancel_turn(cancel_session, future)
                raise
        return {}

    client.request = fake_request  # type: ignore[method-assign]

    class _RunConn(_Conn):
        def __init__(self):
            super().__init__()
            self.client = client
            self.router = _SessionRouter("a")
            self.elicitors = SimpleNamespace(attach=lambda *a: None, detach=lambda *a: None)
            self.responders = SimpleNamespace(attach=lambda *a: None, detach=lambda *a: None)
            self.initialize = {}
            self.handshake_bytes = 0

        def holds_a_session(self):
            return False

        def session_lock(self, _sid):
            return asyncio.Lock()

    conn = _RunConn()
    pool._connections["a"] = {("1", "", ""): conn}
    pool.acquire = AsyncMock(return_value=conn)

    backend = AcpAgentBackend(name="a", command="true", pool=pool)
    task = asyncio.create_task(backend.run("hello", task_id="t1", workspace=tmp_path, executor=None))
    await asyncio.wait_for(prompt_entered.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert conn.retired is True
    assert ended == [conn]
    assert not pool._connections.get("a")
    assert not client.take_unsettled_cancel("sess-1")


async def test_subagent_manager_logs_gate_wait_over_one_second(tmp_path, monkeypatch):
    now = [100.0]

    class _SlowGate:
        async def __aenter__(self):
            now[0] += 1.5
            return self

        async def __aexit__(self, *args):
            return False

    mgr = manager_mod.SubagentManager.__new__(manager_mod.SubagentManager)
    mgr._unstarted = {}
    mgr._gate = _SlowGate()
    mgr.workspace = tmp_path

    @contextlib.asynccontextmanager
    async def dummy_executor():
        yield

    mgr.sandbox_executor_for = lambda _ws: dummy_executor()
    mgr._run_subagent_inner = AsyncMock()

    monkeypatch.setattr(manager_mod.time, "monotonic", lambda: now[0])

    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
    try:
        await mgr._run_subagent(
            "task-42",
            "do work",
            "summary",
            {"agent": "codex", "workspace": tmp_path},
            MagicMock(),
            "model-x",
        )
    finally:
        logger.remove(sink)

    assert any("Subagent codex [task-42] waited 1.50s for concurrency gate" in m for m in messages)
