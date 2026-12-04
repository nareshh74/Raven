"""The ACP pool closes an agent's process once it has been idle for the configured budget."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from raven.acp_client import pool as pool_mod
from raven.acp_client.pool import AcpConnectionPool, _Connection, _SessionElicitors, _SessionRouter, close_pool
from raven.utils.commands import command_quote

_STUB = Path(__file__).with_name("acp_stub_server.py")
_LOADS = {"agentCapabilities": {"loadSession": True}}
_RESUMES = {"agentCapabilities": {"sessionCapabilities": {"resume": {}}}}
_RESIDENT = {"agentCapabilities": {"loadSession": True, "_meta": {"raven.residentWork": True}}}
_NO_LOAD = {"agentCapabilities": {}}


@pytest.fixture(autouse=True)
async def _no_pooled_connections():
    yield
    await close_pool()


class _Client:
    def __init__(self, *, idle: float = 0.0, busy: bool = False, alive: bool = True, resident: Any = None) -> None:
        self.name = "agent"
        self._idle_since = time.monotonic() - idle
        self.busy = busy
        self.alive = alive
        self.closed = False
        self.resident = resident
        self.asked: list[str] = []

    async def request(self, method: str, params: dict | None = None, *, timeout: float | None = None) -> Any:
        self.asked.append(method)
        if isinstance(self.resident, BaseException):
            raise self.resident
        return {"resident": self.resident}

    @property
    def idle_seconds(self) -> float:
        return time.monotonic() - self._idle_since

    async def close(self) -> None:
        self.closed = True
        self.alive = False


def _held(client: _Client, initialize: Any, *, leased_ago: float = 3600.0, seen: tuple[str, ...] = ()) -> _Connection:
    router = _SessionRouter("agent")
    router.seen.update(seen)
    connection = _Connection(client, router, _SessionElicitors("agent"), initialize=initialize)  # type: ignore[arg-type]
    connection.leased_at = time.monotonic() - leased_ago
    return connection


def _pool_holding(**connections: _Connection) -> AcpConnectionPool:
    pool = AcpConnectionPool()
    for name, connection in connections.items():
        pool._connections[name] = {"": connection}
    return pool


async def test_a_quiet_agent_that_can_reload_its_sessions_is_closed() -> None:
    client = _Client(idle=120)
    pool = _pool_holding(quiet=_held(client, _LOADS, seen=("s1",)))

    assert await pool.close_idle(60) == ["quiet"]
    assert client.closed
    assert pool.live("quiet") == []


async def test_a_quiet_agent_that_can_resume_its_sessions_is_closed_too() -> None:
    """``session/resume`` reopens a served session in the next process as
    ``session/load`` does, so an agent declaring only that loses nothing by
    closing. Kept, it held its process for the life of the host."""
    client = _Client(idle=120)
    pool = _pool_holding(quiet=_held(client, _RESUMES, seen=("s1",)))

    assert await pool.close_idle(60) == ["quiet"]
    assert client.closed


async def test_an_agent_that_says_it_holds_resident_work_is_kept() -> None:
    """An armed wake or a running service is work nobody is asking for yet: closing the agent loses it.

    Asked only of an agent that declared it can answer, and only once closing
    it is otherwise settled. No answer in time, or none declared, closes it as before.
    """
    holding = _Client(idle=3600, resident=True)
    idle = _Client(idle=3600, resident=False)
    deaf = _Client(idle=3600, resident=TimeoutError())
    undeclared = _Client(idle=3600, resident=True)
    busy = _Client(idle=3600, busy=True, resident=True)
    pool = _pool_holding(
        holding=_held(holding, _RESIDENT),
        idle=_held(idle, _RESIDENT),
        deaf=_held(deaf, _RESIDENT),
        undeclared=_held(undeclared, _LOADS),
        busy=_held(busy, _RESIDENT),
    )

    assert sorted(await pool.close_idle(60)) == ["deaf", "idle", "undeclared"]
    assert not holding.closed and not busy.closed
    assert holding.asked == ["_raven/residentWork"]
    assert undeclared.asked == [] and busy.asked == []


@pytest.mark.slow(reason="Starts a real stub ACP process and waits out the wake it arms")
async def test_an_agent_holding_a_wake_is_kept_until_the_wake_has_fired(tmp_path: Path) -> None:
    """A turn arms an in-process wake and ends; the agent is then silent until the wake fires.

    The real process, through the pool: closed early, the wake would never fire.
    """
    mark = tmp_path / "fired"
    pool = AcpConnectionPool()
    command = f"{command_quote(sys.executable)} {command_quote(str(_STUB))}"
    env = {"ACP_STUB_MODE": "resident", "ACP_STUB_WAKE_S": "1.0", "ACP_STUB_WAKE_MARK": str(mark)}
    held = await pool.acquire(name="stub", command=command, cwd=str(tmp_path), env=env)
    opened = await held.client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    held.router.reserve(opened["sessionId"])
    prompt = [{"type": "text", "text": "remind me in a second"}]
    await held.client.request("session/prompt", {"sessionId": opened["sessionId"], "prompt": prompt})
    held.leased_at -= 10

    await asyncio.sleep(0.3)
    assert await pool.close_idle(0.2) == []
    assert held.alive

    for _ in range(100):
        if mark.exists():
            break
        await asyncio.sleep(0.05)
    assert mark.exists(), "the wake fired in the agent it was armed in"
    await asyncio.sleep(0.3)
    assert await pool.close_idle(0.2) == ["stub"]
    assert not held.alive


async def test_a_connection_whose_agent_already_ended_is_dropped() -> None:
    gone = _Client(idle=0, alive=False)
    pool = _pool_holding(gone=_held(gone, _NO_LOAD, leased_ago=0, seen=("s1",)))

    assert await pool.close_idle(60) == ["gone"]
    assert pool._connections == {}


async def test_nothing_is_closed_while_a_request_is_in_flight_either_way() -> None:
    """A held wake is a prompt still waiting for its answer, so it reads as busy too."""
    client = _Client(idle=120, busy=True)
    pool = _pool_holding(working=_held(client, _LOADS))

    assert await pool.close_idle(60) == []
    assert not client.closed


async def test_a_connection_just_handed_out_is_left_for_its_caller() -> None:
    client = _Client(idle=120)
    pool = _pool_holding(leased=_held(client, _LOADS, leased_ago=1.0))

    assert await pool.close_idle(60) == []
    assert not client.closed


async def test_an_agent_heard_from_recently_is_kept() -> None:
    client = _Client(idle=5)
    pool = _pool_holding(chatty=_held(client, _LOADS))

    assert await pool.close_idle(60) == []


async def test_an_agent_that_cannot_reload_keeps_the_sessions_it_opened() -> None:
    """Closing it would hand the next turn of a stateful instance a blank session."""
    keeps = _Client(idle=120)
    unused = _Client(idle=120)
    pool = _pool_holding(
        holds=_held(keeps, _NO_LOAD, seen=("s1",)),
        never_used=_held(unused, _NO_LOAD),
    )

    assert await pool.close_idle(60) == ["never_used"]
    assert not keeps.closed
    assert unused.closed


async def test_a_budget_of_zero_or_none_in_the_config_turns_closing_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from raven.config import live as live_mod

    config = tmp_path / "config.json"
    monkeypatch.setattr(live_mod, "default_live", lambda: live_mod.LiveConfig(config))
    client = _Client(idle=10_000)
    pool = _pool_holding(quiet=_held(client, _LOADS))

    for value in (0, None):
        config.write_text(json.dumps({"subagents": {"runtime": {"idleCloseS": value}}}), encoding="utf-8")
        assert await pool.close_idle() == []
    config.write_text(json.dumps({"subagents": {"runtime": {"idleCloseS": 30}}}), encoding="utf-8")
    assert await pool.close_idle() == ["quiet"]


async def test_the_idle_check_starts_with_a_connection_and_ends_with_the_last(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_mod, "_IDLE_CHECK_MIN_S", 0.01)
    monkeypatch.setattr(AcpConnectionPool, "_idle_budget", staticmethod(lambda: 0.04))
    client = _Client(idle=0)
    pool = _pool_holding(soon=_held(client, _LOADS, leased_ago=0))
    pool._watch_idle()
    task = pool._idle_tasks.get(asyncio.get_running_loop())
    assert task is not None

    await asyncio.wait_for(task, timeout=5)

    assert client.closed
    assert pool._connections == {}


async def test_an_idle_agent_process_ends_and_the_next_dispatch_starts_a_fresh_one(tmp_path: Path) -> None:
    pool = AcpConnectionPool()
    command = f"{command_quote(sys.executable)} {command_quote(str(_STUB))}"
    first = await pool.acquire(name="stub", command=command, cwd=str(tmp_path), env={"ACP_STUB_MODE": "ok"})
    opened = await first.client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    first.router.reserve(opened["sessionId"])
    first_pid = first.client.endpoint.pid
    first.leased_at -= 10

    await asyncio.sleep(0.3)
    assert await pool.close_idle(0.2) == ["stub"]
    assert not first.alive

    second = await pool.acquire(name="stub", command=command, cwd=str(tmp_path), env={"ACP_STUB_MODE": "ok"})
    assert second.alive
    assert second.client.endpoint.pid != first_pid
    await pool.close_all()


def test_the_idle_budget_is_read_from_the_host_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from raven.config import live as live_mod

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"subagents": {"runtime": {"idleCloseS": 42}}}), encoding="utf-8")
    monkeypatch.setattr(live_mod, "default_live", lambda: live_mod.LiveConfig(config))
    assert AcpConnectionPool._idle_budget() == 42
    config.write_text("{}", encoding="utf-8")
    assert AcpConnectionPool._idle_budget() == 600


def test_a_busy_client_property_reads_requests_both_ways() -> None:
    from raven.acp_client.client import AcpClient

    client = AcpClient(name="x", endpoint=SimpleNamespace(returncode=None))  # type: ignore[arg-type]
    assert not client.busy
    loop = asyncio.new_event_loop()
    try:
        client._pending[1] = loop.create_future()
        assert client.busy
        client._pending.clear()
        client._answer_tasks.add(object())  # type: ignore[arg-type]
        assert client.busy
    finally:
        loop.close()


def test_a_rejected_edit_keeps_the_last_valid_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from raven.config import live as live_mod

    config = tmp_path / "config.json"
    reader = live_mod.LiveConfig(config)
    config.write_text(
        json.dumps({"subagents": {"runtime": {"idleCloseS": 30, "forkTemplate": False}}}), encoding="utf-8"
    )
    assert live_mod.subagent_runtime(reader).idle_close_s == 30
    config.write_text(json.dumps({"subagents": {"runtime": {"idleCloseS": "soon"}}}), encoding="utf-8")
    kept = live_mod.subagent_runtime(reader)
    assert kept.idle_close_s == 30 and kept.fork_template is False


@pytest.mark.parametrize("edit", [{"runtime": False}, {"runtime": "off"}, {"runtime": []}, False])
def test_a_runtime_edit_that_is_not_a_mapping_is_rejected_not_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, edit: Any
) -> None:
    """Only a section that left the file, or a null, brings the defaults back; any other value is a bad edit."""
    from raven.config import live as live_mod

    config = tmp_path / "config.json"
    reader = live_mod.LiveConfig(config)
    config.write_text(
        json.dumps({"subagents": {"runtime": {"idleCloseS": 30, "llmRelay": False, "forkTemplate": False}}}),
        encoding="utf-8",
    )
    assert live_mod.subagent_runtime(reader).idle_close_s == 30
    config.write_text(json.dumps({"subagents": edit}), encoding="utf-8")
    kept = live_mod.subagent_runtime(reader)
    assert (kept.idle_close_s, kept.llm_relay, kept.fork_template) == (30, False, False)

    config.write_text(json.dumps({"subagents": {"runtime": None}}), encoding="utf-8")
    assert live_mod.subagent_runtime(reader).idle_close_s == 600
    config.write_text(json.dumps({}), encoding="utf-8")
    assert live_mod.subagent_runtime(reader).idle_close_s == 600


async def test_an_idle_check_on_another_loop_leaves_this_loops_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """The RPC server runs a CLI command's own ``asyncio.run`` on a worker thread, beside its own loop.

    A connection's pipes belong to the loop that launched it, so only that
    loop's check may close it.
    """
    monkeypatch.setattr(pool_mod, "_IDLE_CHECK_MIN_S", 0.01)
    monkeypatch.setattr(AcpConnectionPool, "_idle_budget", staticmethod(lambda: 0.04))
    here = _Client(idle=3600)
    pool = _pool_holding(here=_held(here, _LOADS))

    async def beside() -> list[str]:
        closed = await pool.close_idle(0.04)
        pool._watch_idle()
        await asyncio.sleep(0.2)
        return closed

    assert await asyncio.to_thread(asyncio.run, beside()) == []
    assert not here.closed and "here" in pool._connections

    assert await pool.close_idle(0.04) == ["here"]
    assert here.closed


async def test_an_idle_check_on_another_loop_leaves_an_agents_lock_usable_here() -> None:
    """A worker loop's check must not bind an agent's lock while this loop holds it.

    The main loop and a worker loop (a CLI command the RPC server runs) each
    hold a binding of one agent. ``asyncio.Lock`` binds to the loop of its first
    waiter, so a worker check that waited on the lock this loop holds would leave
    every later wait here raising "bound to a different event loop".
    """
    here = _Client(idle=0)
    there = _Client(idle=3600)
    pool = AcpConnectionPool()
    beside_connection = _held(there, _LOADS)
    pool._connections["agent"] = {"here": _held(here, _LOADS, leased_ago=0), "there": beside_connection}
    lock = pool._lock_for("agent")
    await lock.acquire()

    async def beside() -> None:
        beside_connection.loop = asyncio.get_running_loop()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(pool.close_idle(60), timeout=0.5)

    await asyncio.to_thread(asyncio.run, beside())
    lock.release()

    async def hold_briefly() -> None:
        async with pool._lock_for("agent"):
            await asyncio.sleep(0.01)

    await asyncio.gather(hold_briefly(), hold_briefly())


async def test_a_failed_idle_check_does_not_end_the_next_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_mod, "_IDLE_CHECK_MIN_S", 0.01)
    monkeypatch.setattr(AcpConnectionPool, "_idle_budget", staticmethod(lambda: 0.04))
    client = _Client(idle=0)
    pool = _pool_holding(soon=_held(client, _LOADS, leased_ago=0))
    real = pool.close_idle
    calls: list[int] = []

    async def flaky(budget=None):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("once")
        return await real(budget)

    monkeypatch.setattr(pool, "close_idle", flaky)
    pool._watch_idle()
    await asyncio.wait_for(pool._idle_tasks[asyncio.get_running_loop()], timeout=5)
    assert len(calls) >= 2 and client.closed


async def test_cold_start_semaphore_bounds_concurrent_launches_for_same_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_mod, "_COLD_START_CONCURRENCY", 2)
    monkeypatch.setattr(pool_mod.npx_fetch, "ensure_fetched", lambda *a, **kw: asyncio.sleep(0))
    monkeypatch.setattr(pool_mod, "open_journal", lambda _name: None)

    in_flight = 0
    max_in_flight = 0

    class _FakeLaunchClient:
        def __init__(self, name: str) -> None:
            self.name = name
            self.alive = True
            self.busy = False
            self.idle_seconds = 0.0
            self.session_identity = None

        async def request(self, method: str, params: dict | None = None, *, timeout: float | None = None) -> dict:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.04)
            in_flight -= 1
            return _LOADS

        async def close(self) -> None:
            self.alive = False

    async def fake_launch(*, name: str, **kwargs):
        return _FakeLaunchClient(name)

    monkeypatch.setattr(pool_mod.AcpClient, "launch", fake_launch)
    pool = AcpConnectionPool()
    await asyncio.gather(
        *(
            pool.acquire(name=f"worker-{i}", command=f"hermes acp --profile p{i}", ready_timeout_s=1.0)
            for i in range(4)
        )
    )
    assert max_in_flight == 2


async def test_max_idle_connections_evicts_oldest_idle_reopenable_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_mod, "_MAX_IDLE_CONNECTIONS", 2)
    c1 = _Client(idle=30)
    c2 = _Client(idle=20)
    c3 = _Client(idle=10)
    pool = _pool_holding(
        a=_held(c1, _LOADS, leased_ago=30),
        b=_held(c2, _LOADS, leased_ago=20),
        c=_held(c3, _LOADS, leased_ago=10),
    )
    evicted = await pool.evict_excess_idle()
    assert evicted == ["a"] and c1.closed and not c2.closed and not c3.closed


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("", "default"),
        ([], "default"),
        (["", '""', "  "], "default"),
        ("hermes acp --profile first", "hermes"),
        (r'"C:\Program Files\Hermes\hermes.exe" acp', "hermes"),
        ("npx -y @example/agent", "npx:@example/agent"),
        (["npx.cmd", "--yes", "@example/other"], "npx:@example/other"),
        (r'"C:\Program Files\nodejs\node.exe" "C:\Agent Scripts\first.js"', r"node:C:\Agent Scripts\first.js"),
        (["node", "--require", "preload.js", "agent.js"], "node:agent.js"),
        (["python", "-m", "first_agent"], "python:first_agent"),
        (["python3", "second_agent.py"], "python3:second_agent.py"),
        (["uv", "run", "--python", "3.12", "python", "-m", "first_agent"], "uv:python:first_agent"),
        (["uv", "run", "--with", "shared-dependency", "first-agent"], "uv:first-agent"),
        (["uv", "tool", "run", "first-agent"], "uv:first-agent"),
        (["uv", "exec", "python", "-m", "first_agent"], "uv:python:first_agent"),
        (["uvx", "run", "first-agent"], "uvx:first-agent"),
        (["uvx", "exec", "first-agent"], "uvx:first-agent"),
        (["uvx", "--from", "first-package", "first-agent"], "uvx:first-package"),
        (["cmd.exe", "/d", "/s", "/c", "npx", "-y", "@example/agent"], "cmd:npx:@example/agent"),
        (["pwsh", "-NoProfile", "-File", "first.ps1"], "pwsh:first.ps1"),
        (["pwsh", "-ExecutionPolicy", "Bypass", "-File", "first.ps1"], "pwsh:first.ps1"),
        (["powershell.exe", "-NoProfile", "-File", "second.ps1"], "powershell:second.ps1"),
        (
            [r'"C:\Program Files\PowerShell\pwsh.exe"', "-File", r'"C:\Agent Scripts\first.ps1"'],
            r"pwsh:C:\Agent Scripts\first.ps1",
        ),
    ],
)
def test_harness_kind_identifies_runner_target(command, expected) -> None:
    assert pool_mod._harness_kind(command) == expected


@pytest.mark.parametrize("runner", ["npx", "node", "python", "python3", "uv", "uvx", "cmd", "pwsh", "powershell"])
def test_harness_kind_separates_generic_runner_targets(runner: str) -> None:
    assert pool_mod._harness_kind([runner, "first-agent"]) != pool_mod._harness_kind([runner, "second-agent"])


@pytest.mark.parametrize(("runner", "subcommand"), [("uv", "run"), ("uv", "exec"), ("uvx", "run"), ("uvx", "exec")])
def test_harness_kind_separates_runner_subcommand_targets(runner: str, subcommand: str) -> None:
    assert pool_mod._harness_kind([runner, subcommand, "first-agent"]) != pool_mod._harness_kind(
        [runner, subcommand, "second-agent"]
    )


def test_harness_kind_uses_platform_shlex_with_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    split = Mock(side_effect=ValueError("No closing quotation"))
    monkeypatch.setattr(pool_mod.shlex, "split", split)
    assert pool_mod._harness_kind('npx "first-agent') == "npx:first-agent"
    split.assert_called_once_with('npx "first-agent', posix=pool_mod.os.name != "nt")


async def test_idle_eviction_does_not_close_a_connection_being_acquired(monkeypatch: pytest.MonkeyPatch) -> None:
    old = _held(_Client(idle=30), _LOADS, leased_ago=30)
    command = "hermes acp"
    old.launch_key = pool_mod.launch_key(command=command, cwd=None, env=None)
    loop = asyncio.get_running_loop()
    slot = (pool_mod._binding_key(None), pool_mod._cwd_key(None), pool_mod._loop_token(loop))
    pool = _pool_holding(b=_held(_Client(idle=10), _LOADS, leased_ago=10))
    pool._connections["a"] = {slot: old}
    probing = asyncio.Event()
    release = asyncio.Event()

    async def responsive(connection):
        assert connection is old
        probing.set()
        await release.wait()
        return True

    monkeypatch.setattr(pool, "_responsive", responsive)
    acquisition = asyncio.create_task(pool.acquire(name="a", command=command))
    await asyncio.wait_for(probing.wait(), timeout=1)
    eviction = asyncio.create_task(pool.evict_excess_idle(1))
    await asyncio.sleep(0)
    assert not eviction.done()
    release.set()
    acquired, evicted = await asyncio.wait_for(asyncio.gather(acquisition, eviction), timeout=1)
    assert acquired is old and not old.client.closed
    assert evicted == []


@pytest.mark.parametrize("change", ["lease", "replacement", "busy", "session"])
async def test_idle_eviction_waits_for_name_lock_and_rechecks(change: str) -> None:
    old = _held(_Client(idle=30), _LOADS, leased_ago=30)
    pool = _pool_holding(a=old, b=_held(_Client(idle=10), _LOADS, leased_ago=10))
    lock = pool._lock_for("a")
    async with lock:
        eviction = asyncio.create_task(pool.evict_excess_idle(1))
        await asyncio.sleep(0)
        assert not eviction.done()
        assert not old.client.closed
        if change == "lease":
            old.leased_at = time.monotonic()
        elif change == "replacement":
            pool._connections["a"][""] = _held(_Client(idle=20), _LOADS)
        elif change == "busy":
            old.client.busy = True
        else:
            await old.session_lock("running").acquire()
    assert await asyncio.wait_for(eviction, timeout=1) == []
    assert not old.client.closed
    assert len(pool.live("a")) == 1


@pytest.mark.parametrize("change", ["lease", "replacement", "busy", "session", "resident", "idle_count"])
async def test_idle_eviction_rechecks_after_resident_work_probe(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    old = _held(_Client(idle=30), _LOADS, leased_ago=30)
    newer = _held(_Client(idle=10), _LOADS, leased_ago=10)
    pool = _pool_holding(a=old, b=newer)
    probing = asyncio.Event()
    release = asyncio.Event()

    async def probe(connection):
        assert connection is old
        assert pool._lock_for("a").locked()
        probing.set()
        await release.wait()
        return change == "resident"

    monkeypatch.setattr(pool, "_holds_resident_work", probe)
    eviction = asyncio.create_task(pool.evict_excess_idle(1))
    await asyncio.wait_for(probing.wait(), timeout=1)
    if change == "lease":
        old.leased_at = time.monotonic()
    elif change == "replacement":
        pool._connections["a"][""] = _held(_Client(idle=20), _LOADS)
    elif change == "busy":
        old.client.busy = True
    elif change == "session":
        await old.session_lock("running").acquire()
    elif change == "idle_count":
        newer.client.busy = True
    release.set()
    assert await asyncio.wait_for(eviction, timeout=1) == []
    assert not old.client.closed and not newer.client.closed


async def test_concurrent_idle_evictions_close_each_connection_once(monkeypatch: pytest.MonkeyPatch) -> None:
    clients = [_Client(idle=idle) for idle in (30, 20, 10)]
    pool = _pool_holding(**{name: _held(client, _LOADS) for name, client in zip("abc", clients)})
    probing = asyncio.Event()
    release = asyncio.Event()

    async def probe(connection):
        probing.set()
        await release.wait()
        return False

    monkeypatch.setattr(pool, "_holds_resident_work", probe)
    first = asyncio.create_task(pool.evict_excess_idle(1))
    await asyncio.wait_for(probing.wait(), timeout=1)
    second = asyncio.create_task(pool.evict_excess_idle(1))
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.wait_for(asyncio.gather(first, second), timeout=1)
    assert sorted(name for names in results for name in names) == ["a", "b"]
    assert clients[0].closed and clients[1].closed and not clients[2].closed


async def test_idle_eviction_logs_removals_and_close_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = Mock()
    monkeypatch.setattr(pool_mod, "logger", logger)
    clients = [_Client(idle=idle) for idle in (30, 20, 10)]
    pool = _pool_holding(**{name: _held(client, _LOADS) for name, client in zip("abc", clients)})
    failure = RuntimeError("close failed")

    async def broken_close():
        raise failure

    monkeypatch.setattr(clients[0], "close", broken_close)
    assert await pool.evict_excess_idle(1) == ["a", "b"]
    assert pool.live("a") == [] and pool.live("b") == []
    assert clients[1].closed and not clients[2].closed
    assert logger.info.call_count == 2
    assert {call.args[1] for call in logger.info.call_args_list} == {"a", "b"}
    logger.warning.assert_called_once_with("acp agent {!r}: an idle eviction close did not finish: {!r}", "a", failure)

