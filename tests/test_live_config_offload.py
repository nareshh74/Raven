"""Prove slow live-config reads leave the Windows gateway loop responsive."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import traceback
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

import raven.home
from raven.agent.loop import AgentLoop
from raven.agent.loop.bundles import ToolWiring, TurnPolicy
from raven.agent.subagent.backends.raven_loop import RavenLoopBackend
from raven.agent.subagent.delegate import DelegateTable, Worker, bind_delegate_for_turn, delegate_scope
from raven.agent.subagent.mcp_grant import LiveMcpSource
from raven.config import live
from raven.config.schema import PermissionsConfig, ToolSearchConfig
from raven.contracts.llm_provider import LLMResponse, ToolCallRequest
from raven.providers.base import LLMProvider


class _Provider(LLMProvider):
    def __init__(self, *answers: LLMResponse) -> None:
        super().__init__(api_key="test")
        self.answers = iter(answers)
        self.calls: list[dict[str, Any]] = []

    def get_default_model(self) -> str:
        return "stub"

    async def chat(self, messages, tools=None, **kwargs):
        return await self.chat_with_retry(messages, tools, **kwargs)

    async def chat_with_retry(self, messages, tools=None, **kwargs):
        self.calls.append({"messages": list(messages), "tools": tools or []})
        return next(self.answers)


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    path = tmp_path / "config.json"
    monkeypatch.setattr(raven.home, "_current_config_path", path)
    return path


def _host(workspace: Path, provider: _Provider) -> AgentLoop:
    return AgentLoop(
        provider=provider,
        workspace=workspace,
        model="stub",
        policy=TurnPolicy(max_iterations=2),
        tools=ToolWiring(tool_search_config=ToolSearchConfig(enabled=True)),
    )


async def _during_read(
    config: Path,
    monkeypatch: pytest.MonkeyPatch,
    caller: str,
    operation: Callable[[], Awaitable[Any]],
    *,
    check_on_loop: Callable[[], bool] | None = None,
) -> Any:
    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    read_bytes = Path.read_bytes
    ticks = 0
    on_loop_reads: list[str] = []

    def gated(path: Path) -> bytes:
        if path == config:
            frame = sys._getframe(1)
            while frame is not None and frame.f_code.co_name != caller:
                frame = frame.f_back
            if threading.get_ident() == owner:
                if frame is not None or (check_on_loop is not None and check_on_loop()):
                    on_loop_reads.append(
                        " -> ".join(f"{entry.name}:{entry.lineno}" for entry in traceback.extract_stack(limit=12)[:-1])
                    )
            elif frame is not None:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(10), "config gate was never released"
        return read_bytes(path)

    async def heartbeat() -> None:
        nonlocal ticks
        await started.wait()
        while not release.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    with monkeypatch.context() as patches:
        patches.setattr(Path, "read_bytes", gated)
        task = asyncio.ensure_future(operation())
        pulse = asyncio.create_task(heartbeat())
        ready = asyncio.create_task(started.wait())
        try:
            done, _ = await asyncio.wait({task, ready}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                await task
                assert not on_loop_reads, f"config reads on event loop: {sorted(set(on_loop_reads))}"
            assert ready in done, f"{caller} did not reach the config read"
            for _ in range(4):
                await asyncio.sleep(0.02)
            assert ticks >= 3 and not task.done()
            print(f"{caller}: heartbeat_ticks={ticks}; config_read=blocked; operation=pending")
        finally:
            release.set()
            for pending in (pulse, ready):
                pending.cancel()
            await asyncio.gather(pulse, ready, return_exceptions=True)
        result = await asyncio.wait_for(task, timeout=10)
        assert not on_loop_reads, f"config reads on event loop: {sorted(set(on_loop_reads))}"
        print(f"{caller}: config_reads_on_loop={len(on_loop_reads)}")
        return result


async def test_subagent_prompt_reads_live_skill_blocklist_off_loop(config, monkeypatch) -> None:
    for name in ("test-alpha", "test-bravo"):
        skill = config.parent / "skills" / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(f"---\nname: {name}\ndescription: Test {name}\n---\nBody.\n", encoding="utf-8")
    config.write_text('{"skillForge":{"blocklist":["test-alpha"]}}', encoding="utf-8")
    provider = _Provider(LLMResponse(content="done"))
    backend = RavenLoopBackend(provider=provider, model="stub", agent_home=config.parent, tools_allow={"read_file"})

    async def run() -> str:
        return await backend.run("test", task_id="prompt", workspace=config.parent, executor=None)

    assert await _during_read(config, monkeypatch, "build_subagent_prompt", run) == "done"
    system = provider.calls[0]["messages"][0]["content"]
    assert "<name>test-alpha</name>" not in system
    assert "<name>test-bravo</name>" in system


async def test_tool_search_reads_fresh_config_off_loop(config, monkeypatch) -> None:
    config.write_bytes(b'{"tools":{"disabledTools":["read_file"]}}')
    host = _host(config.parent, _Provider())
    search = host.tools.get("tool_search")
    assert search is not None
    host.tool_search_controller.refresh()

    async def search_names() -> set[str]:
        result = await search.execute(query="read file", limit=10)
        return {hit["name"] for hit in json.loads(result)} if result.startswith("[") else set()

    assert "read_file" not in await _during_read(config, monkeypatch, "search", search_names)
    previous = config.stat()
    config.write_bytes(b'{"tools":{"disabledTools":["list_dirx"]}}')
    os.utime(config, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    assert config.stat().st_mtime_ns == previous.st_mtime_ns
    assert config.stat().st_size == previous.st_size
    assert "read_file" in await search_names()
    config.write_bytes(b'{"tools":')
    assert "read_file" in await search_names()
    config.write_bytes(b'{"tools":{"disabledTools":["read_file"]}}')
    assert "read_file" not in await search_names()
    config.write_bytes(b'{"tools":')
    assert "read_file" not in await search_names()
    config.unlink()
    assert "read_file" in await search_names()


@pytest.mark.parametrize(
    ("caller", "path", "bind_worker_table"),
    [
        pytest.param("metadata_owner", "example.txt", False, id="metadata-owner"),
        pytest.param("live_dispatch_tools", "skills/example.txt", True, id="worker-table-note"),
        pytest.param("live_dispatch_tools", "example.txt", False, id="first-work-note"),
    ],
)
async def test_tool_call_metadata_resolution_reads_live_config_off_loop(
    config, monkeypatch, caller, path, bind_worker_table
) -> None:
    """Check dispatch with fixed permissions and no session definition snapshot."""
    config.write_bytes(b"{}")
    monkeypatch.delenv(raven.home.SUBAGENT_ENV_VAR, raising=False)
    monkeypatch.setattr(live, "permissions_config", lambda _live: PermissionsConfig())
    target = config.parent / path
    target.parent.mkdir(exist_ok=True)
    target.write_text("fixture contents", encoding="utf-8")
    provider = _Provider(
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="first",
                    name="tool_call",
                    arguments={"name": "read_file", "arguments": {"path": path}},
                )
            ],
        ),
        LLMResponse(content="done"),
    )
    host = _host(config.parent, provider)
    episode = 0
    dispatch_active = False
    tool_events = []
    if bind_worker_table:
        execute = host.tools.execute

        async def execute_and_bind(*args, **kwargs):
            result = await execute(*args, **kwargs)
            bind_delegate_for_turn(DelegateTable({"reader": Worker("reader", "fixture-agent")}))
            return result

        monkeypatch.setattr(host.tools, "execute", execute_and_bind)

    def on_step() -> None:
        nonlocal dispatch_active
        dispatch_active = episode == 0 and len(provider.calls) == 1

    async def on_episode_start(index: int) -> None:
        nonlocal episode, dispatch_active
        episode = index
        dispatch_active = False

    async def on_tool_event(kind: str, _data: dict[str, Any]) -> None:
        tool_events.append(kind)

    async def run():
        with delegate_scope(None):
            return await host._run_agent_loop(
                [{"role": "user", "content": f"read {path}"}],
                on_step=on_step,
                on_episode_start=on_episode_start,
                on_tool_event=on_tool_event,
            )

    final, _, messages, _ = await _during_read(config, monkeypatch, caller, run, check_on_loop=lambda: dispatch_active)
    assert final == "done"
    assert tool_events == ["start", "complete"]
    tool_message = next(message for message in messages if message["role"] == "tool")
    assert tool_message["name"] == "read_file"
    assert "fixture contents" in tool_message["content"]


@pytest.mark.parametrize("caller", ["withheld_names", "_withheld_here"])
async def test_subagent_mcp_wiring_reads_live_tool_switches_off_loop(config, monkeypatch, caller) -> None:
    config.write_bytes(b'{"tools":{"disabledTools":["read_file"]}}')
    host = _host(config.parent, _Provider())
    provider = _Provider(LLMResponse(content="done"))
    backend = RavenLoopBackend(
        provider=provider, model="stub", agent_home=config.parent, tools_allow={"read_file", "list_dir"}
    )
    backend.set_mcp_source(LiveMcpSource(dict, lambda: None, host.tools, host.tools.withheld_names))

    async def run() -> str:
        return await backend.run("test", task_id="mcp", workspace=config.parent, executor=None)

    assert await _during_read(config, monkeypatch, caller, run) == "done"
    names = {tool["function"]["name"] for tool in provider.calls[0]["tools"]}
    assert "read_file" not in names
    assert "list_dir" in names
