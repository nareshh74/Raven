"""Focused unit tests for Slice 1 reliability optimizations (REL-1 and REL-2)."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from raven.agent.subagent import activity
from raven.agent.subagent.backends import cli_agent, raven_loop
from raven.agent.subagent.instances import InstanceRegistry
from raven.contracts.llm_provider import LLMResponse, ToolCallRequest
from raven.sandbox.direct_executor import DirectExecutor, _WIN_CMD_SPILL_THRESHOLD
from raven.utils.commands import command_quote


class _SoftDeadlineProvider:
    def __init__(self, *, step_delay: float = 0.08) -> None:
        self.calls: list[dict] = []
        self._step_delay = step_delay

    async def chat(self, messages, tools=None, model=None, max_tokens=None, temperature=None, **kwargs):
        self.calls.append({"tools": tools, "messages": list(messages)})
        if tools:
            await asyncio.sleep(self._step_delay)
            return LLMResponse(
                content=f"step {len(self.calls)} findings",
                tool_calls=[
                    ToolCallRequest(
                        id=f"tc-{len(self.calls)}",
                        name="list_dir",
                        arguments={"path": "."},
                    )
                ],
                finish_reason="tool_calls",
            )
        return LLMResponse(content="wrapped-up partial findings", tool_calls=[], finish_reason="stop")

    async def chat_with_retry(self, messages, tools=None, model=None, max_tokens=None, temperature=None, **kwargs):
        return await self.chat(messages, tools=tools, model=model, max_tokens=max_tokens, temperature=temperature, **kwargs)

    async def chat_stream(self, messages, tools=None, model=None, max_tokens=None, temperature=None, on_delta=None, **kwargs):
        return await self.chat(messages, tools=tools, model=model, max_tokens=max_tokens, temperature=temperature, **kwargs)


def test_soft_deadline_delay_scales_for_production_and_short_limits() -> None:
    assert raven_loop._soft_deadline_delay(900.0) == 855.0
    assert raven_loop._soft_deadline_delay(300.0) == 255.0
    assert raven_loop._soft_deadline_delay(2.0) == pytest.approx(1.7)
    assert raven_loop._soft_deadline_delay(0.0) is None
    assert raven_loop._soft_deadline_delay(-5.0) is None
    assert raven_loop._soft_deadline_delay(float("inf")) is None


async def test_raven_loop_soft_deadline_triggers_wrap_up_before_hard_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _SoftDeadlineProvider(step_delay=0.05)
    backend = raven_loop.RavenLoopBackend(
        provider=provider,
        model="stub",
        agent_home=tmp_path,
        timeout=2.5,
        max_iterations=80,
    )
    monkeypatch.setattr(raven_loop, "reap_execution", AsyncMock(return_value=""))

    with activity.collecting() as did:
        out = await backend.run("gather findings", task_id="soft-1", workspace=tmp_path, executor=None)

    assert out == "wrapped-up partial findings"
    assert did.reported_early is True
    assert len(provider.calls) >= 2
    assert not provider.calls[-1]["tools"]


async def test_raven_loop_hard_timeout_retains_partial_progress_and_cancels_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = raven_loop.RavenLoopBackend(
        provider=_SoftDeadlineProvider(),
        model="stub",
        agent_home=tmp_path,
        timeout=0.05,
    )
    monkeypatch.setattr(raven_loop, "reap_execution", AsyncMock(return_value=""))

    handles: list[asyncio.TimerHandle] = []
    loop = asyncio.get_running_loop()
    real_call_later = loop.call_later

    def tracking_call_later(delay, callback, *args, **kwargs):
        handle = real_call_later(delay, callback, *args, **kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(loop, "call_later", tracking_call_later)

    async def stalled(*args, **kwargs):
        activity.note_transcript(
            [
                {
                    "role": "assistant",
                    "content": "inspected executor and loop timeout",
                    "tool_calls": [{"function": {"name": "read_file"}}],
                }
            ]
        )
        await asyncio.Event().wait()

    monkeypatch.setattr(backend, "_run", stalled)

    with activity.collecting():
        with pytest.raises(TimeoutError) as exc_info:
            await backend.run("task", task_id="hard-1", workspace=tmp_path, executor=None)

    msg = str(exc_info.value)
    assert "Subagent hard-1 timed out after 0.05s" in msg
    assert "tools=1 (last: read_file)" in msg
    assert "inspected executor and loop timeout" in msg
    assert handles and handles[-1].cancelled()


async def test_raven_loop_cancels_soft_deadline_timer_on_fast_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = raven_loop.RavenLoopBackend(
        provider=_SoftDeadlineProvider(),
        model="stub",
        agent_home=tmp_path,
        timeout=30.0,
    )
    handles: list[asyncio.TimerHandle] = []
    loop = asyncio.get_running_loop()
    real_call_later = loop.call_later

    def tracking_call_later(delay, callback, *args, **kwargs):
        handle = real_call_later(delay, callback, *args, **kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(loop, "call_later", tracking_call_later)
    monkeypatch.setattr(backend, "_run", AsyncMock(return_value="done"))

    out = await backend.run("task", task_id="fast-1", workspace=tmp_path, executor=None)
    assert out == "done"
    assert handles and handles[-1].cancelled()


async def test_cli_agent_local_timeout_preserves_bounded_stdout_and_stderr_tails(tmp_path: Path) -> None:
    script = tmp_path / "slow_cli.py"
    script.write_text(
        "import sys, time\n"
        "sys.stdout.write('O' * 1500 + 'STDOUT_TAIL_MARK\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stderr.write('E' * 1500 + 'STDERR_TAIL_MARK\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    backend = cli_agent.CliAgentBackend(
        name="slow-cli",
        command=f"{command_quote(sys.executable)} {command_quote(str(script))}",
        timeout=2.0,
        registry=InstanceRegistry(path=tmp_path / "inst.json"),
    )

    with pytest.raises(cli_agent.CliAgentTimeoutError) as exc_info:
        await backend.run("hello", task_id="cli-to-1", workspace=tmp_path, executor=None)

    msg = str(exc_info.value)
    assert "CLI agent 'slow-cli' timed out after 2.0s" in msg
    assert "STDOUT_TAIL_MARK" in msg
    assert "STDERR_TAIL_MARK" in msg
    assert "..." in msg
    assert len(msg) < 2300


def test_cli_agent_timeout_message_handles_utf8_and_empty_buffers() -> None:
    assert cli_agent._timeout_message("x", 5, "", "") == "CLI agent 'x' timed out after 5s"
    wide = "α" * 1200 + "END"
    msg = cli_agent._timeout_message("x", 5, wide, "")
    assert msg.startswith("CLI agent 'x' timed out after 5s (stdout tail: ...")
    assert msg.endswith("END)")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd.exe command-line overflow protection")
async def test_direct_executor_windows_long_command_with_percent_and_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_scripts: list[str] = []
    real_write = DirectExecutor._write_win_temp_script

    def tracking_write(command: str, env: dict[str, str]) -> str:
        path = real_write(command, env)
        created_scripts.append(path)
        return path

    monkeypatch.setattr(DirectExecutor, "_write_win_temp_script", staticmethod(tracking_write))

    payload = "x" * 10500
    cmd = (
        f'"{sys.executable}" -c '
        f'"import sys; s = {payload!r}; '
        f"print('%s:%d:%d' % ('ok', len(s), 10 % 3)); "
        f'sys.exit(7)"'
    )
    assert len(cmd) > _WIN_CMD_SPILL_THRESHOLD

    executor = DirectExecutor()
    result = await executor.exec(cmd, cwd=str(tmp_path), timeout=30)

    assert result.exit_code == 7
    assert result.stdout.strip() == "ok:10500:1"
    assert len(created_scripts) == 1
    assert not os.path.exists(created_scripts[0])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd.exe command-line overflow protection")
async def test_direct_executor_windows_long_command_deletes_temp_script_on_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_scripts: list[str] = []
    real_write = DirectExecutor._write_win_temp_script

    def tracking_write(command: str, env: dict[str, str]) -> str:
        path = real_write(command, env)
        created_scripts.append(path)
        return path

    monkeypatch.setattr(DirectExecutor, "_write_win_temp_script", staticmethod(tracking_write))

    pad = "a" * 8000
    cmd = f'"{sys.executable}" -c "import time; _ = {pad!r}; time.sleep(10)"'
    assert len(cmd) > _WIN_CMD_SPILL_THRESHOLD

    executor = DirectExecutor()
    res = await executor.exec(cmd, cwd=str(tmp_path), timeout=1)
    assert res.exit_code == -1
    assert "Timed out after 1s" in res.stderr
    assert len(created_scripts) == 1
    assert not os.path.exists(created_scripts[0])

    task = asyncio.create_task(executor.exec(cmd, cwd=str(tmp_path), timeout=30))
    await asyncio.sleep(0.25)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(created_scripts) == 2
    assert not os.path.exists(created_scripts[1])
