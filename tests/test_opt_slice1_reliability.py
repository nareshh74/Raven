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
from raven.agent.subagent.live_control import LiveDelegation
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
    assert raven_loop._soft_deadline_delay(30.0) == pytest.approx(25.5)
    assert raven_loop._soft_deadline_delay(15.0) is None
    assert raven_loop._soft_deadline_delay(2.0, min_limit=0.0) == pytest.approx(1.7)
    assert raven_loop._soft_deadline_delay(None) is None
    assert raven_loop._soft_deadline_delay(0.0) is None
    assert raven_loop._soft_deadline_delay(-5.0) is None
    assert raven_loop._soft_deadline_delay(float("inf")) is None


async def test_raven_loop_soft_deadline_triggers_wrap_up_without_setting_reported_early(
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
    backend._min_soft_deadline_s = 0.0
    reap_mock = AsyncMock(return_value="")
    monkeypatch.setattr(raven_loop, "reap_execution", reap_mock)

    with activity.collecting() as did:
        out = await backend.run("gather findings", task_id="soft-1", workspace=tmp_path, executor=None)

    assert out == "wrapped-up partial findings"
    assert did.reported_early is False
    assert len(provider.calls) >= 2
    assert not provider.calls[-1]["tools"]
    assert "Approaching execution timeout" in provider.calls[-1]["messages"][-1]["content"]
    reap_mock.assert_not_called()


async def test_raven_loop_manual_report_now_still_sets_reported_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _SoftDeadlineProvider(step_delay=0.05)
    backend = raven_loop.RavenLoopBackend(
        provider=provider,
        model="stub",
        agent_home=tmp_path,
        timeout=60.0,
        max_iterations=80,
    )
    monkeypatch.setattr(raven_loop, "reap_execution", AsyncMock(return_value=""))

    with activity.collecting() as did:
        did.control = LiveDelegation(
            call_id="manual-1",
            agent="default",
            instance="inst-1",
            interrupt=AsyncMock(),
        )
        async def trigger_manual() -> None:
            while did.control.report_now is None:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.08)
            await did.control.report_now()

        trigger = asyncio.create_task(trigger_manual())
        try:
            out = await backend.run("gather findings", task_id="manual-1", workspace=tmp_path, executor=None)
        finally:
            await trigger

    assert out == "wrapped-up partial findings"
    assert did.reported_early is True


async def test_raven_loop_timeout_none_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = raven_loop.RavenLoopBackend(
        provider=_SoftDeadlineProvider(),
        model="stub",
        agent_home=tmp_path,
        timeout=30.0,
    )
    backend.timeout = None  # type: ignore[assignment]
    monkeypatch.setattr(backend, "_run", AsyncMock(return_value="ok"))

    out = await backend.run("task", task_id="none-timeout", workspace=tmp_path, executor=None)
    assert out == "ok"


async def test_raven_loop_hard_timeout_retains_partial_progress_and_cancels_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = raven_loop.RavenLoopBackend(
        provider=_SoftDeadlineProvider(),
        model="stub",
        agent_home=tmp_path,
        timeout=0.05,
    )
    backend._min_soft_deadline_s = 0.0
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
    assert cli_agent._bounded_tail("abcdef", limit=0) == ""
    assert cli_agent._bounded_tail("abcdef", limit=2) == "ef"
    assert cli_agent._bounded_tail("abcdef", limit=3) == "def"
    assert cli_agent._bounded_tail("abcdef", limit=4) == "...f"
    wide = "α" * 1200 + "END"
    msg = cli_agent._timeout_message("x", 5, wide, "")
    assert msg.startswith("CLI agent 'x' timed out after 5s (stdout tail: ...")
    assert msg.endswith("END)")


def test_cli_agent_tail_from_chunks_slices_trailing_bytes_utf8_safely() -> None:
    utf8_chunk = ("caf\u00e9-" * 300).encode("utf-8")
    chunks = [b"A" * 100_000, utf8_chunk, b"TAIL_MARKER"]
    tail = cli_agent._tail_from_chunks(chunks, max_bytes=64)
    assert tail.endswith("TAIL_MARKER")
    assert "\ufffd" not in tail
    assert len(tail.encode("utf-8")) <= 64

    lines = [f"line-{i}" for i in range(5000)]
    line_tail = cli_agent._tail_from_lines(lines, max_chars=40)
    assert "line-4999" in line_tail
    assert "line-0" not in line_tail


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd.exe command-line overflow protection")
async def test_direct_executor_windows_case2_direct_createprocess_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_scripts: list[str] = []
    real_write = DirectExecutor._write_win_temp_script

    def tracking_write(escaped: str) -> str:
        path = real_write(escaped)
        created_scripts.append(path)
        return path

    monkeypatch.setattr(DirectExecutor, "_write_win_temp_script", staticmethod(tracking_write))

    utf8_prefix = "caf\u00e9 \u2014 \u03b1\u03b2\u03b3 "
    payload = utf8_prefix + ("x" * 10500)
    cmd = (
        f'"{sys.executable}" -X utf8 -c '
        f'"import sys; s = {payload!r}; '
        f"print('%s:%d:%d:%s' % ('ok', len(s), 10 % 3, s[:10])); "
        f'sys.exit(42)"'
    )
    assert len(cmd) > _WIN_CMD_SPILL_THRESHOLD

    executor = DirectExecutor()
    result = await executor.exec(cmd, cwd=str(tmp_path), timeout=30)

    assert result.exit_code == 42
    assert result.stdout.strip() == f"ok:{len(payload)}:1:{utf8_prefix[:10]}"
    assert created_scripts == []

    sleep_pad = "a" * 8000
    timeout_cmd = f'"{sys.executable}" -c "import time; _ = {sleep_pad!r}; time.sleep(10)"'
    timeout_res = await executor.exec(timeout_cmd, cwd=str(tmp_path), timeout=1)
    assert timeout_res.exit_code == -1
    assert "Timed out after 1s" in timeout_res.stderr
    assert created_scripts == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd.exe command-line overflow protection")
async def test_direct_executor_windows_case3_multiline_cmd_spill_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_scripts: list[str] = []
    real_write = DirectExecutor._write_win_temp_script

    def tracking_write(escaped: str) -> str:
        path = real_write(escaped)
        created_scripts.append(path)
        return path

    monkeypatch.setattr(DirectExecutor, "_write_win_temp_script", staticmethod(tracking_write))

    escaped = DirectExecutor._escape_win_batch_command(
        "set FOO=bar\necho %FOO% %ERRORLEVEL% %CD% %ProgramFiles(x86)% 100%",
        {"ProgramFiles(x86)": r"C:\Program Files (x86)"},
    )
    assert "%FOO%" in escaped
    assert "%ERRORLEVEL%" in escaped
    assert "%CD%" in escaped
    assert "%ProgramFiles(x86)%" in escaped
    assert "100%%" in escaped

    out_file = tmp_path / "redir.txt"
    pad_lines = "\n".join(f"rem {'v' * 2000}" for _ in range(5))
    cmd = (
        f"set LOCAL_X=ok\n"
        f"{pad_lines}\n"
        f'echo %LOCAL_X%:%ERRORLEVEL% > "{out_file}"\n'
        f'"{sys.executable}" -c "print(\'piped\')" | "{sys.executable}" -c "import sys; print(sys.stdin.read().strip())"\n'
        f'"{sys.executable}" -c "import sys; sys.exit(7)"'
    )
    assert len(cmd) > 10000

    executor = DirectExecutor()
    res = await executor.exec(cmd, cwd=str(tmp_path), timeout=30)
    assert res.exit_code == 7
    assert res.stdout.strip() == "piped"
    assert out_file.read_text(encoding="utf-8").strip() == "ok:0"
    assert len(created_scripts) == 1
    assert not os.path.exists(created_scripts[0])

    sleep_cmd = f"{pad_lines}\n\"{sys.executable}\" -c \"import time; time.sleep(10)\""
    res_to = await executor.exec(sleep_cmd, cwd=str(tmp_path), timeout=1)
    assert res_to.exit_code == -1
    assert "Timed out after 1s" in res_to.stderr
    assert len(created_scripts) == 2
    assert not os.path.exists(created_scripts[1])

    task = asyncio.create_task(executor.exec(sleep_cmd, cwd=str(tmp_path), timeout=30))
    await asyncio.sleep(0.25)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(created_scripts) == 3
    assert not os.path.exists(created_scripts[2])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd.exe command-line overflow protection")
async def test_direct_executor_windows_case4_over_limit_single_line_shell_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_scripts: list[str] = []
    real_write = DirectExecutor._write_win_temp_script

    def tracking_write(escaped: str) -> str:
        path = real_write(escaped)
        created_scripts.append(path)
        return path

    monkeypatch.setattr(DirectExecutor, "_write_win_temp_script", staticmethod(tracking_write))

    executor = DirectExecutor()
    pad = "x" * 8500
    pipe_cmd = (
        f'"{sys.executable}" -c "print({pad!r}[:12])" | '
        f'"{sys.executable}" -c "import sys; sys.exit(42)"'
    )
    pipe_res = await executor.exec(pipe_cmd, cwd=str(tmp_path), timeout=30)
    assert pipe_res.exit_code == 1
    assert "8,191-character single-line limit" in pipe_res.stderr
    assert pipe_res.stdout == ""

    echo_cmd = f"echo {'A' * 10000} && echo AFTER"
    echo_res = await executor.exec(echo_cmd, cwd=str(tmp_path), timeout=30)
    assert echo_res.exit_code == 1
    assert "8,191-character single-line limit" in echo_res.stderr
    assert echo_res.stdout == ""

    assert created_scripts == []
