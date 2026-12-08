"""DirectExecutor: runs commands directly on the host process (no isolation)."""

from __future__ import annotations

import asyncio
import ctypes
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from loguru import logger

from raven.sandbox.interfaces import ExecResult, SandboxExecutor
from raven.utils.processes import windows_no_window_kwargs

_DEFAULT_TIMEOUT = 60
_MAX_TIMEOUT = 600
_READ_CHUNK = 65536
_WIN_CMD_SPILL_THRESHOLD = 7500
_WIN_CMD_LINE_LIMIT = 8000
_WIN_CREATEPROCESS_LIMIT = 32500
_WIN_SHELL_METACHARS = frozenset("|&><^()")
_WIN_BATCH_SUFFIXES = (".bat", ".cmd")
_WIN_TASKKILL_TIMEOUT_S = 5.0
_WIN_DYNAMIC_VARS = frozenset({
    "CD",
    "DATE",
    "TIME",
    "RANDOM",
    "ERRORLEVEL",
    "CMDEXTVERSION",
    "CMDCMDLINE",
    "HIGHESTNUMANODENUMBER",
})
_WIN_ENV_VAR_RE = re.compile(r"%([A-Za-z0-9_() .+-]+?)(?::[^%\r\n]+)?%")
_WIN_SET_VAR_RE = re.compile(r'(?i)(?:^|[&|(\r\n]\s*)set\s+(?:/[ap]\s+)?"?([A-Za-z0-9_() .+-]+)=')
# The StreamReader limit ``create_subprocess_shell`` applies when none is given.
_STREAM_LIMIT = 2**16
# How long a finished command's pipes get to reach EOF before the call returns
# without them. Ordinary commands close both within a loop iteration or two of
# the exit notice, so this is headroom for scheduling, not a wait anyone
# expects to use; a command that leaves a process behind pays it in full, and
# 60 s was the price before. Bounded by the caller's deadline in ``exec``.
_DETACHED_PIPE_GRACE = 1.0

# DirectExecutor runs on the host with no isolation, so commands the agent is
# coaxed into running (via prompt injection) would otherwise inherit every host
# env var — including credentials. Pass only a minimal, non-sensitive baseline
# plus whatever the caller explicitly supplies.
_ENV_ALLOWLIST = (
    # Locale / shell basics
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "USER",
    "LOGNAME",
    "SHELL",
    "PWD",
    "TZ",
    "TMPDIR",
    # Language runtimes (so python / node / venv-based tools resolve correctly)
    "PYTHONPATH",
    "VIRTUAL_ENV",
    # This instance's own identity: which home a `raven ...` child resolves its
    # config, registry and stores against. Paths, not secrets. Measured
    # 2026-08-31 on a cold-start test: the loop ran `raven ops connection add`
    # from a tool call, this filter stripped RAVEN_HOME, and the row landed in
    # the default home rather than the one this instance and its sub-agents
    # read -- so the machine the owner had just registered stayed invisible,
    # and the loop offered to ssh in by hand.
    "RAVEN_HOME",
    "RAVEN_CONNECTIONS",
    # TLS trust + proxy (so git / curl / https tools work behind corp setups).
    # These are config, not crown-jewel secrets (API keys / cloud creds / SSH
    # are deliberately NOT here).
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    # Windows OS basics: absent on POSIX (filtered out by baseline_env), but
    # required on Windows for cmd.exe/PowerShell and any spawned tool to
    # resolve temp dirs, the user profile, and system DLLs. Omitting these
    # leaves the child with no SystemRoot/TEMP/etc. (temp files land in cwd,
    # SSL/winsock/.NET tools fail). None are crown-jewel secrets.
    "SystemRoot",
    "SystemDrive",
    "windir",
    "COMSPEC",
    "ComSpec",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "USERNAME",
    "USERDOMAIN",
)


def baseline_env() -> dict[str, str]:
    """The host environment a command may see: the allowlist above, nothing else."""
    from raven.sandbox.compat_bin import with_compat

    env = {k: v for k in _ENV_ALLOWLIST if (v := os.environ.get(k)) is not None}
    if "PATH" in env:
        env["PATH"] = with_compat(env["PATH"])
    return env


class _ExitNotifyingProtocol(asyncio.subprocess.SubprocessStreamProtocol):
    """The protocol ``create_subprocess_shell`` builds, plus an exit signal
    that does not wait for the pipes.

    ``Process.wait()`` cannot be that signal. asyncio wakes its waiters from
    ``_call_connection_lost``, and ``_try_finish`` schedules that only once
    every pipe has disconnected (CPython 3.12 ``base_subprocess.py``). A
    command that leaves a background child behind -- ``server & curl ...`` --
    exits at once while the child keeps the inherited stdout open, so
    ``wait()`` hangs for the child's whole life and the caller's timeout fires
    on a command that finished in seconds. ``process_exited`` runs as soon as
    the child watcher reports the shell, after the return code is recorded,
    and that is the moment ``exec`` waits on.
    """

    def __init__(self, exited: asyncio.Event, *, limit: int, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(limit=limit, loop=loop)
        self._exited = exited

    def process_exited(self) -> None:
        super().process_exited()
        self._exited.set()


class _PipeDrain:
    """Reads one pipe to EOF, keeping what arrives until ``release`` is called.

    The read end stays open on purpose after ``exec`` has returned. Closing it
    would hand whatever still holds the write end -- the server the command
    just started -- EPIPE or SIGPIPE on its next log line, killing it silently
    where the timeout at least killed it loudly. Leaving it unread is no
    better: once the kernel pipe buffer and the reader's own buffer are full,
    that process blocks on write. So a released drain keeps reading and drops
    what it reads, at the cost of one pipe fd and one idle task for as long as
    that process lives; both go away with its EOF.
    """

    def __init__(self, stream: asyncio.StreamReader | None, name: str, transport: asyncio.SubprocessTransport) -> None:
        self.data = bytearray()
        self._keep = True
        self._transport = transport
        self.task = asyncio.get_running_loop().create_task(self._run(stream), name=name)

    async def _run(self, stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        try:
            while chunk := await stream.read(_READ_CHUNK):
                if self._keep:
                    self.data.extend(chunk)
        except asyncio.CancelledError:
            # Nothing in this module cancels a drain; the loop's shutdown does
            # (``asyncio.run`` cancels every pending task before closing). The
            # read end goes with it: left open, the transport closes itself
            # from ``__del__`` once the loop is gone and prints "Event loop is
            # closed" on the way out of the process.
            self._transport.close()
            raise

    def release(self) -> None:
        self._keep = False


class DirectExecutor(SandboxExecutor):
    """No-op sandbox: runs commands directly on the host (current behavior)."""

    @property
    def is_sandboxed(self) -> bool:
        return False

    @staticmethod
    def _kill_process_group(process: asyncio.subprocess.Process, pgid: int) -> None:
        """SIGKILL the whole group, not just the shell.

        ``create_subprocess_shell`` runs ``sh -c <command>``, and the shell is
        rarely the process doing the work: ``sh -c "npm test"`` leaves node as a
        child, so ``process.kill()`` reaps the shell and lets the child keep
        running, keep the pipes open, and keep writing to the workspace.

        ``pgid`` must be the value captured at spawn time rather than
        ``os.getpgid(process.pid)`` read now: the shell may already have exited
        and had its pid recycled, and signalling a recycled pid would kill an
        unrelated group. Same reasoning as
        ``CliAgentBackend._kill_process_group``.
        """
        if not hasattr(os, "killpg"):
            if sys.platform == "win32" and pgid:
                for attempt in (1, 2):
                    try:
                        result = subprocess.run(
                            ["taskkill", "/PID", str(pgid), "/T", "/F"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=_WIN_TASKKILL_TIMEOUT_S,
                            check=False,
                            **windows_no_window_kwargs(),
                        )
                        if result.returncode in (0, 128):  # 128: process already gone
                            break
                        failure: object = f"exit {result.returncode}"
                    except (OSError, subprocess.SubprocessError) as exc:
                        failure = exc
                    if attempt == 2 or isinstance(failure, subprocess.TimeoutExpired):
                        logger.warning("taskkill /T /F failed for pid {}: {}; falling back to kill()", pgid, failure)
                        break
                    time.sleep(0.05)
            try:
                process.kill()
            except ProcessLookupError:
                pass
            return
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    @staticmethod
    def _has_unquoted_win_metachars(command: str) -> bool:
        in_quotes = False
        for ch in command:
            if ch == '"':
                in_quotes = not in_quotes
            elif not in_quotes and ch in _WIN_SHELL_METACHARS:
                return True
        return in_quotes

    @staticmethod
    def _has_win_env_expansion(command: str, env: dict[str, str]) -> bool:
        known_vars = {k.upper() for k in env} | _WIN_DYNAMIC_VARS
        return any(match.group(1).upper() in known_vars for match in _WIN_ENV_VAR_RE.finditer(command))

    @staticmethod
    def _win_split_argv(command: str) -> list[str] | None:
        if sys.platform != "win32":
            return None
        shell32 = ctypes.windll.shell32
        kernel32 = ctypes.windll.kernel32
        shell32.CommandLineToArgvW.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
        shell32.CommandLineToArgvW.restype = ctypes.POINTER(ctypes.c_wchar_p)
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree.restype = ctypes.c_void_p
        argc = ctypes.c_int(0)
        ptr = shell32.CommandLineToArgvW(command, ctypes.byref(argc))
        if not ptr:
            return None
        try:
            return [ptr[i] for i in range(argc.value)]
        finally:
            kernel32.LocalFree(ptr)

    @classmethod
    def _resolve_win_direct_argv(cls, command: str, env: dict[str, str]) -> list[str] | None:
        if "\n" in command or "\r" in command:
            return None
        if cls._has_unquoted_win_metachars(command) or cls._has_win_env_expansion(command, env):
            return None
        argv = cls._win_split_argv(command)
        if not argv or not argv[0]:
            return None
        resolved = shutil.which(argv[0], path=env.get("PATH"))
        if not resolved or resolved.lower().endswith(_WIN_BATCH_SUFFIXES):
            return None
        direct_argv = [resolved, *argv[1:]]
        if len(subprocess.list2cmdline(direct_argv)) > _WIN_CREATEPROCESS_LIMIT:
            return None
        return direct_argv

    @staticmethod
    def _escape_win_batch_command(command: str, env: dict[str, str]) -> str:
        known_vars = {k.upper() for k in env} | _WIN_DYNAMIC_VARS
        for m in _WIN_SET_VAR_RE.finditer(command):
            known_vars.add(m.group(1).strip().upper())
        out: list[str] = []
        pos = 0
        for match in _WIN_ENV_VAR_RE.finditer(command):
            out.append(command[pos : match.start()].replace("%", "%%"))
            if match.group(1).upper() in known_vars:
                out.append(match.group(0))
            else:
                out.append(match.group(0).replace("%", "%%"))
            pos = match.end()
        out.append(command[pos:].replace("%", "%%"))
        return "".join(out)

    @classmethod
    def _write_win_temp_script(cls, escaped: str) -> str:
        fd, path = tempfile.mkstemp(prefix="raven_exec_", suffix=".cmd")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(f"@echo off\r\nchcp 65001 >nul\r\n{escaped}\r\n".encode("utf-8"))
        except BaseException:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return path

    @staticmethod
    async def _spawn(
        command: str,
        cwd: str | None,
        env: dict[str, str],
        *,
        script_path: str | None = None,
        direct_argv: list[str] | None = None,
    ) -> tuple[asyncio.subprocess.Process, asyncio.Event, asyncio.SubprocessTransport]:
        """``create_subprocess_shell`` with the exit event wired in; see ``_ExitNotifyingProtocol``."""
        loop = asyncio.get_running_loop()
        exited = asyncio.Event()
        if direct_argv is not None:
            transport, protocol = await loop.subprocess_exec(
                lambda: _ExitNotifyingProtocol(exited, limit=_STREAM_LIMIT, loop=loop),
                *direct_argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
                start_new_session=True,
                **windows_no_window_kwargs(),
            )
            return asyncio.subprocess.Process(transport, protocol, loop), exited, transport
        if script_path is not None:
            comspec = env.get("COMSPEC") or os.environ.get("COMSPEC") or "cmd.exe"
            transport, protocol = await loop.subprocess_exec(
                lambda: _ExitNotifyingProtocol(exited, limit=_STREAM_LIMIT, loop=loop),
                comspec,
                "/d",
                "/c",
                script_path,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
                start_new_session=True,
                **windows_no_window_kwargs(),
            )
            return asyncio.subprocess.Process(transport, protocol, loop), exited, transport
        transport, protocol = await loop.subprocess_shell(
            lambda: _ExitNotifyingProtocol(exited, limit=_STREAM_LIMIT, loop=loop),
            command,
            # Pointed at /dev/null rather than inherited, so a read returns
            # EOF at once -- an open read-only fd, not a closed one, and the
            # same thing the background executor passes. Inherited, the command
            # shares this process's stdin -- and when raven runs as an ACP
            # sub-agent that is the pipe the client answers permission
            # requests on. A command that
            # reads its stdin (ssh without -n, cat, python3 -) then consumes the
            # frames arriving while it runs, and every other session sharing the
            # process waits out the 300 s approval deadline on an answer that was
            # written and eaten. Measured 2026-09-15: four sessions, one process,
            # 18 of 183 approvals lost, each inside another session's ssh.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
            # Own session, so the shell's pid doubles as its group's pgid and a
            # cancelled turn can kill the whole tree instead of only the shell.
            start_new_session=True,
            **windows_no_window_kwargs(),
        )
        return asyncio.subprocess.Process(transport, protocol, loop), exited, transport

    @staticmethod
    async def _settle(drains: tuple[_PipeDrain, ...], grace: float) -> None:
        """Give the pipes ``grace`` seconds to reach EOF, then stop keeping what they carry.

        A command whose children have all exited closes both pipes within a
        loop iteration or two of its exit notice; the grace only absorbs the
        ordering between the child watcher's callback and the selector's.
        Pipes still open past it belong to a process the shell did not wait
        for, and what that process writes from here on is nobody's output.
        """
        await asyncio.wait([drain.task for drain in drains], timeout=grace)
        for drain in drains:
            drain.release()
            if drain.task.done() and not drain.task.cancelled() and (exc := drain.task.exception()) is not None:
                raise exc

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        timeout: int | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        effective_timeout = min(
            _DEFAULT_TIMEOUT if timeout is None else timeout,
            _MAX_TIMEOUT,
        )
        merged_env = {**baseline_env(), **(env or {})}
        direct_argv: list[str] | None = None
        script_path: str | None = None
        if sys.platform == "win32" and len(command) >= _WIN_CMD_SPILL_THRESHOLD:
            direct_argv = self._resolve_win_direct_argv(command, merged_env)
            if direct_argv is None:
                normalized = command.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
                escaped = self._escape_win_batch_command(normalized, merged_env)
                max_line_len = max((len(line) for line in escaped.split("\r\n")), default=0)
                if max_line_len > _WIN_CMD_LINE_LIMIT:
                    return ExecResult(
                        stdout="",
                        stderr=(
                            f"Command line exceeds Windows cmd.exe 8,191-character single-line limit "
                            f"(longest line is {max_line_len} chars) and contains shell syntax or "
                            f"built-ins that cannot bypass cmd.exe. Split across multiple lines or "
                            f"run via a script file.\n"
                        ),
                        exit_code=1,
                    )
                script_path = self._write_win_temp_script(escaped)
        try:
            process, exited, transport = await self._spawn(
                command,
                cwd,
                merged_env,
                script_path=script_path,
                direct_argv=direct_argv,
            )
            # Read before the first await: this is the last point where the pid is
            # guaranteed to still belong to the shell we just spawned.
            pgid = process.pid
            deadline = asyncio.get_running_loop().time() + effective_timeout

            # Drained into buffers this frame owns rather than through
            # ``communicate()``: a timeout cancels whatever is being awaited, and
            # communicate's reads take the output already produced down with them.
            # The command that outruns the clock is usually the last of several
            # joined by ``;``, so that output is the only account of the steps
            # that did finish -- discarding it spends the whole timeout to say
            # nothing and leaves the caller no choice but to run them again.
            drains = (
                _PipeDrain(process.stdout, "exec-stdout", transport),
                _PipeDrain(process.stderr, "exec-stderr", transport),
            )

            try:
                await asyncio.wait_for(exited.wait(), timeout=effective_timeout)
            except asyncio.TimeoutError:
                self._kill_process_group(process, pgid)
                try:
                    await asyncio.wait_for(exited.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
                await self._settle(drains, _DETACHED_PIPE_GRACE)
                # Note first, partial stderr under it: ExecResult.as_text renders
                # this as "STDERR:\n<stderr>", and oncall-flow's cap-kill hook
                # anchors on "Timed out after" sitting directly after that header.
                # A capped command has usually written something by then, so
                # appending the note instead would hide the kill from the one
                # reader that routes it away from a retry.
                note = f"Timed out after {effective_timeout}s"
                partial_err = drains[1].data.decode("utf-8", errors="replace")
                return ExecResult(
                    stdout=drains[0].data.decode("utf-8", errors="replace"),
                    stderr=f"{note}\n{partial_err}" if partial_err else note,
                    exit_code=-1,
                )
            except asyncio.CancelledError:
                # Without this branch a cancelled turn drops the process object and
                # the command survives for the life of the Raven process:
                # ``CancelledError`` derives from ``BaseException``, so neither
                # ``ExecTool.execute``'s nor ``ToolRegistry.execute``'s
                # ``except Exception`` ever sees it.
                self._kill_process_group(process, pgid)
                for drain in drains:
                    drain.release()
                try:
                    await asyncio.wait_for(exited.wait(), timeout=5.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    # A second cancellation interrupts the reap. The SIGKILL above
                    # has already landed either way, so the corpse is left to
                    # asyncio's child watcher rather than held onto here.
                    pass
                raise
            remaining = max(deadline - asyncio.get_running_loop().time(), 0.0)
            await self._settle(drains, min(_DETACHED_PIPE_GRACE, remaining))
            return ExecResult(
                stdout=drains[0].data.decode("utf-8", errors="replace"),
                stderr=drains[1].data.decode("utf-8", errors="replace"),
                exit_code=process.returncode,
            )
        finally:
            if script_path is not None:
                try:
                    os.unlink(script_path)
                except OSError:
                    pass
