"""Gateway drain/admission env must never reach a spawned ACP child (-32099)."""

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from raven.agent.subagent.backends import env as backend_env
from raven.cli import acp_commands
from raven.spine import ChatType, Origin, OriginPools, Scheduler, Source, TurnOutcome, TurnRequest, Usage

_HOST_ONLY = ("RAVEN_ADMISSION_SEALED", "RAVEN_GATEWAY_ROLE")


@pytest.fixture
def fresh_capture(monkeypatch):
    monkeypatch.setattr(backend_env, "_LOGIN_ENV", None)
    monkeypatch.setattr(backend_env, "_LOGIN_ENV_FAILED", False)
    monkeypatch.setenv("RAVEN_ADMISSION_SEALED", "1")
    monkeypatch.setenv("RAVEN_GATEWAY_ROLE", "draining")


def test_login_shell_env_strips_gateway_lifecycle_vars_from_result_and_cache(fresh_capture, monkeypatch):
    monkeypatch.setattr(backend_env, "_capture_now", lambda **_: dict(os.environ))
    monkeypatch.setattr(backend_env, "_remember_launch_path", lambda _env: None)
    child_env = backend_env.login_shell_env()
    assert not any(key in child_env for key in _HOST_ONLY)
    assert backend_env._LOGIN_ENV is not None
    assert not any(key in backend_env._LOGIN_ENV for key in _HOST_ONLY)
    assert os.environ["RAVEN_ADMISSION_SEALED"] == "1"
    assert os.environ["RAVEN_GATEWAY_ROLE"] == "draining"


def test_failed_capture_fallback_also_strips(fresh_capture, monkeypatch):
    monkeypatch.setattr(backend_env, "_capture_now", lambda **_: None)
    monkeypatch.setattr(backend_env, "_remember_launch_path", lambda _env: None)
    assert not any(key in backend_env.login_shell_env() for key in _HOST_ONLY)


def test_refresh_caches_stripped_env(fresh_capture, monkeypatch):
    monkeypatch.setattr(backend_env, "_capture_now", lambda **_: dict(os.environ))
    monkeypatch.setattr(backend_env, "_remember_launch_path", lambda _env: None)
    assert backend_env.refresh_login_shell_env() is True
    assert backend_env._LOGIN_ENV is not None
    assert not any(key in backend_env._LOGIN_ENV for key in _HOST_ONLY)


def test_login_shell_env_strips_previously_cached_gateway_vars(fresh_capture, monkeypatch):
    monkeypatch.setattr(backend_env, "_LOGIN_ENV", dict(os.environ))
    assert not any(key in backend_env.login_shell_env() for key in _HOST_ONLY)
    assert os.environ["RAVEN_ADMISSION_SEALED"] == "1"
    assert os.environ["RAVEN_GATEWAY_ROLE"] == "draining"


def test_windows_capture_strips_gateway_vars_without_mutating_parent(fresh_capture, monkeypatch):
    registry = SimpleNamespace(
        HKEY_LOCAL_MACHINE=1,
        HKEY_CURRENT_USER=2,
        OpenKey=lambda *_: nullcontext(),
        QueryInfoKey=lambda _: (0, 1, 0),
        EnumValue=lambda *_: ("Path", r"C:\Windows", 1),
    )
    monkeypatch.setitem(sys.modules, "winreg", registry)
    child_env = backend_env._capture_windows(consequence="test capture")
    assert child_env is not None
    assert not any(key in child_env for key in _HOST_ONLY)
    assert os.environ["RAVEN_ADMISSION_SEALED"] == "1"
    assert os.environ["RAVEN_GATEWAY_ROLE"] == "draining"


@pytest.mark.asyncio
async def test_acp_serve_clears_inherited_gateway_vars_before_boot(fresh_capture, monkeypatch):
    outcome = TurnOutcome(usage=Usage(0, 0, 0), explicit_reply=True)
    accepted = []

    def redirect_log(*args, **kwargs):
        assert not any(key in os.environ for key in _HOST_ONLY)
        return "acp.log"

    async def run(request, emit, drain):
        return outcome

    async def sink(event):
        pass

    async def serve(reader, writer):
        scheduler = Scheduler(SimpleNamespace(run=run), OriginPools(user=1, system=1), sink)
        source = Source(channel="acp", chat_id="session", sender_id="user", chat_type=ChatType.DM)
        try:
            request = TurnRequest(origin=Origin.USER, source=source, text="test prompt")
            accepted.append(await scheduler.submit(request).result())
        finally:
            await scheduler.shutdown(grace=0)

    monkeypatch.setattr(acp_commands, "redirect_loguru_to_file", redirect_log)
    monkeypatch.setattr(acp_commands, "install_crash_handlers", lambda: None)
    monkeypatch.setattr(acp_commands, "start_trimmer", lambda: None)
    monkeypatch.setattr(acp_commands, "claim_stdout", nullcontext)
    monkeypatch.setattr(acp_commands, "_open_stdin", nullcontext)
    monkeypatch.setattr(acp_commands, "serve", serve)

    assert await acp_commands._serve() is True
    assert accepted == [outcome]
