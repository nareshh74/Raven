import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from raven.acp.methods import _acp_mcp_config
from raven.mcp import client as mcp_client
from raven.mcp.client import _expand_env


def test_expand_env_uses_live_value(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_URL", "http://localhost:3002")
    assert _expand_env({"FIRECRAWL_API_URL": "${FIRECRAWL_API_URL}"}) == {"FIRECRAWL_API_URL": "http://localhost:3002"}


def test_expand_env_literal_and_none_unchanged():
    assert _expand_env({"A": "plain", "B": "$X"}) == {"A": "plain", "B": "$X"}
    assert _expand_env(None) == {}


class _Exec:
    supports_process_spawning = True

    def __init__(self):
        self.start_process = AsyncMock(return_value=(object(), object()))


async def _open(source, sandbox):
    cfg = SimpleNamespace(command="tool", args=[], env={"K": "${SECRET}"}, cwd="", source=source)
    launch = AsyncMock(side_effect=lambda argv, env, cwd, **kw: list(argv))
    executor = _Exec() if sandbox else None
    seen = {}

    def fake_params(**kw):
        seen.update(kw)
        return SimpleNamespace(**kw)

    with (
        patch.object(mcp_client.mirrors, "package_launch_async", launch),
        patch("mcp.StdioServerParameters", fake_params),
        patch("mcp.client.stdio.stdio_client", lambda *a, **k: contextlib.nullcontext((object(), object()))),
    ):
        async with mcp_client.open_mcp_transport(cfg, "stdio", executor):
            pass
    sent = executor.start_process.call_args.kwargs["env"] if sandbox else seen["env"]
    return launch.call_args.args[1]["K"], sent["K"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox", [False, True])
async def test_host_stdio_expands(monkeypatch, sandbox):
    monkeypatch.setenv("SECRET", "s3")
    assert await _open("host", sandbox) == ("s3", "s3")


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["package", "playbook", "acp"])
@pytest.mark.parametrize("sandbox", [False, True])
async def test_non_host_stdio_stays_literal(monkeypatch, source, sandbox):
    monkeypatch.setenv("SECRET", "s3")
    assert await _open(source, sandbox) == ("${SECRET}", "${SECRET}")


def test_acp_session_server_is_not_host_sourced():
    _, cfg = _acp_mcp_config({"name": "x", "command": "tool", "env": {"K": "${SECRET}"}})
    assert cfg.source == "acp"


def test_expand_env_unresolved_ref_is_dropped_not_leaked(monkeypatch):
    monkeypatch.delenv("UNKNOWN_VAR", raising=False)
    monkeypatch.setattr(mcp_client, "_win_registry_env", lambda name: None)
    out = _expand_env({"A": "${UNKNOWN_VAR}", "B": "ok"})
    assert out == {"B": "ok"}


def test_expand_env_falls_back_to_windows_registry(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
    monkeypatch.setattr(mcp_client, "_win_registry_env", lambda name: "http://localhost:3002")
    assert _expand_env({"U": "${FIRECRAWL_API_URL}"}) == {"U": "http://localhost:3002"}
