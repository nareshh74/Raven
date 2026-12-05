"""Phase 1 gates: SG-3 config read-only, SG-4 managed upgrade, SG-5 EverOS modes."""

import asyncio

import pytest

from raven.config import readonly
from raven.config.readonly import ConfigReadOnlyError, is_config_readonly, set_config_readonly


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    set_config_readonly(None)
    monkeypatch.delenv("RAVEN_CONFIG_READONLY", raising=False)
    monkeypatch.delenv("RAVEN_MANAGED_BY", raising=False)
    monkeypatch.delenv("RAVEN_EVEROS_MODE", raising=False)
    monkeypatch.delenv("RAVEN_GATEWAY_ROLE", raising=False)
    yield
    set_config_readonly(None)


def test_readonly_env_and_override(monkeypatch):
    assert not is_config_readonly()
    monkeypatch.setenv("RAVEN_CONFIG_READONLY", "1")
    assert is_config_readonly()
    set_config_readonly(False)
    assert not is_config_readonly()
    set_config_readonly(None)
    assert is_config_readonly()


def test_readonly_blocks_save_config_allows_load(tmp_path):
    from raven.config.loader import load_config, save_config

    p = tmp_path / "config.json"
    cfg = load_config(p)
    set_config_readonly(True)
    load_config(p)
    with pytest.raises(ConfigReadOnlyError):
        save_config(cfg, p)
    assert not p.exists()
    set_config_readonly(False)
    save_config(cfg, p)


def test_readonly_blocks_secret_write():
    from raven.playbook.credentials import clear_secret_param, set_secret_param

    set_config_readonly(True)
    with pytest.raises(ConfigReadOnlyError):
        set_secret_param("pb", "k", "v")
    with pytest.raises(ConfigReadOnlyError):
        clear_secret_param("pb", "k")


def test_managed_refuses_upgrade(monkeypatch):
    from raven.rpc.methods.system import system_upgrade

    monkeypatch.setenv("RAVEN_MANAGED_BY", "raven-ctl")
    with pytest.raises(Exception) as ei:
        asyncio.run(system_upgrade({}))
    assert "raven-ctl" in str(ei.value)


def test_managed_suppresses_announcer(monkeypatch):
    from raven.cli.serve_commands import _announce_updates

    monkeypatch.setenv("RAVEN_MANAGED_BY", "raven-ctl")
    # Returns immediately instead of polling until stop is set.
    asyncio.run(asyncio.wait_for(_announce_updates(lambda *_: None, asyncio.Event()), 2))


def test_everos_mode_parsing(monkeypatch):
    from raven_everos.config import everos_mode

    assert everos_mode() == "managed"
    monkeypatch.setenv("RAVEN_EVEROS_MODE", "attach-only")
    assert everos_mode() == "attach-only"
    monkeypatch.setenv("RAVEN_EVEROS_MODE", "disabled")
    assert everos_mode() == "disabled"
    monkeypatch.setenv("RAVEN_EVEROS_MODE", "bogus")
    with pytest.raises(ValueError):
        everos_mode()


def _backend(mode):
    from raven_everos.backend import EverosBackend, ServiceState

    b = EverosBackend.__new__(EverosBackend)
    b._mode = mode
    b._state = ServiceState.UNKNOWN
    return b


def test_everos_disabled_start_is_clean():
    from raven_everos.backend import ServiceState

    b = _backend("disabled")
    asyncio.run(b._start())
    assert b._state is ServiceState.UNKNOWN  # no identity check, no spawn, no error


def test_everos_attach_only_never_respawns():
    from raven_everos.backend import _HttpEverosAdapter

    b = _backend("attach-only")
    b._started, b._stopping = True, False
    b._adapter = _HttpEverosAdapter("http://127.0.0.1:1")
    b._proc = None
    b._last_respawn_at = 0.0
    assert b._may_respawn() is False


def test_everos_attach_only_reconnect_invalidates_caps():
    from raven_everos.backend import ServiceState, _HttpEverosAdapter
    from raven_everos.server import ProbeVerdict

    b = _backend("attach-only")
    b._adapter = _HttpEverosAdapter("http://127.0.0.1:1")
    b._adapter._caps = {"rerank": True}
    b._state = ServiceState.UNRESPONSIVE
    b._apply_probe(ProbeVerdict.OK)
    assert b._state is ServiceState.READY
    assert b._adapter._caps is None


def test_managed_install_guard_no_wait_no_installer_hint(monkeypatch, capsys):
    import typer

    from raven.cli import serve_commands as sc
    from raven.updates import install_guard as ig

    fault = ig.InstallFault(reason="upgrading", detail="upgrade in progress")
    calls = []
    monkeypatch.setattr(ig, "inspect_install", lambda **k: calls.append(1) or fault)
    monkeypatch.setenv("RAVEN_MANAGED_BY", "raven-ctl")
    with pytest.raises(typer.Exit):
        sc._refuse_incomplete_install()
    err = capsys.readouterr().err
    assert len(calls) == 1  # no polling
    assert "install.sh" not in err and "raven-ctl" in err


def test_live_upgrade_marker_does_not_block_under_raven_ctl(monkeypatch):
    import os
    import time

    from raven.updates import install_guard as ig

    marker = ig.UpgradeMarker(started_at=time.time(), pid=os.getpid(), to_version="9.9.9")
    monkeypatch.setattr(ig, "read_marker", lambda: marker)
    monkeypatch.setattr(ig, "missing_pieces", lambda: [])
    monkeypatch.setattr(ig, "clear_marker", lambda: pytest.fail("marker must be left alone"))
    monkeypatch.delenv("RAVEN_MANAGED_BY", raising=False)
    assert ig.inspect_install().reason == "upgrading"
    monkeypatch.setenv("RAVEN_MANAGED_BY", "raven-ctl")
    monkeypatch.setattr(ig, "read_marker", lambda: pytest.fail("must not read marker under raven-ctl"))
    assert ig.inspect_install() is None
    monkeypatch.setattr(ig, "missing_pieces", lambda: ["x"])
    assert ig.inspect_install().reason == "incomplete"


def test_everos_attach_only_stop_never_stops_daemon(monkeypatch):
    from raven_everos import server

    b = _backend("attach-only")
    b._stopping = False
    b._probe_task = b._probe_executor = None
    b._adapter = None
    b._proc = None
    b._service_key = "k"
    b._logger = __import__("logging").getLogger("t")
    calls = []
    monkeypatch.setattr(server, "stop_pid", lambda *a, **k: calls.append("stop"))
    monkeypatch.setattr(server, "ensure_everos_server", lambda *a, **k: calls.append("spawn"))
    monkeypatch.setattr(b, "_flush_unflushed_sessions", lambda: asyncio.sleep(0), raising=False)
    asyncio.run(b.stop())
    assert calls == []
    assert b._may_respawn() is False


def test_override_never_writes_env_and_active_keeps_operator_env(monkeypatch):
    import os

    from raven.config.write_gate import set_gateway_role

    monkeypatch.setenv("RAVEN_CONFIG_READONLY", "1")
    set_config_readonly(False)
    assert os.environ["RAVEN_CONFIG_READONLY"] == "1"
    set_gateway_role("standby")
    assert is_config_readonly()
    set_gateway_role("active")
    assert is_config_readonly()  # operator env survives promotion


@pytest.mark.parametrize("mode", ["attach-only", "disabled"])
def test_everos_not_owned_when_not_managed(monkeypatch, mode):
    from raven_everos.config import everos_owned

    monkeypatch.setenv("RAVEN_EVEROS_MODE", mode)
    assert everos_owned() is False


@pytest.mark.parametrize("mode", ["attach-only", "disabled"])
def test_console_restart_skipped_when_not_managed(monkeypatch, mode):
    from unittest.mock import AsyncMock, patch

    from raven.rpc.methods import console

    monkeypatch.setenv("RAVEN_EVEROS_MODE", mode)
    with patch("raven_everos.server.restart_for_config_change", new=AsyncMock()) as m:
        asyncio.run(console._restart_everos_for_config(object()))
    m.assert_not_called()


def test_login_path_and_product_render_gated(tmp_path, monkeypatch):
    from raven.config import login_path, product_render

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path))
    set_config_readonly(True)
    login_path.remember("/x")
    assert login_path.recall() is None
    with pytest.raises(ConfigReadOnlyError):
        product_render.atomic_replace(tmp_path / "f", "x")
