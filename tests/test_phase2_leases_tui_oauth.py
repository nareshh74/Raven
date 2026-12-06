"""Phase 2 host leases, durable polling, cutover transport, and routed OAuth."""

from __future__ import annotations

import asyncio
import time
import hashlib
import hmac
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "host-locks"))
    monkeypatch.setenv("RAVEN_GATEWAY_ROLE", "active")
    for name in ("RAVEN_MANAGED_BY", "RAVEN_OAUTH_CALLBACK_BIND", "RAVEN_OAUTH_STATE_SECRET"):
        monkeypatch.delenv(name, raising=False)


def test_credential_lease_conflicts_across_handles_and_processes(tmp_path):
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable

    lease = CredentialLease("telegram", "private-bot-token")
    lease.acquire()
    try:
        with pytest.raises(CredentialLeaseUnavailable):
            CredentialLease("telegram", "private-bot-token").acquire()
        script = (
            "from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable\n"
            "try:\n CredentialLease('telegram', 'private-bot-token').acquire()\n"
            "except CredentialLeaseUnavailable:\n print('blocked')\n"
            "else:\n raise SystemExit('overlapping owner')\n"
        )
        child = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=15, check=True
        )
        assert child.stdout.strip() == "blocked"
        assert "private-bot-token" not in str(lease.path)
        other = CredentialLease("telegram", "different-token")
        other.acquire()
        other.release()
    finally:
        lease.release()
    successor = CredentialLease("telegram", "private-bot-token")
    successor.acquire()
    successor.release()


def test_host_lock_root_does_not_depend_on_slot(monkeypatch, tmp_path):
    from raven.gateway.leases import CredentialLease

    first = CredentialLease("telegram", "token").path
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "other-slot"))
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "other-lane"))
    assert CredentialLease("telegram", "token").path == first


def test_telegram_offset_is_atomic_monotonic_and_credential_scoped(tmp_path):
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    assert store.read() is None
    store.write(7)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(store.write, range(8, 40)))
    assert store.read() == 39
    assert json.loads((tmp_path / "telegram_offset.json").read_text())["offset"] == 39
    assert TelegramOffsetStore(tmp_path, "different-token").read() is None
    with pytest.raises(ValueError):
        store.write(-1)
    (tmp_path / "telegram_offset.json").write_text("{")
    with pytest.raises(ValueError):
        store.read()


def test_offset_replace_retries_sharing_violation(tmp_path, monkeypatch):
    from raven.gateway.leases import TelegramOffsetStore
    from raven.utils import atomic_io

    replace = atomic_io.os.replace
    attempts = []

    def sharing_violation(source, destination):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError(13, "sharing violation")
        return replace(source, destination)

    monkeypatch.setattr(atomic_io.os, "replace", sharing_violation)
    store = TelegramOffsetStore(tmp_path, "token")
    store.write(12)
    assert store.read() == 12
    assert len(attempts) == 3


async def test_telegram_does_not_initialize_with_a_conflicting_credential():
    pytest.importorskip("telegram", reason="optional Telegram SDK is not installed")
    from raven.channels.adapters.telegram.channel import TelegramChannel
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable

    channel = TelegramChannel(SimpleNamespace(token="same-token", proxy=None))
    owner = CredentialLease("telegram", "same-token")
    owner.acquire()
    try:
        with pytest.raises(CredentialLeaseUnavailable):
            await channel.start()
        assert channel._app is None
    finally:
        owner.release()


async def test_telegram_processes_before_checkpoint_and_resumes_cursor(tmp_path):
    pytest.importorskip("telegram", reason="optional Telegram SDK is not installed")
    from telegram import Update

    from raven.channels.adapters.telegram.channel import TelegramChannel
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(17)
    channel = TelegramChannel(SimpleNamespace(token="token", proxy=None))
    channel._offset_store = store
    offsets = []
    processed = []

    async def get_updates(**kwargs):
        offsets.append(kwargs["offset"])
        if len(offsets) == 1:
            return [Update(17), Update(18)]
        channel._stop_event.set()
        return []

    async def process_update(update):
        assert store.read() == 17
        processed.append(update.update_id)

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    await channel._poll_updates()
    assert offsets == [17, 19]
    assert processed == [17, 18]
    assert store.read() == 19


@pytest.fixture
def fake_telegram(monkeypatch):
    """Minimal stand-in for python-telegram-bot so the channel imports without the SDK."""
    import importlib
    import types

    class Update:
        def __init__(self, update_id, message=None):
            self.update_id = update_id
            self._raw = message
            self.message = self._build(message)
            self.effective_user = SimpleNamespace(id=1) if message is not None else None

        @staticmethod
        def _build(raw):
            if raw is None:
                return None
            fields = dict(raw)
            for key in ("photo", "document"):
                val = fields.get(key)
                if isinstance(val, list):
                    fields[key] = [SimpleNamespace(**v) for v in val]
                elif isinstance(val, dict):
                    fields[key] = SimpleNamespace(**val)
            return SimpleNamespace(**fields)

        def to_dict(self):
            data = {"update_id": self.update_id}
            if self._raw is not None:
                data["message"] = self._raw
            return data

        @classmethod
        def de_json(cls, data, bot):
            return cls(data["update_id"], data.get("message"))

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    class _Err(Exception):
        pass

    mod("telegram", BotCommand=lambda *a, **k: (a, k), Update=Update)
    mod("telegram.error", **{n: type(n, (_Err,), {}) for n in
                             ("BadRequest", "Forbidden", "InvalidToken", "NetworkError", "RetryAfter", "TelegramError")})
    mod("telegram.ext", Application=object, CommandHandler=object, ContextTypes=SimpleNamespace(DEFAULT_TYPE=object),
        MessageHandler=object, filters=SimpleNamespace())
    mod("telegram.request", HTTPXRequest=object)
    monkeypatch.delitem(sys.modules, "raven.channels.adapters.telegram.channel", raising=False)
    channel_mod = importlib.import_module("raven.channels.adapters.telegram.channel")
    yield channel_mod, Update
    sys.modules.pop("raven.channels.adapters.telegram.channel", None)


async def test_telegram_replay_skips_completed_update_after_midbatch_failure(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(10)
    channel = channel_mod.TelegramChannel(SimpleNamespace(token="token", proxy=None))
    channel._offset_store = store
    processed, fail_on = [], {11}

    async def process_update(update):
        if update.update_id in fail_on:
            channel._poll_error = RuntimeError("boom")
            return
        processed.append(update.update_id)

    async def get_updates(**kwargs):
        if kwargs["offset"] == 10:
            return [Update(10), Update(11)]
        channel._stop_event.set()
        return []

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    with pytest.raises(RuntimeError):
        await channel._poll_updates()
    assert processed == [10]
    assert store.read() == 10  # no batch checkpoint
    assert [u for u, _ in store.staged()] == [11]  # 10 unstaged, 11 preserved
    assert store.completed() == {10}

    fail_on.clear()
    channel._stop_event.clear()
    await channel._poll_updates()
    assert processed == [10, 11]  # 10 never resubmitted, 11 replayed once
    assert store.read() == 12
    assert store.staged() == []


async def test_demote_stops_ingress_before_quiescing_and_promote_reacquires(tmp_path, monkeypatch):
    from raven.config.readonly import set_config_readonly
    from raven.gateway import lock
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.proactive_engine.schedulers import tick_ledger

    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)
    events = []
    old = CredentialLease("telegram", "handoff-token")
    new = CredentialLease("telegram", "handoff-token")
    old.acquire()

    async def deactivate():
        events.append("stop-polling")
        old.release()

    async def quiesce(grace):
        assert events == ["stop-polling"]
        events.append("quiesce")
        return True

    async def activate():
        new.acquire()
        events.append("start-polling")

    handle = lock.acquire(now=1000)
    lifecycle = GatewayLifecycle(
        role="active", handle=handle, snapshot=lambda: {}, roots=lambda: [],
        quiesce=quiesce, activate=activate, deactivate=deactivate, checkpoint=lambda: None,
    )
    try:
        with pytest.raises(CredentialLeaseUnavailable):
            new.acquire()
        assert (await lifecycle.demote())["ok"]
        assert (await lifecycle.promote())["ok"]
        assert events == ["stop-polling", "quiesce", "start-polling"]
    finally:
        new.release()
        lifecycle.close()
        set_config_readonly(None)
        tick_ledger.reset_for_tests()


def test_managed_serve_record_is_lane_scoped_and_never_overwritten(tmp_path, monkeypatch):
    from raven.cli import serve_commands as serve

    monkeypatch.setenv("RAVEN_MANAGED_BY", "raven-ctl")
    path = tmp_path / "lane" / "serve.json"
    path.parent.mkdir()
    record = {"managed_by": "raven-ctl", "host": "127.0.0.1", "port": 18792, "token": "proxy", "pid": os.getpid()}
    raw = json.dumps(record)
    path.write_text(raw)
    assert serve._write_serve_state(19001, "slot") is None
    assert path.read_text() == raw
    assert serve._read_serve_record()[:2] == (18792, "proxy")
    assert serve._gateway_hosted_page() == (18792, "proxy")


async def test_health_and_role_appropriate_readiness(monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    from raven.rpc.transports.ws import WsGateway, build_app

    gateway = WsGateway()
    async with TestClient(TestServer(build_app(gateway, None))) as client:
        response = await client.get("/health")
        data = await response.json()
        assert data["boot_id"] == gateway.boot_id
        assert data["pid"] == os.getpid()
        assert data["role"] == "active"
        assert isinstance(data["epoch"], int)
        assert (await client.get("/readyz")).status == 503
        gateway.release_verified = True
        gateway.subsystems_ready = True
        assert (await client.get("/readyz")).status == 200
        monkeypatch.setenv("RAVEN_GATEWAY_ROLE", "standby")
        assert (await client.get("/readyz")).status == 200
        monkeypatch.setenv("RAVEN_GATEWAY_ROLE", "draining")
        assert (await client.get("/readyz")).status == 503
        # Named-lane loopback Origin matches Host (SG-2)
        origin_ok = await client.post(
            "/auth/exchange",
            json={"token": gateway.session_token},
            headers={
                "Host": "dev-a.localhost:18792",
                "Origin": "http://dev-a.localhost:18792",
            },
        )
        assert origin_ok.status == 200
        origin_bad = await client.post(
            "/auth/exchange",
            json={"token": gateway.session_token},
            headers={
                "Host": "evil.example:18792",
                "Origin": "http://evil.example:18792",
            },
        )
        assert origin_bad.status == 403


def test_signed_oauth_state_is_bound_to_lane_and_rejects_tampering_and_expiry(monkeypatch):
    from raven.mcp import oauth

    monkeypatch.setenv("RAVEN_OAUTH_STATE_SECRET", "test-secret")
    monkeypatch.setenv("RAVEN_LANE_ID", "prod")
    monkeypatch.setenv("RAVEN_SLOT_ID", "prod-blue")
    state = oauth.wrap_state("sdk-state", now=1000)
    slot, nonce, signature = state.split(".")
    assert slot == "prod-blue"
    assert signature == hmac.new(b"test-secret", f"{slot}.{nonce}".encode(), hashlib.sha256).hexdigest()
    assert oauth.unwrap_state(state, now=1299) == "sdk-state"
    for invalid in (state[:-1] + ("0" if state[-1] != "0" else "1"), "prod-green." + nonce + "." + signature):
        with pytest.raises(ValueError):
            oauth.unwrap_state(invalid, now=1001)
    with pytest.raises(ValueError):
        oauth.unwrap_state(state, now=1300)
    monkeypatch.setenv("RAVEN_LANE_ID", "dev")
    with pytest.raises(ValueError):
        oauth.unwrap_state(state, now=1001)


def test_single_instance_oauth_state_is_unchanged():
    from raven.mcp import oauth

    assert oauth.wrap_state("sdk-state") == "sdk-state"
    assert oauth.unwrap_state("sdk-state") == "sdk-state"


@pytest.mark.parametrize("bind", ["0.0.0.0:0", "example.com:0", "127.0.0.1:-1", "127.0.0.1:65536"])
async def test_oauth_bind_rejects_non_loopback_and_invalid_ports(bind, monkeypatch):
    from raven.mcp import oauth

    monkeypatch.setattr(oauth, "_callback_base", None)
    monkeypatch.setattr(oauth, "_callback_lock", asyncio.Lock())
    monkeypatch.setenv("RAVEN_OAUTH_CALLBACK_BIND", bind)
    with pytest.raises(oauth.OAuthUnavailableError):
        await oauth._ensure_callback_endpoint()


async def test_oauth_routed_listener_is_ephemeral_but_redirect_is_static(monkeypatch):
    from raven.mcp import oauth

    monkeypatch.setattr(oauth, "_callback_base", None)
    monkeypatch.setattr(oauth, "_fallback_runner", None)
    monkeypatch.setattr(oauth, "_callback_lock", asyncio.Lock())
    monkeypatch.setenv("RAVEN_OAUTH_CALLBACK_BIND", "127.0.0.1:0")
    monkeypatch.setenv("RAVEN_OAUTH_STATE_SECRET", "test-secret")
    try:
        assert await oauth._ensure_callback_endpoint() == "http://127.0.0.1:18860/oauth/callback"
        addresses = oauth._fallback_runner.addresses
        assert addresses[0][0] == "127.0.0.1"
        assert addresses[0][1] > 0
        assert addresses[0][1] != 18860
    finally:
        if oauth._fallback_runner:
            await oauth._fallback_runner.cleanup()


@pytest.mark.parametrize("close_code", [1012, 1008, 1000])
async def test_tui_service_restart_reconnects_without_ending_the_client(close_code, tmp_path, monkeypatch):
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from raven.cli._tui_relay import AttachPlan, _RestartingWebSocket

    connected = []
    incoming = asyncio.Queue()
    release = asyncio.Event()

    async def rpc(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        connected.append(request.headers.get("X-Raven-Token"))
        hello = await ws.receive_json()
        await ws.send_json({"id": hello["id"], "result": {"ready": True}})
        subscription = await ws.receive_json()
        sub_id = "old" if len(connected) == 1 else "new"
        await ws.send_json({"id": subscription["id"], "result": {"subscription_id": sub_id}})
        if len(connected) == 1:
            await release.wait()
            await ws.close(code=close_code)
        else:
            await ws.send_json({"method": "event", "params": {"subscription_id": "new", "event": {"type": "resumed"}}})
            async for message in ws:
                await incoming.put(json.loads(message.data))
        return ws

    app = web.Application()
    app.router.add_get("/rpc", rpc)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        plan = AttachPlan(server.port, "old-token", tmp_path)
        monkeypatch.setattr("raven.cli.serve_commands._read_serve_record", lambda: (server.port, "new-token", 0, ""))
        ws = await session.ws_connect(server.make_url("/rpc"), headers={"X-Raven-Token": plan.token})
        relay = _RestartingWebSocket(session, ws, plan)
        iterator = relay.__aiter__()
        try:
            await relay.send_str(json.dumps({"id": 1, "method": "system.hello", "params": {}}))
            assert json.loads((await anext(iterator)).data)["result"]["ready"]
            await relay.send_str(json.dumps({"id": 2, "method": "session.subscribe", "params": {"session_id": "s1"}}))
            assert json.loads((await anext(iterator)).data)["result"]["subscription_id"] == "old"
            release.set()
            started = asyncio.get_running_loop().time()
            if close_code == 1012:
                event = json.loads((await asyncio.wait_for(anext(iterator), 3)).data)
                assert event["params"]["subscription_id"] == "old"
                assert event["params"]["event"]["type"] == "resumed"
                assert connected == ["old-token", "new-token"]
                await relay.send_str(json.dumps({
                    "id": 3, "method": "session.unsubscribe", "params": {"subscription_id": "old"},
                }))
                assert (await asyncio.wait_for(incoming.get(), 1))["params"]["subscription_id"] == "new"
            else:
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(anext(iterator), 1)
                assert connected == ["old-token"]
            assert asyncio.get_running_loop().time() - started < 10
        finally:
            await relay.close()


async def test_tui_reconnect_budget_bounds_a_hung_connection(tmp_path, monkeypatch):
    from raven.cli._tui_relay import AttachPlan, _RestartingWebSocket

    class ClosedSocket:
        close_code = 1012

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            pass

    class HungSession:
        async def ws_connect(self, *args, **kwargs):
            await asyncio.sleep(60)

    monkeypatch.setattr("raven.cli.serve_commands._read_serve_record", lambda: None)
    relay = _RestartingWebSocket(HungSession(), ClosedSocket(), AttachPlan(1, "t", tmp_path), budget=0.25)
    started = asyncio.get_running_loop().time()
    with pytest.raises(ConnectionError):
        await anext(relay.__aiter__())
    assert asyncio.get_running_loop().time() - started < 0.6


async def test_signed_callback_restores_sdk_state_and_is_one_shot(monkeypatch):
    from raven.mcp import oauth

    monkeypatch.setenv("RAVEN_OAUTH_STATE_SECRET", "test-secret")
    future = asyncio.get_running_loop().create_future()
    monkeypatch.setattr(oauth, "_PENDING", {"sdk-state": oauth._Pending("server", future, "https://example.com")})
    state = oauth.wrap_state("sdk-state")
    assert oauth.resolve_callback({"state": state, "code": "authorization-code"})[0]
    assert await future == ("authorization-code", "sdk-state")
    assert not oauth.resolve_callback({"state": state, "code": "replay"})[0]


# --- round-3 review fixes -------------------------------------------------


async def test_refused_demote_then_promote_resumes_old_slot_ingress(tmp_path, monkeypatch):
    from raven.config.readonly import set_config_readonly
    from raven.gateway import lock
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.proactive_engine.schedulers import tick_ledger

    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)
    events = []

    async def deactivate():
        events.append("pause")

    async def quiesce(grace):
        return False  # busy

    async def activate():
        events.append("resume")

    handle = lock.acquire(now=1000)
    lifecycle = GatewayLifecycle(
        role="active", handle=handle, snapshot=lambda: {}, roots=lambda: [],
        quiesce=quiesce, activate=activate, deactivate=deactivate, checkpoint=lambda: None,
    )
    try:
        refused = await lifecycle.demote()
        assert refused["ok"] is False and refused["reason"] == "busy"
        result = await lifecycle.promote(epoch=lifecycle.epoch)
        assert result["ok"] and lifecycle.role == "active"
        assert events == ["pause", "resume"]
    finally:
        lifecycle.close()
        set_config_readonly(None)
        tick_ledger.reset_for_tests()


def test_lease_uses_portable_lock_and_offset_sync_failure_propagates(tmp_path, monkeypatch):
    from raven.gateway import leases

    a, b = leases.CredentialLease("telegram", "t"), leases.CredentialLease("telegram", "t")
    a.acquire()
    try:
        with pytest.raises(leases.CredentialLeaseUnavailable):
            b.acquire()
    finally:
        a.release()
    store = leases.TelegramOffsetStore(tmp_path, "t")
    monkeypatch.setattr(leases.TelegramOffsetStore, "_sync_dir", staticmethod(lambda d: (_ for _ in ()).throw(OSError("sync"))))
    with pytest.raises(OSError):
        store.write(5)


def test_staged_updates_survive_until_cleared_and_are_fingerprint_scoped(tmp_path):
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "tok")
    store.stage(7, {"update_id": 7})
    store.stage(5, {"update_id": 5})
    assert [u for u, _ in store.staged()] == [5, 7]
    assert TelegramOffsetStore(tmp_path, "other").staged() == []
    store.clear_staged()
    assert store.staged() == []


async def test_pause_ingress_keeps_poller_reference_until_it_exits(tmp_path):
    pytest.importorskip("telegram", reason="optional Telegram SDK is not installed")
    from raven.channels.adapters.telegram.channel import TelegramChannel

    channel = TelegramChannel(SimpleNamespace(token="token", proxy=None))
    channel._stop_event = asyncio.Event()
    release = asyncio.Event()

    async def poller():
        await release.wait()

    channel._polling_task = asyncio.create_task(poller())
    pause = asyncio.create_task(channel.pause_ingress())
    await asyncio.sleep(0.05)
    pause.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pause
    assert channel._polling_task is not None and not channel._polling_task.done()
    release.set()
    await channel.pause_ingress()
    assert channel._polling_task is None


def test_unmanaged_serve_never_overwrites_marker_only_record(tmp_path, monkeypatch):
    from raven.cli import serve_commands as serve

    path = tmp_path / "lane" / "serve.json"
    path.parent.mkdir()
    raw = json.dumps({"managed_by": "raven-ctl", "host": "127.0.0.1", "port": 18792, "token": "p"})
    path.write_text(raw)
    assert os.environ.get("RAVEN_MANAGED_BY") is None
    assert serve._write_serve_state(19001, "slot") is None
    assert path.read_text() == raw


async def test_tui_restart_deadline_covers_stalled_close(tmp_path, monkeypatch):
    from raven.cli._tui_relay import AttachPlan, _RestartingWebSocket

    class Transport:
        aborted = 0

        def abort(self):
            Transport.aborted += 1

    class Response:
        connection = SimpleNamespace(transport=Transport())

        def close(self):
            raise AssertionError("must abort the transport")

    class ClosedSocket:
        close_code = 1012
        _response = Response()

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            await asyncio.sleep(60)

    class StallingPeer(ClosedSocket):
        close_code = None

    class Session:
        async def ws_connect(self, *args, **kwargs):
            return StallingPeer()

    async def stalled_exchange(self, frame):
        await asyncio.sleep(60)

    monkeypatch.setattr("raven.cli.serve_commands._read_serve_record", lambda: None)
    monkeypatch.setattr(_RestartingWebSocket, "_exchange", stalled_exchange)
    relay = _RestartingWebSocket(Session(), ClosedSocket(), AttachPlan(1, "t", tmp_path), budget=0.3)
    relay._hello = {"id": 1, "method": "hello"}
    started = asyncio.get_running_loop().time()
    with pytest.raises(ConnectionError):
        await anext(relay.__aiter__())
    assert asyncio.get_running_loop().time() - started < 0.9
    assert Transport.aborted >= 1
    await relay.close()  # final cleanup: same spent deadline, no second 0.3s budget
    assert asyncio.get_running_loop().time() - started < 0.5 + 0.3
    assert Transport.aborted >= 2


def test_oauth_signed_state_uses_300s_lifetime_and_configured_origin(monkeypatch):
    from raven.mcp import oauth

    monkeypatch.setenv("RAVEN_OAUTH_STATE_SECRET", "s")
    assert oauth.OAUTH_STATE_TTL == 300
    assert oauth._Flow._flow_timeout() == 300.0
    monkeypatch.delenv("RAVEN_OAUTH_STATE_SECRET")
    assert oauth._Flow._flow_timeout() == oauth.OAUTH_FLOW_TIMEOUT


async def test_oauth_callback_origin_override_changes_advertised_redirect(monkeypatch):
    from raven.mcp import oauth

    monkeypatch.setattr(oauth, "_callback_base", None)
    monkeypatch.setattr(oauth, "_fallback_runner", None)
    monkeypatch.setenv("RAVEN_OAUTH_STATE_SECRET", "s")
    monkeypatch.setenv("RAVEN_OAUTH_CALLBACK_BIND", "127.0.0.1:0")
    monkeypatch.setenv("RAVEN_OAUTH_CALLBACK_ORIGIN", "https://lane.example.test/")
    try:
        uri = await oauth._ensure_callback_endpoint()
        assert uri.startswith("https://lane.example.test" + oauth._CALLBACK_PATH)
        assert oauth.redirect_uri() == uri
    finally:
        runner = oauth._fallback_runner
        if runner is not None:
            await runner.cleanup()
        monkeypatch.setattr(oauth, "_fallback_runner", None)


@pytest.mark.parametrize("host,ok", [
    ("a.localhost", True), ("a-b.localhost", True), (("a" * 63) + ".localhost", True),
    ("localhost", True), ("127.0.0.1", True),
    ("a_b.localhost", False), ("-a.localhost", False), ("a-.localhost", False),
    (("a" * 64) + ".localhost", False), ("A.localhost", False), (".localhost", False),
    ("::1", "[::1]"), ("[::1]", "[::1]"), ("::2", False), ("[::1", False), ("example.com", False),
])
def test_managed_host_grammar_matches_proxy(tmp_path, monkeypatch, host, ok):
    from raven.cli import serve_commands as serve

    path = tmp_path / "serve.json"
    path.write_text(json.dumps({"managed_by": "raven-ctl", "host": host, "port": 1, "token": "t"}))
    monkeypatch.setattr(serve, "_state_path", lambda: path)
    if ok:
        assert serve._serve_host(1, "t") == (ok if isinstance(ok, str) else host)
    else:
        with pytest.raises(ValueError):
            serve._serve_host(1, "t")


@pytest.mark.parametrize("cmd", ["serve", "web"])
def test_marker_only_managed_record_refuses_local_start(tmp_path, monkeypatch, cmd):
    from typer.testing import CliRunner

    import typer
    from raven.cli import serve_commands as serve

    path = tmp_path / "serve.json"
    path.write_text(json.dumps({"managed_by": "raven-ctl", "host": "127.0.0.1"}))
    monkeypatch.delenv("RAVEN_MANAGED_BY", raising=False)
    monkeypatch.setattr(serve, "_state_path", lambda: path)
    started = []
    monkeypatch.setattr(serve, "_run", lambda *a, **k: started.append("run"))
    monkeypatch.setattr(serve, "_spawn_supervisor", lambda *a, **k: started.append("spawn"))
    monkeypatch.setattr(serve, "_run_foreground", lambda *a, **k: started.append("fg"))
    monkeypatch.setattr(serve, "resolve_ui_dist", lambda: tmp_path, raising=False)
    app = typer.Typer()
    serve.register(app)
    result = CliRunner().invoke(app, [cmd])
    assert result.exit_code == 1
    assert "managed by raven-ctl" in result.output
    assert started == []


def _managed_app(tmp_path, monkeypatch, record):
    import typer
    from raven.cli import serve_commands as serve

    path = tmp_path / "serve.json"
    path.write_text(json.dumps(record))
    monkeypatch.delenv("RAVEN_MANAGED_BY", raising=False)
    monkeypatch.setattr(serve, "_state_path", lambda: path)
    started = []
    for name in ("_run", "_spawn_supervisor", "_run_foreground", "_supervise"):
        monkeypatch.setattr(serve, name, lambda *a, _n=name, **k: started.append(_n))
    monkeypatch.setattr(serve, "resolve_ui_dist", lambda: tmp_path, raising=False)
    app = typer.Typer()
    serve.register(app)
    return app, started


def test_web_supervise_refuses_marker_only_managed_record(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    app, started = _managed_app(tmp_path, monkeypatch, {"managed_by": "raven-ctl", "host": "127.0.0.1"})
    result = CliRunner().invoke(app, ["web", "--supervise"])
    assert result.exit_code == 1 and "managed by raven-ctl" in result.output
    assert started == []


def test_web_stop_preserves_stale_managed_record(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    record = {"managed_by": "raven-ctl", "host": "127.0.0.1", "port": 1, "token": "t", "pid": 2**22 - 3}
    app, started = _managed_app(tmp_path, monkeypatch, record)
    path = tmp_path / "serve.json"
    before = path.read_text()
    result = CliRunner().invoke(app, ["web", "--stop"])
    assert result.exit_code == 1
    assert "managed by raven-ctl" in result.output and "raven-ctl down" in result.output
    assert path.read_text() == before


def _guard_env(tmp_path, monkeypatch, record):
    from raven.cli import serve_commands as serve

    _managed_app(tmp_path, monkeypatch, record)
    monkeypatch.setattr(serve, "_read_web_state", lambda: None)
    monkeypatch.setattr(serve, "_live_gateway_pid", lambda: None)
    return serve, tmp_path / "serve.json"


_DEAD = 2**22 - 3


@pytest.mark.parametrize("managed,survives", [(True, True), (False, False)])
def test_stop_resident_dead_pid_cleanup_guard(tmp_path, monkeypatch, managed, survives):
    record = {"host": "127.0.0.1", "port": 1, "token": "t", "pid": _DEAD}
    if managed:
        record["managed_by"] = "raven-ctl"
    serve, path = _guard_env(tmp_path, monkeypatch, record)
    monkeypatch.setattr(serve, "_pid_alive", lambda pid: False)
    before = path.read_text()
    assert serve._stop_resident() is False  # nothing signalled; reaches the dead-pid cleanup branch
    assert path.exists() is survives  # unmanaged control proves the branch ran; managed record kept
    if survives:
        assert path.read_text() == before


@pytest.mark.parametrize("managed,survives", [(True, True), (False, False)])
def test_recycled_pid_cleanup_guard(tmp_path, monkeypatch, capsys, managed, survives):
    record = {"host": "127.0.0.1", "port": 1, "token": "t", "pid": 4242}
    if managed:
        record["managed_by"] = "raven-ctl"
    serve, path = _guard_env(tmp_path, monkeypatch, record)
    monkeypatch.setattr(serve, "_pid_alive", lambda pid: True)  # live, but recycled to a non-raven process
    monkeypatch.setattr(serve, "_recorded_is_ours", lambda pid: False)
    before = path.read_text()
    assert serve._read_serve_pid() is None
    assert path.exists() is survives
    err = capsys.readouterr().err
    if survives:
        assert path.read_text() == before and "removing the stale record" not in err
    else:
        assert "removing the stale record" in err


def test_attach_malformed_managed_host_prints_recovery_message(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from raven.cli import serve_commands as serve

    record = {"managed_by": "raven-ctl", "host": "evil.example.com", "port": 1, "token": "t"}
    app, started = _managed_app(tmp_path, monkeypatch, record)
    assert asyncio.run(serve._attach(1, "t")) is None  # no unhandled ValueError
    result = CliRunner().invoke(app, ["web"])
    assert result.exit_code == 1 and "managed by raven-ctl" in result.output
    assert not isinstance(result.exception, ValueError)
    assert started == []


@pytest.mark.parametrize("cmd", [["serve"], ["web"], ["web", "--supervise"]])
def test_complete_managed_record_with_dead_endpoint_refuses_local_start(tmp_path, monkeypatch, cmd):
    from typer.testing import CliRunner

    record = {"managed_by": "raven-ctl", "host": "127.0.0.1", "port": 1, "token": "t"}
    app, started = _managed_app(tmp_path, monkeypatch, record)
    result = CliRunner().invoke(app, cmd)
    assert result.exit_code == 1 and "managed by raven-ctl" in result.output
    assert started == []


@pytest.mark.parametrize("inherited", ["8765", "bogus"])
async def test_managed_control_port_ignores_inherited_env(monkeypatch, inherited):
    from raven.cli import gateway_commands as gw

    monkeypatch.setenv("RAVEN_MANAGED_BY", "raven-ctl")
    monkeypatch.setenv("RAVEN_CONTROL_PORT", inherited)
    assert await gw._control_plane_port() == 0


# --- round-7 review fixes -------------------------------------------------


def _wire_message_channel(channel_mod, Update, store, submit):
    """A TelegramChannel whose real ``_on_message`` runs against a stubbed SDK surface."""
    channel = channel_mod.TelegramChannel(SimpleNamespace(token="token", proxy=None))
    channel._offset_store = store
    channel._remember_thread = lambda m: None
    channel._addressed_to_bot = lambda m: _true()
    channel.is_allowed = lambda s: True
    channel._sender_id = lambda u: "u1"
    channel._metadata = lambda m, u: {}
    channel._topic_session_key = lambda m: None
    channel._start_typing = lambda c: None
    channel.intake.is_allowed = lambda s: True
    channel.intake.set_submit(submit)

    async def process_update(update):
        update.message = SimpleNamespace(
            text="hi", caption=None, chat_id=5, photo=None, voice=None, audio=None, document=None,
            media_group_id=None,
        )
        update.effective_user = SimpleNamespace(id=1)
        await channel._on_message(update, None)

    return channel, process_update


async def _true():
    return True


async def test_telegram_update_stays_staged_until_submitted_turn_completes(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(30)
    turn = asyncio.get_running_loop().create_future()

    class Handle:
        async def result(self):
            return await asyncio.shield(turn)

    async def submit(req):
        return Handle()

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)
    offsets = []

    async def get_updates(**kw):
        offsets.append(kw["offset"])
        if len(offsets) == 1:
            return [Update(30)]
        channel._stop_event.set()
        return []

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    await channel._poll_updates()
    assert offsets == [30, 31] and store.read() == 31  # server offset advanced...
    assert [u for u, _ in store.staged()] == [30]      # ...but the turn is unfinished: still durable
    assert 30 not in store.completed()
    # Crash here: a fresh store (next owner) still replays update 30.
    assert [u for u, _ in TelegramOffsetStore(tmp_path, "token").staged()] == [30]

    turn.set_result(SimpleNamespace(usage=None))  # turn finishes OK
    await asyncio.gather(*channel._completions)
    assert 30 in store.completed()


async def test_telegram_failed_turn_keeps_update_staged(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(40)

    class Handle:
        async def result(self):
            return None  # cancelled / never ran

    async def submit(req):
        return Handle()

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)
    channel._app = SimpleNamespace(process_update=process_update)
    store.stage(40, {"update_id": 40})
    await channel._process_durably(Update(40), store)
    await asyncio.gather(*channel._completions)
    assert 40 not in store.completed() and [u for u, _ in store.staged()] == [40]


async def test_telegram_draining_scheduler_stops_poll_cleanly_and_replays(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore
    from raven.spine.scheduler import SchedulerDrainingError

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(50)
    draining = {"on": True}
    accepted = []

    async def submit(req):
        if draining["on"]:
            raise SchedulerDrainingError("draining")
        accepted.append(req.text)

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)

    async def get_updates(**kw):
        return [Update(50), Update(51)]

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    await channel._poll_updates()  # must not raise
    assert channel._poll_error is None
    assert [u for u, _ in store.staged()][:1] == [50]
    channel._app.updater, channel._app.running, channel._app.shutdown = (
        SimpleNamespace(running=False), False, lambda: _coro(None))
    await channel.stop()  # clean demote must keep unconfirmed work
    assert [u for u, _ in store.staged()][:1] == [50]

    draining["on"] = False  # promoted slot replays
    channel2, process_update2 = _wire_message_channel(channel_mod, Update, store, submit)

    async def get_updates2(**kw):
        channel2._stop_event.set()
        return []

    channel2._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates2), process_update=process_update2)
    await channel2._poll_updates()
    assert accepted == ["hi"]
    assert store.staged() == []  # replayed and completed (cursor pruned the done list)


async def test_tui_close_reuses_pending_reconnect_deadline(tmp_path, monkeypatch):
    from raven.cli._tui_relay import AttachPlan, _RestartingWebSocket

    aborted = []

    class ClosedSocket:
        close_code = 1012

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            await asyncio.sleep(60)  # stalled peer

    class HungSession:
        async def ws_connect(self, *a, **k):
            await asyncio.sleep(60)

    monkeypatch.setattr("raven.cli.serve_commands._read_serve_record", lambda: None)
    relay = _RestartingWebSocket(HungSession(), ClosedSocket(), AttachPlan(1, "t", tmp_path), budget=0.4)
    monkeypatch.setattr(relay, "_abort", lambda ws: aborted.append(ws))
    loop = asyncio.get_running_loop()
    started = loop.time()

    async def pump():
        await anext(relay.__aiter__())

    task = asyncio.create_task(pump())
    await asyncio.sleep(0.25)  # reconnect pending, budget mostly spent
    task.cancel()  # child exited: pump torn down
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        pass
    finally:
        await relay.close()  # production finally
    assert loop.time() - started < 0.7  # not 0.25 + a fresh 0.4 budget + slack
    assert aborted


# --- round-8 review fixes -------------------------------------------------


class _Handle:
    def __init__(self, outcome=None, gate=None):
        self._outcome, self._gate = outcome, gate

    async def result(self):
        if self._gate is not None:
            await asyncio.shield(self._gate)
        return self._outcome


_OK = SimpleNamespace(usage=None)


async def _coro(value):
    return value


async def test_telegram_crash_then_replay_removes_staged_and_advances_cursor(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(30)
    gate = asyncio.get_running_loop().create_future()
    channel, process_update = _wire_message_channel(channel_mod, Update, store, lambda req: _coro(_Handle(_OK, gate)))
    calls = []

    async def get_updates(**kw):
        calls.append(kw["offset"])
        if len(calls) == 1:
            return [Update(30)]
        channel._stop_event.set()
        return []

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    real_write, store.write = store.write, lambda offset: None  # owner dies before its cursor checkpoint
    await channel._poll_updates()
    store.write = real_write
    assert store.read() == 30 and [u for u, _ in store.staged()] == [30]
    # Real crash: the first owner dies mid-turn; its pending completion task is aborted.
    crashed = list(channel._completions)
    assert crashed
    for task in crashed:
        task.cancel()
    await asyncio.gather(*crashed, return_exceptions=True)
    assert [u for u, _ in store.staged()] == [30] and 30 not in store.completed()
    cursor_before = store.read()

    store2 = TelegramOffsetStore(tmp_path, "token")
    replayed = []

    async def submit2(req):
        replayed.append(req)
        return _Handle(_OK)

    channel2, process_update2 = _wire_message_channel(channel_mod, Update, store2, submit2)
    n2 = []

    async def get_updates2(**kw):
        n2.append(1)
        channel2._stop_event.set()
        return []  # zero fresh updates: only replay may advance the cursor

    channel2._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates2), process_update=process_update2)
    await channel2._poll_updates()
    await asyncio.gather(*channel2._completions)
    assert len(replayed) == 1  # replayed 30 only
    assert store2.staged() == []
    assert store2.read() > cursor_before


def _album_channel(channel_mod, Update, store, submit, monkeypatch):
    monkeypatch.setattr(channel_mod, "_ALBUM_WINDOW_S", 0.01)
    channel, _ = _wire_message_channel(channel_mod, Update, store, submit)
    return channel


def _buffer_album(channel, ids):
    for uid in ids:
        channel._buffer_group("g1", "5", SimpleNamespace(id=1), "pic", [f"/m/{uid}.jpg"], {}, None, uid)


async def test_album_stays_staged_until_turn_completes(tmp_path, fake_telegram, monkeypatch):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    for uid in (80, 81):
        store.stage(uid, {"update_id": uid})
    gate = asyncio.get_running_loop().create_future()
    channel = _album_channel(channel_mod, Update, store, lambda req: _coro(_Handle(_OK, gate)), monkeypatch)
    _buffer_album(channel, [80, 81])
    await channel._drain_groups()
    assert [u for u, _ in store.staged()] == [80, 81]  # published but turn unfinished
    assert channel._inflight_update_ids == {80, 81}
    gate.set_result(None)
    await asyncio.gather(*channel._completions)
    assert store.staged() == [] and channel._inflight_update_ids == set()


async def test_album_failed_turn_stays_staged(tmp_path, fake_telegram, monkeypatch):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    for uid in (82, 83):
        store.stage(uid, {"update_id": uid})
    channel = _album_channel(channel_mod, Update, store, lambda req: _coro(_Handle(None)), monkeypatch)
    _buffer_album(channel, [82, 83])
    await channel._drain_groups()
    await asyncio.gather(*channel._completions)
    assert [u for u, _ in store.staged()] == [82, 83]


async def test_album_draining_rejection_is_caught_and_stays_staged(tmp_path, fake_telegram, monkeypatch):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore
    from raven.spine.scheduler import SchedulerDrainingError

    store = TelegramOffsetStore(tmp_path, "token")
    for uid in (84, 85):
        store.stage(uid, {"update_id": uid})

    async def submit(req):
        raise SchedulerDrainingError("draining")

    channel = _album_channel(channel_mod, Update, store, submit, monkeypatch)
    _buffer_album(channel, [84, 85])
    await channel._drain_groups()  # must not raise
    assert channel._stop_event.is_set()
    assert [u for u, _ in store.staged()] == [84, 85]


async def test_failed_turn_survives_clean_demote_stop(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.stage(90, {"update_id": 90})
    channel, process_update = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(None)))
    channel._app = SimpleNamespace(process_update=process_update)
    await channel._process_durably(Update(90), store)
    await asyncio.gather(*channel._completions)
    channel._app.updater, channel._app.running, channel._app.shutdown = (
        SimpleNamespace(running=False), False, lambda: _coro(None))
    await channel.stop()  # clean demote path
    assert not hasattr(channel, "clear_staged")
    assert [u for u, _ in store.staged()] == [90]


async def test_resume_after_refused_demote_skips_inflight_update(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(60)
    gate = asyncio.get_running_loop().create_future()
    submitted = []

    async def submit(req):
        submitted.append(req)
        return _Handle(_OK, gate)

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)
    n = []

    async def get_updates(**kw):
        n.append(1)
        if len(n) == 1:
            return [Update(60)]
        channel._stop_event.set()
        return []

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    await channel._poll_updates()
    assert len(submitted) == 1 and channel._inflight_update_ids == {60}
    channel._stop_event.clear()  # same adapter resumes after a refused demote
    await channel._poll_updates()
    assert len(submitted) == 1  # turn 60 is still running: never duplicated
    gate.set_result(None)
    await asyncio.gather(*channel._completions)
    assert store.staged() == []


async def test_new_command_keeps_handle_and_propagates_draining(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore
    from raven.spine.scheduler import SchedulerDrainingError

    store = TelegramOffsetStore(tmp_path, "token")
    store.stage(95, {"update_id": 95})
    store.stage(96, {"update_id": 96})
    gate = asyncio.get_running_loop().create_future()
    mode = {"drain": False}

    async def submit(req):
        if mode["drain"]:
            raise SchedulerDrainingError("draining")
        return _Handle(_OK, gate)

    channel, _ = _wire_message_channel(channel_mod, Update, store, submit)

    async def process_update(update):
        update.message = SimpleNamespace(text="/new", chat_id=5)
        update.effective_user = SimpleNamespace(id=1)
        await channel._on_command(update, None)

    channel._app = SimpleNamespace(process_update=process_update)
    await channel._process_durably(Update(95), store)
    assert [u for u, _ in store.staged()] == [95, 96] and channel._inflight_update_ids == {95}
    gate.set_result(None)
    await asyncio.gather(*channel._completions)
    assert [u for u, _ in store.staged()] == [96]
    mode["drain"] = True
    with pytest.raises(channel_mod._DrainStop):
        await channel._process_durably(Update(96), store)
    assert [u for u, _ in store.staged()] == [96]


async def test_linked_chat_returns_handle_and_reraises_draining(monkeypatch):
    from raven.gateway import linked_chat as lc
    from raven.spine.scheduler import SchedulerDrainingError

    chat = lc.LinkedChat(SimpleNamespace(session_key="tui:p"), None, None, {})
    monkeypatch.setattr(chat, "_authorized", lambda r: True)
    monkeypatch.setattr(chat, "_target_exists", lambda: True)
    monkeypatch.setattr(lc, "replace", lambda r, **k: r)
    req = SimpleNamespace(source=SimpleNamespace(channel="telegram"), text="hello", conversation=None)
    handle = object()
    broker = SimpleNamespace(pending_req=lambda c: None)
    assert await chat.dispatch(req, SimpleNamespace(submit=lambda r: handle), broker, None) is handle

    def drain(r):
        raise SchedulerDrainingError("draining")

    replies = []

    async def dispatch(msg):
        replies.append(msg)

    chat.hub = SimpleNamespace(dispatch=dispatch)
    with pytest.raises(SchedulerDrainingError):
        await chat.dispatch(req, SimpleNamespace(submit=drain), broker, None)
    assert replies == []  # no chat reply: the update stays staged for the promoted slot


def test_completion_pruning_retains_staged_marker_after_unlink_failure(tmp_path, monkeypatch):
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.stage(1, {"update_id": 1})
    unlink = Path.unlink

    def fail_unlink(path, *args, **kwargs):
        if path == store.inbox / "1.json":
            raise PermissionError("inbox file busy")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(PermissionError, match="inbox file busy"):
        store.complete_many([1])
    store.complete_many(range(2, 1003))
    assert store.completed() == {1, *range(3, 1003)}
    store.write(2000)
    assert 1 in store.completed()


async def test_flush_refuses_pending_completion_without_write(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    channel, _ = _wire_message_channel(
        channel_mod, Update, TelegramOffsetStore(tmp_path, "token"), lambda r: _coro(None),
    )
    turn = asyncio.get_running_loop().create_future()
    channel._complete_when_done([1], _Handle(_OK, turn))
    try:
        with pytest.raises(RuntimeError, match="failed to flush"):
            await channel.flush_completions(grace=0.01)
    finally:
        turn.set_result(None)
        await asyncio.gather(*channel._completions)


async def test_no_handle_album_write_is_tracked_until_durable(tmp_path, monkeypatch, fake_telegram):
    import threading

    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    monkeypatch.setattr(channel_mod, "_ALBUM_WINDOW_S", 0)
    store = TelegramOffsetStore(tmp_path, "token")
    entered, finish = threading.Event(), threading.Event()
    complete_many = store.complete_many

    def paused_write(ids):
        entered.set()
        assert finish.wait(5)
        complete_many(ids)

    monkeypatch.setattr(store, "complete_many", paused_write)
    channel, _ = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(None))
    _buffer_album(channel, [1, 2])
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert channel._write_tasks
        with pytest.raises(RuntimeError, match="failed to flush"):
            await channel.flush_completions(grace=0.01)
    finally:
        finish.set()
        await channel._drain_groups()
        await channel.flush_completions()


async def test_album_drain_joins_siblings_before_reporting_failure(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    channel, _ = _wire_message_channel(
        channel_mod, Update, TelegramOffsetStore(tmp_path, "token"), lambda r: _coro(None),
    )
    failed, finish = asyncio.Event(), asyncio.Event()

    async def failure():
        failed.set()
        raise OSError("disk full")

    sibling = asyncio.create_task(finish.wait())
    channel._group_deliveries.update({asyncio.create_task(failure()), sibling})
    drain = asyncio.create_task(channel._drain_groups())
    try:
        await failed.wait()
        await asyncio.sleep(0)
        assert not drain.done() and not sibling.done()
    finally:
        finish.set()
        with pytest.raises(RuntimeError, match="album delivery failed"):
            await drain
    assert sibling.done() and not channel._group_deliveries
    with pytest.raises(RuntimeError, match="failed to flush"):
        await channel.flush_completions()


async def test_flush_surfaces_finished_poller_failure(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    channel, _ = _wire_message_channel(
        channel_mod, Update, TelegramOffsetStore(tmp_path, "token"), lambda r: _coro(None),
    )

    async def failure():
        raise OSError("cursor write failed")

    channel._polling_task = asyncio.create_task(failure())
    await asyncio.gather(channel._polling_task, return_exceptions=True)
    with pytest.raises(RuntimeError, match="failed to flush"):
        await channel.flush_completions()


async def test_release_ingress_passes_one_deadline_to_flush_and_stop():
    from raven.gateway.manager import ChannelManager

    deadlines = []

    async def flush(*, deadline):
        deadlines.append(deadline)

    async def stop(*, flush_deadline):
        deadlines.append(flush_deadline)

    manager = object.__new__(ChannelManager)
    manager.channels = {
        "telegram": SimpleNamespace(flush_completions=flush, stop=stop, pause_ingress=flush),
    }
    manager._credential_leases = {}
    await manager.release_ingress()
    assert len(deadlines) == 2 and deadlines[0] == deadlines[1]


async def test_real_demote_flushes_completions_and_replays_only_draining_rejected(
    tmp_path, monkeypatch, fake_telegram
):
    import threading

    channel_mod, Update = fake_telegram
    from raven.config.readonly import set_config_readonly
    from raven.gateway import lock
    from raven.gateway.leases import TelegramOffsetStore
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.gateway.manager import ChannelManager
    from raven.proactive_engine.schedulers import tick_ledger
    from raven.spine.scheduler import SchedulerDrainingError

    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)
    monkeypatch.setattr(channel_mod, "_ALBUM_WINDOW_S", 0.01)
    store = TelegramOffsetStore(tmp_path, "token")
    store.write(70)
    loop = asyncio.get_running_loop()
    gate_text, gate_album = loop.create_future(), loop.create_future()
    draining = {"on": False}

    async def submit(req):
        if draining["on"]:
            raise SchedulerDrainingError("draining")
        return _Handle(_OK, gate_album if req.text == "pic" else gate_text)

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)
    inbound = asyncio.Event()
    n = []

    async def get_updates(**kw):
        n.append(1)
        if len(n) == 1:
            return [Update(70)]
        await inbound.wait()  # the next message only arrives during the live demote
        return [Update(71)]

    channel._app = SimpleNamespace(
        bot=SimpleNamespace(get_updates=get_updates), process_update=process_update,
        updater=SimpleNamespace(running=False), running=False, shutdown=lambda: _coro(None),
    )
    channel._stop_event = asyncio.Event()
    channel._polling_task = asyncio.create_task(channel._poll_updates())
    while 70 not in channel._inflight_update_ids:
        await asyncio.sleep(0.01)
    for uid in (72, 73):  # album staged by the live poller, buffered for the flush
        store.stage(uid, {"update_id": uid})
    _buffer_album(channel, [72, 73])
    await channel._drain_groups()
    assert channel._inflight_update_ids == {70, 72, 73}

    async def deactivate():
        draining["on"] = True  # scheduler starts draining; a message lands mid-demote
        inbound.set()
        while 71 not in {u for u, _ in store.staged()}:
            await asyncio.sleep(0.01)  # Update(71) must be staged (then rejected) before pausing
        await channel.pause_ingress()

    async def quiesce(grace):
        gate_text.set_result(None)  # pre-demote turns finish; their writes are NOT awaited here
        gate_album.set_result(None)
        return True

    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    old_lease = CredentialLease("telegram", "token")
    old_lease.acquire()
    channel._credential_lease = old_lease
    new_lease = CredentialLease("telegram", "token")
    write_entered, finish_write = threading.Event(), threading.Event()
    real_complete_many = store.complete_many

    def slow_complete_many(ids):
        write_entered.set()
        assert finish_write.wait(5)
        real_complete_many(ids)

    store.complete_many = slow_complete_many
    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": channel}
    manager._credential_leases = {}

    accepted = []

    async def accept(req):
        accepted.append(req)
        return _Handle(_OK)

    channel2, process_update2 = _wire_message_channel(channel_mod, Update, store, accept)
    channel2._credential_lease = new_lease

    async def get_updates2(**kw):
        channel2._stop_event.set()
        return []

    channel2._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates2), process_update=process_update2)
    channel2._stop_event = asyncio.Event()

    async def activate():
        await channel2._poll_updates()
        await asyncio.gather(*channel2._completions)

    handle = lock.acquire(now=1000)
    lifecycle = GatewayLifecycle(
        role="active", handle=handle, snapshot=lambda: {}, roots=lambda: [],
        quiesce=quiesce, activate=activate, deactivate=deactivate, checkpoint=lambda: None,
        release_ingress=manager.release_ingress,
    )
    demote = asyncio.create_task(lifecycle.demote())
    try:
        assert await asyncio.to_thread(write_entered.wait, 5)
        assert not demote.done()
        with pytest.raises(CredentialLeaseUnavailable):
            new_lease.acquire()
        finish_write.set()
        result = await demote
        assert result["ok"] and channel._credential_lease is None
        new_lease.acquire()  # only after the durable writes finished and ingress released
        assert [u for u, _ in store.staged()] == [71]
        cursor_before = store.read()
        assert (await lifecycle.promote())["ok"]
        assert len(accepted) == 1 and store.staged() == []  # only the rejected message replays
        assert accepted[0].text == "hi"
        assert store.read() > cursor_before
    finally:
        finish_write.set()
        await asyncio.gather(demote, return_exceptions=True)
        old_lease.release()
        new_lease.release()
        lifecycle.close()
        set_config_readonly(None)
        tick_ledger.reset_for_tests()


async def test_failing_durable_write_refuses_demote_and_keeps_lease(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.config.readonly import set_config_readonly
    from raven.gateway import lock
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable, TelegramOffsetStore
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.gateway.manager import ChannelManager
    from raven.proactive_engine.schedulers import tick_ledger

    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)
    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    store = TelegramOffsetStore(tmp_path, "token")
    store.stage(50, {"update_id": 50})

    def boom(ids):
        raise OSError("disk full")

    store.complete_many = boom
    channel, _ = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(_OK)))
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    turn = asyncio.get_running_loop().create_future()
    channel._complete_when_done([50], _Handle(_OK, turn))
    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": channel}
    manager._credential_leases = {}

    async def quiesce(grace):
        turn.set_result(None)
        return True

    lifecycle = GatewayLifecycle(
        role="active", handle=lock.acquire(now=1000), snapshot=lambda: {}, roots=lambda: [],
        quiesce=quiesce, activate=lambda: _coro(None), deactivate=channel.pause_ingress,
        checkpoint=lambda: None, release_ingress=manager.release_ingress,
    )
    try:
        with pytest.raises(RuntimeError, match="failed to flush"):
            await lifecycle.demote()
        assert lifecycle.role == "draining" and lifecycle.handle is not None
        assert channel._credential_lease is lease
        assert [u for u, _ in store.staged()] == [50]
        with pytest.raises(CredentialLeaseUnavailable):
            CredentialLease("telegram", "token").acquire()
    finally:
        lease.release()
        lifecycle.close()
        set_config_readonly(None)
        tick_ledger.reset_for_tests()


async def test_demote_shutdown_timeout_recovers_owned_telegram(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.config.readonly import set_config_readonly
    from raven.gateway import lock
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable, TelegramOffsetStore
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.gateway.manager import ChannelManager
    from raven.proactive_engine.schedulers import tick_ledger

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)
    accepted = []
    received = asyncio.Event()
    shutdown_release = asyncio.Event()
    store = TelegramOffsetStore(tmp_path, "token")

    async def submit(req):
        accepted.append(req.text)
        received.set()
        return _Handle(_OK)

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    updates = asyncio.Queue()

    class App:
        running = True
        updater = SimpleNamespace(running=False)
        bot = SimpleNamespace(get_updates=lambda **kw: updates.get())

        async def stop(self):
            self.running = False

        async def shutdown(self):
            try:
                await shutdown_release.wait()
            except asyncio.CancelledError:
                await shutdown_release.wait()

        async def initialize(self):
            pass

        async def start(self):
            self.running = True

        async def process_update(self, update):
            await process_update(update)

    channel._app = App()
    channel._running = True
    channel._polling_task = asyncio.create_task(channel._poll_updates())
    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": channel}
    manager._credential_leases = {}
    manager._tasks = {}
    manager._locks = {}
    manager._ingress_paused = False

    original_stop = channel.stop

    async def short_stop(*, flush_deadline=None):
        await original_stop(flush_deadline=min(flush_deadline, asyncio.get_running_loop().time() + 0.15))

    lifecycle = GatewayLifecycle(
        role="active", handle=lock.acquire(now=1000), snapshot=lambda: {}, roots=lambda: [],
        quiesce=lambda grace: _coro(True), activate=manager.resume_ingress,
        deactivate=manager.pause_ingress, checkpoint=lambda: None, release_ingress=manager.release_ingress,
    )
    try:
        channel.stop = short_stop
        with pytest.raises(TimeoutError):
            await lifecycle.demote()
        channel.stop = original_stop
        assert channel._credential_lease is lease and channel._app_stopped
        with pytest.raises(CredentialLeaseUnavailable):
            CredentialLease("telegram", "token").acquire()
        shutdown_release.set()
        assert (await lifecycle.promote())["ok"]
        assert channel._credential_lease is lease and channel._app.running
        await updates.put([Update(90)])
        await asyncio.wait_for(received.wait(), 2)
        assert accepted == ["hi"]
    finally:
        shutdown_release.set()
        await original_stop()
        lifecycle.close()
        set_config_readonly(None)
        tick_ledger.reset_for_tests()


async def test_replay_skips_update_completed_after_snapshot(tmp_path, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    store.write(90)
    store.stage(90, {"update_id": 90})
    submitted = []

    async def submit(req):
        submitted.append(req)
        return _Handle(_OK)

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)

    async def get_updates(**kw):
        channel._stop_event.set()
        return []

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    stale = store.staged()  # replay's snapshot ...
    store.complete_many([90])  # ... then the turn finishes and leaves in-flight
    store.staged = lambda: stale
    store.completed = lambda: set()
    await channel._poll_updates()
    assert submitted == []


async def test_tui_relay_production_finally_uses_single_shared_deadline(tmp_path, monkeypatch):
    import socket
    import threading

    import aiohttp

    from raven.cli import _tui_relay as relay_mod
    from raven.cli import tui_commands
    from raven.cli._tui_relay import AttachPlan, _RestartingWebSocket

    aborted = []
    reconnect_entered = threading.Event()  # set inside the 2nd ws_connect (relay runs in a worker thread)
    child_exit = threading.Event()
    child_exited = threading.Event()
    now = [100.0]
    full_budget = 0.50
    restart_cancelled_by_teardown = False
    close_wait_timeouts = []
    reconnect_deadlines = []
    sockets = []

    class LoopProxy:
        def __init__(self, loop):
            self.loop = loop

        def time(self):
            return now[0]

        def __getattr__(self, name):
            return getattr(self.loop, name)

    class AsyncioProxy:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        def get_running_loop(self):
            return LoopProxy(asyncio.get_running_loop())

        async def sleep(self, delay):
            await asyncio.sleep(0 if delay == 0.15 else delay)

        def timeout(self, delay):
            # Reconnect budget is judged by the fake clock only: never expire on wall time.
            import contextlib

            @contextlib.asynccontextmanager
            async def _unbounded():
                yield

            return _unbounded()

        async def wait_for(self, aw, timeout):
            if child_exited.is_set():
                close_wait_timeouts.append(timeout)
                aw.cancel()
                raise TimeoutError
            return await asyncio.wait_for(aw, timeout)

    class ObservedWebSocket(_RestartingWebSocket):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, budget=full_budget)
            sockets.append(self)

        async def _restart(self, old):
            nonlocal restart_cancelled_by_teardown
            try:
                await super()._restart(old)
            except asyncio.CancelledError:
                assert child_exited.is_set() and reconnect_entered.is_set()
                restart_cancelled_by_teardown = True
                raise

        async def close(self):
            assert restart_cancelled_by_teardown and not self._aborted
            assert self._reconnect_deadline == reconnect_deadlines[0]
            await super().close()

    class ClosedSocket:
        close_code = 1012

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            await asyncio.Event().wait()  # stalled peer

    class FakeSession:
        calls = 0

        def __init__(self, *a, **k):
            pass

        async def ws_connect(self, *a, **k):
            FakeSession.calls += 1
            if FakeSession.calls == 1:
                return ClosedSocket()
            reconnect_deadlines.append(sockets[0]._reconnect_deadline)
            reconnect_entered.set()
            await asyncio.Event().wait()  # stalled reconnect

        async def close(self):
            pass

    class FakeProc:
        returncode = 0

        def kill(self):
            pass

        waited = False

        def wait(self, timeout=None):
            if not FakeProc.waited:
                FakeProc.waited = True
                assert child_exit.wait(5)
                child_exited.set()

    server, client = socket.socketpair()
    client.sendall(b"secret\n")
    monkeypatch.setattr("raven.cli.serve_commands._read_serve_record", lambda: None)
    monkeypatch.setattr(tui_commands, "_spawn_with_rpc_socket", lambda *a, **k: (FakeProc(), socket.socket(), "secret"))

    async def accept(sock, timeout):
        return server

    monkeypatch.setattr(tui_commands, "_accept_with_timeout", accept)
    monkeypatch.setattr(aiohttp, "ClientSession", FakeSession)
    monkeypatch.setattr(relay_mod, "asyncio", AsyncioProxy())
    monkeypatch.setattr(relay_mod, "_RestartingWebSocket", ObservedWebSocket)
    monkeypatch.setattr(_RestartingWebSocket, "_abort", lambda self, w: aborted.append(w))
    plan = AttachPlan(1, "t", tmp_path)
    try:
        run = asyncio.create_task(asyncio.to_thread(
            relay_mod.run_subprocess_attached, "node", [], tmp_path, plan, forward_signals=False,
        ))
        assert await asyncio.to_thread(reconnect_entered.wait, 5)
        assert reconnect_deadlines == [100.5]
        now[0] = 100.25
        child_exit.set()
        await run
        assert FakeSession.calls >= 2
        assert restart_cancelled_by_teardown
        assert aborted
        assert close_wait_timeouts == [0.25]
    finally:
        child_exit.set()
        client.close()
        server.close()


async def test_telegram_stop_cancels_idle_long_poll_and_releases_lease(tmp_path, monkeypatch, fake_telegram):
    import time

    channel_mod, Update = fake_telegram
    from raven.gateway.leases import CredentialLease, TelegramOffsetStore

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    store = TelegramOffsetStore(tmp_path, "token")
    channel, process_update = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(_OK)))
    poll_started = asyncio.Event()

    async def hanging_get_updates(**kw):
        poll_started.set()
        await asyncio.sleep(10)
        return []

    channel._app = SimpleNamespace(
        bot=SimpleNamespace(get_updates=hanging_get_updates), process_update=process_update,
        updater=SimpleNamespace(running=False), running=False, shutdown=lambda: _coro(None),
    )
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    channel._stop_event = asyncio.Event()
    channel._polling_task = asyncio.create_task(channel._poll_updates())
    try:
        await asyncio.wait_for(poll_started.wait(), timeout=2)
        started = time.monotonic()
        await channel.stop()
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, elapsed
        assert channel._credential_lease is None
        assert channel._polling_task is None
        probe = CredentialLease("telegram", "token")
        probe.acquire()
        probe.release()
    finally:
        if channel._polling_task is not None and not channel._polling_task.done():
            channel._polling_task.cancel()
            await asyncio.gather(channel._polling_task, return_exceptions=True)
        lease.release()


async def test_channel_manager_stop_one_keeps_adapter_on_failed_stop():
    from raven.gateway.manager import ChannelManager

    class _FailingStop:
        is_running = True

        async def stop(self):
            raise RuntimeError("lease still held")

    adapter = _FailingStop()
    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": adapter}
    manager._tasks = {}
    manager._credential_leases = {}
    manager._locks = {}
    manager.on_stopped = None

    outcome = await manager.stop_one("telegram")
    assert outcome != "stopped"
    assert outcome == "stop_failed"
    assert manager.channels.get("telegram") is adapter


async def test_telegram_stop_refuses_lease_release_when_teardown_exceeds_deadline(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable, TelegramOffsetStore

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    store = TelegramOffsetStore(tmp_path, "token")
    channel, process_update = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(_OK)))

    async def stalled_shutdown():
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            await asyncio.sleep(5)

    channel._app = SimpleNamespace(
        bot=SimpleNamespace(get_updates=lambda **kw: _coro([])), process_update=process_update,
        updater=SimpleNamespace(running=False), running=False, shutdown=stalled_shutdown,
    )
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    loop = asyncio.get_running_loop()
    started = loop.time()
    deadline = started + 0.15
    try:
        with pytest.raises(TimeoutError):
            await channel.stop(flush_deadline=deadline)
        assert loop.time() - started < 0.40
        assert channel._credential_lease is lease
        assert channel._dangling_tasks
        with pytest.raises(CredentialLeaseUnavailable):
            CredentialLease("telegram", "token").acquire()
    finally:
        await asyncio.gather(*tuple(channel._dangling_tasks), return_exceptions=True)
        lease.release()


def _recoverable_app(updates, shutdown, counters):
    class App:
        running = True
        updater = SimpleNamespace(running=False)
        bot = SimpleNamespace(get_updates=lambda **kw: updates.get())

        def __init__(self, process_update):
            self._process = process_update

        async def stop(self):
            self.running = False

        async def shutdown(self):
            await shutdown()

        async def initialize(self):
            counters["initialize"] = counters.get("initialize", 0) + 1

        async def start(self):
            counters["start"] = counters.get("start", 0) + 1
            self.running = True

        async def process_update(self, update):
            await self._process(update)

    return App


async def test_shutdown_completing_past_deadline_keeps_telegram_recoverable(tmp_path, monkeypatch, fake_telegram):
    import time

    channel_mod, Update = fake_telegram
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable, TelegramOffsetStore

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    store = TelegramOffsetStore(tmp_path, "token")
    accepted, received = [], asyncio.Event()

    async def submit(req):
        accepted.append(req.text)
        received.set()
        return _Handle(_OK)

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)
    updates, counters = asyncio.Queue(), {}

    async def shutdown():
        time.sleep(0.2)  # completes, but only after the deadline has passed

    channel._app = _recoverable_app(updates, shutdown, counters)(process_update)
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    channel._running = True
    channel._polling_task = asyncio.create_task(channel._poll_updates())
    try:
        with pytest.raises(TimeoutError):
            await channel.stop(flush_deadline=asyncio.get_running_loop().time() + 0.1)
        assert channel._credential_lease is lease and channel._app is not None
        assert channel._teardown_incomplete and channel._app_shutdown
        with pytest.raises(CredentialLeaseUnavailable):
            CredentialLease("telegram", "token").acquire()
        await channel.resume_ingress()
        assert counters.get("initialize") == 1 and counters.get("start") == 1
        await updates.put([Update(70)])
        await asyncio.wait_for(received.wait(), 2)
        assert accepted == ["hi"]
    finally:
        await channel.stop()
        lease.release()


async def test_failed_promote_does_not_start_telegram_after_role_returns_to_draining(
    tmp_path, monkeypatch, fake_telegram,
):
    channel_mod, Update = fake_telegram
    from raven.config.readonly import set_config_readonly
    from raven.gateway import lock
    from raven.gateway.leases import CredentialLease, TelegramOffsetStore
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.gateway.manager import ChannelManager
    from raven.proactive_engine.schedulers import tick_ledger

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)
    release = asyncio.Event()
    store = TelegramOffsetStore(tmp_path, "token")
    channel, process_update = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(_OK)))
    counters = {}

    async def shutdown():
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass  # un-cancellable shutdown

    channel._app = _recoverable_app(asyncio.Queue(), shutdown, counters)(process_update)
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    channel._running = True
    channel._polling_task = asyncio.create_task(channel._poll_updates())
    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": channel}
    manager._credential_leases = {}
    manager._tasks = {}
    manager._locks = {}
    manager._ingress_paused = False
    original_stop = channel.stop

    async def short_stop(*, flush_deadline=None):
        await original_stop(flush_deadline=min(flush_deadline, asyncio.get_running_loop().time() + 0.15))

    lifecycle = GatewayLifecycle(
        role="active", handle=lock.acquire(now=1000), snapshot=lambda: {}, roots=lambda: [],
        quiesce=lambda grace: _coro(True), activate=manager.resume_ingress,
        deactivate=manager.pause_ingress, checkpoint=lambda: None, release_ingress=manager.release_ingress,
    )
    try:
        channel.stop = short_stop
        with pytest.raises(TimeoutError):
            await lifecycle.demote()
        channel.stop = original_stop
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(lifecycle.promote(), 0.3)  # promotion gives up mid-recovery
        assert lifecycle.role == "draining"
        assert not [t for t in manager._tasks.values() if not t.done()]
        assert "start" not in counters
        release.set()
        await asyncio.sleep(0.2)  # late shutdown completion must not revive ingress
        assert "start" not in counters
        assert channel._polling_task is None or channel._polling_task.done()
    finally:
        release.set()
        await original_stop()
        lifecycle.close()
        set_config_readonly(None)
        tick_ledger.reset_for_tests()


async def test_album_timeout_then_rollback_starts_clean_replacement_poller(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import CredentialLease, CredentialLeaseUnavailable, TelegramOffsetStore

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    store = TelegramOffsetStore(tmp_path, "token")
    accepted, received = [], asyncio.Event()

    async def submit(req):
        accepted.append(req.text)
        received.set()
        return _Handle(_OK)

    channel, process_update = _wire_message_channel(channel_mod, Update, store, submit)
    updates, counters = asyncio.Queue(), {}

    async def shutdown():
        pass

    channel._app = _recoverable_app(updates, shutdown, counters)(process_update)
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    channel._running = True
    channel._polling_task = asyncio.create_task(channel._poll_updates())  # live poller
    await asyncio.sleep(0.05)
    stalled = asyncio.create_task(asyncio.sleep(30))  # album delivery stuck past the deadline
    channel._group_deliveries.add(stalled)
    channel._group_tasks["5"] = stalled
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        with pytest.raises(TimeoutError):
            await channel.stop(flush_deadline=started + 0.15)
        assert loop.time() - started < 0.5
        await asyncio.sleep(0.05)  # live poller finishes its own bounded drain
        assert channel._credential_lease is lease
        assert not channel._group_deliveries and not channel._group_tasks
        with pytest.raises(CredentialLeaseUnavailable):
            CredentialLease("telegram", "token").acquire()
        await channel.resume_ingress()
        await updates.put([Update(80)])
        await asyncio.wait_for(received.wait(), 2)
        assert accepted == ["hi"]
        assert not channel._polling_task.done()
    finally:
        await channel.stop()
        lease.release()

async def test_album_cancelled_in_debounce_replays_once(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    channel, _ = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(_OK)))
    args = ("1", 1, object(), "c", ["m.png"], {}, "s")
    monkeypatch.setattr(channel, "_sender_id", lambda u: "u")
    monkeypatch.setattr(channel, "_start_typing", lambda c: None)
    channel._buffer_group(*args, update_id=7)
    channel._buffer_group(*args, update_id=7)  # replayed duplicate item
    assert channel._group_buffers["1:1"]["updates"] == [7]
    with pytest.raises(TimeoutError):
        await channel._drain_groups(asyncio.get_running_loop().time() + 0.01 - 0.01)
    assert not channel._group_buffers and not channel._group_tasks


async def test_stop_deadline_wakes_poller_already_inside_unbounded_drain(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.config.readonly import set_config_readonly
    from raven.gateway import lock
    from raven.gateway.leases import CredentialLease, TelegramOffsetStore
    from raven.gateway.lifecycle import GatewayLifecycle
    from raven.gateway.manager import ChannelManager
    from raven.proactive_engine.schedulers import tick_ledger

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)
    store = TelegramOffsetStore(tmp_path, "token")
    accepted = []
    seen_ids, got = [], {90: asyncio.Event(), 91: asyncio.Event()}

    async def submit(req):
        accepted.append(req.text)
        return _Handle(_OK)

    channel, wired = _wire_message_channel(channel_mod, Update, store, submit)

    async def process_update(update):
        seen_ids.append(update.update_id)
        if update.message is None:
            await wired(update)
        else:
            await channel._on_message(update, None)  # real message-bearing update
        got[update.update_id].set()

    updates, counters = asyncio.Queue(), {}

    async def shutdown():
        pass

    channel._app = _recoverable_app(updates, shutdown, counters)(process_update)
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    channel._running = True
    entered, original = asyncio.Event(), channel._drain_groups

    async def spy(deadline=None):
        if deadline is None and channel._group_deliveries:
            entered.set()  # poller is inside the drain with NO deadline yet
        await original(deadline)

    channel._drain_groups = spy
    channel._polling_task = asyncio.create_task(channel._poll_updates())
    await asyncio.sleep(0.05)
    stalled = asyncio.create_task(asyncio.sleep(30))
    channel._group_deliveries.add(stalled)
    channel._group_tasks["5"] = stalled
    await updates.put([Update(90)])
    await asyncio.wait_for(entered.wait(), 2)
    assert channel._stop_deadline is None
    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": channel}
    manager._credential_leases = {}
    manager._tasks = {}
    manager._locks = {}
    manager._ingress_paused = False
    lifecycle = GatewayLifecycle(
        role="active", handle=lock.acquire(now=1000), snapshot=lambda: {}, roots=lambda: [],
        quiesce=lambda grace: _coro(True), activate=manager.resume_ingress,
        deactivate=manager.pause_ingress, checkpoint=lambda: None, release_ingress=manager.release_ingress,
    )
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        result = await asyncio.wait_for(lifecycle.demote(grace=0.15), 2)  # production path: pause_ingress first
        assert result["ok"] is False
        assert loop.time() - started < 0.6  # bounded: never hangs inside pause_ingress
        await asyncio.sleep(0.05)  # woken poller finishes its bounded drain
        assert channel._credential_lease is lease
        assert not channel._group_deliveries and not channel._group_tasks
        channel._drain_groups = original
        monkeypatch.setenv("RAVEN_GATEWAY_ROLE", "active")  # demote set standby; rollback re-promotes
        await channel.resume_ingress()
        raw91 = {"text": "post-rollback-91", "caption": None, "chat_id": 5, "media_group_id": None,
                 "photo": None, "voice": None, "audio": None, "document": None}
        await updates.put([Update(91, raw91)])
        await asyncio.wait_for(got[91].wait(), 2)
        assert 91 in seen_ids
        assert "post-rollback-91" in accepted  # delivered end to end into submit, not just the hook
        assert not channel._polling_task.done()
    finally:
        await channel.stop()
        lease.release()
        lifecycle.close()
        set_config_readonly(None)
        tick_ledger.reset_for_tests()


@pytest.mark.parametrize("mode", ["replay", "batch"])
async def test_failed_promotion_during_store_await_never_dispatches(tmp_path, fake_telegram, mode):
    import threading

    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore
    from raven.gateway.manager import ChannelManager

    store = TelegramOffsetStore(tmp_path, "token")
    channel = channel_mod.TelegramChannel(SimpleNamespace(token="token", proxy=None))
    channel._offset_store = store
    loop = asyncio.get_running_loop()
    entered, gate = asyncio.Event(), threading.Event()
    dispatched = []

    async def process_durably(update, st):
        dispatched.append(update.update_id)

    channel._process_durably = process_durably
    batches = [[Update(1), Update(2)]]

    async def get_updates(**kw):
        if mode == "batch" and batches:
            return batches.pop()
        await asyncio.Event().wait()

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates))

    def block(real):
        def wrapper(*a, **k):
            loop.call_soon_threadsafe(entered.set)
            gate.wait(5)  # the poller is suspended inside the awaited store call
            return real(*a, **k)
        return wrapper

    if mode == "replay":
        for i in (1, 2):
            store.stage(i, {"update_id": i})
        store.is_completed = block(store.is_completed)
    else:
        store.stage = block(store.stage)
    channel._running = True
    channel._polling_task = asyncio.create_task(channel._poll_updates())

    class Bad:
        is_running = False

        async def start(self):
            raise RuntimeError("boom")

        async def stop(self):
            pass

    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": channel, "bad": Bad()}
    manager._credential_leases = {}
    manager._tasks = {}
    manager._locks = {}
    manager._ingress_paused = False

    async def start_channel(name, ch):
        if name == "telegram":
            await asyncio.sleep(30)
        else:
            await ch.start()

    manager._start_channel = start_channel
    try:
        await asyncio.wait_for(entered.wait(), 2)
        with pytest.raises(RuntimeError):
            await manager.resume_ingress()  # fails readiness and bumps the generation
        gate.set()
        await asyncio.wait_for(channel._polling_task, 2)
        assert dispatched == []
    finally:
        gate.set()
        channel._stop_event.set()
        if not channel._polling_task.done():
            channel._polling_task.cancel()
            with contextlib.suppress(BaseException):
                await channel._polling_task


@pytest.mark.parametrize("mode", ["replay", "batch"])
async def test_superseded_poller_stops_dispatching_after_failed_promotion(tmp_path, fake_telegram, mode):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import TelegramOffsetStore

    store = TelegramOffsetStore(tmp_path, "token")
    channel = channel_mod.TelegramChannel(SimpleNamespace(token="token", proxy=None))
    channel._offset_store = store
    dispatched, inside, gate = [], asyncio.Event(), asyncio.Event()

    async def process_update(update):
        dispatched.append(update.update_id)
        inside.set()
        await gate.wait()  # poller provably inside the first dispatch

    batches = [[Update(1), Update(2), Update(3)]]

    async def get_updates(**kw):
        if batches:
            return batches.pop()
        await asyncio.Event().wait()

    channel._app = SimpleNamespace(bot=SimpleNamespace(get_updates=get_updates), process_update=process_update)
    if mode == "replay":
        for i in (1, 2, 3):
            store.stage(i, {"update_id": i})
        batches.clear()
    task = asyncio.create_task(channel._poll_updates())
    try:
        await asyncio.wait_for(inside.wait(), 2)
        channel._resume_gen += 1  # what ChannelManager does on failed promotion
        gate.set()
        if mode == "replay":
            await asyncio.wait_for(task, 2)
        else:
            await asyncio.sleep(0.1)
            channel._stop_event.set()
            channel._cancel_idle_poll()
            await asyncio.wait_for(task, 2)
        assert dispatched == [1]
    finally:
        gate.set()
        channel._stop_event.set()
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task


async def test_album_rollback_replays_every_item_exactly_once(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import CredentialLease, TelegramOffsetStore

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    store = TelegramOffsetStore(tmp_path, "token")
    channel, _ = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(_OK)))

    def msg(caption, key, kind):
        raw = {"text": None, "caption": caption, "chat_id": 5, "media_group_id": "g",
               "photo": None, "voice": None, "audio": None, "document": None}
        raw[kind] = [{"file_id": key}] if kind == "photo" else {"file_id": key}
        return raw

    items = {41: msg("cap", "a", "photo"), 42: msg(None, "b", "photo"), 43: msg(None, "c", "document")}
    for uid, raw in items.items():
        store.stage(uid, Update(uid, raw).to_dict())
    published = []

    async def publish(**kw):
        published.append(kw)

    channel.intake.publish = publish

    async def download(media_obj, kind):
        return f"/m/{media_obj.file_id}"

    channel._download = download

    async def process_update(update):
        await channel._on_message(update, None)  # real _on_message -> _buffer_group -> _flush_group

    updates, counters = asyncio.Queue(), {}

    async def shutdown():
        pass

    channel._app = _recoverable_app(updates, shutdown, counters)(process_update)
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    channel._running = True

    # Gate the real _flush_group debounce sleep (identified by its window value) on explicit events.
    marker = 7.25
    monkeypatch.setattr(channel_mod, "_ALBUM_WINDOW_S", marker)
    phase = {"gate": asyncio.Event(), "entered": asyncio.Event()}
    real_sleep = asyncio.sleep

    class _Aio:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(delay, *a, **k):
            if delay == marker:
                phase["entered"].set()  # flush is in debounce, buffer not yet popped
                await phase["gate"].wait()
                return
            await real_sleep(delay, *a, **k)

    monkeypatch.setattr(channel_mod, "asyncio", _Aio())

    async def buffered_and_sleeping():
        await phase["entered"].wait()
        while len(channel._group_buffers.get("5:g", {}).get("updates", [])) < 3:
            await asyncio.sleep(0)  # yield only; bounded by the caller's wait_for

    done, loop = asyncio.Event(), asyncio.get_running_loop()
    real_complete = store.complete_many

    def complete_many(ids):
        real_complete(ids)
        if set(ids) >= set(items):
            loop.call_soon_threadsafe(done.set)

    store.complete_many = complete_many
    channel._polling_task = asyncio.create_task(channel._poll_updates())
    try:
        await asyncio.wait_for(buffered_and_sleeping(), 2.0)  # album buffered, flush parked in debounce
        with pytest.raises(TimeoutError):
            await channel.stop(flush_deadline=asyncio.get_running_loop().time() + 0.1)
        async def torn_down():
            while channel._group_buffers or channel._group_tasks:
                await asyncio.sleep(0)  # yield only; cancelled flush finishing its cleanup

        await asyncio.wait_for(torn_down(), 2.0)
        assert not published
        phase.update(gate=asyncio.Event(), entered=asyncio.Event())  # fresh gate for the replay flush
        monkeypatch.setenv("RAVEN_GATEWAY_ROLE", "active")
        await channel.resume_ingress()
        await asyncio.wait_for(buffered_and_sleeping(), 2.0)  # all 3 re-buffered, flush parked again
        assert not published
        phase["gate"].set()  # release the replay debounce
        await asyncio.wait_for(done.wait(), 2.0)
        assert len(published) == 1
        assert "cap" in published[0]["content"]
        assert published[0]["media"] == ["/m/a", "/m/b", "/m/c"]
        assert store.completed() >= set(items)
    finally:
        await channel.stop()
        lease.release()


async def test_failed_resume_suspends_started_telegram_and_keeps_lease(tmp_path, monkeypatch, fake_telegram):
    channel_mod, Update = fake_telegram
    from raven.gateway.leases import CredentialLease, TelegramOffsetStore
    from raven.gateway.manager import ChannelManager

    monkeypatch.setenv("RAVEN_HOST_LOCKS_DIR", str(tmp_path / "locks"))
    store = TelegramOffsetStore(tmp_path, "token")
    channel, process_update = _wire_message_channel(channel_mod, Update, store, lambda r: _coro(_Handle(_OK)))
    counters = {}

    async def shutdown():
        pass

    channel._app = _recoverable_app(asyncio.Queue(), shutdown, counters)(process_update)
    lease = CredentialLease("telegram", "token")
    lease.acquire()
    channel._credential_lease = lease
    channel._app_shutdown = True

    class Bad:
        is_running = False

        async def start(self):
            raise RuntimeError("boom")

        async def stop(self):
            pass

    manager = object.__new__(ChannelManager)
    manager.channels = {"telegram": channel, "bad": Bad()}
    manager._credential_leases = {}
    manager._tasks = {}
    manager._locks = {}
    manager._ingress_paused = False

    async def start_channel(name, ch):
        await ch.resume_ingress() if name == "telegram" else await ch.start()

    manager._start_channel = start_channel
    try:
        with pytest.raises(RuntimeError):
            await manager.resume_ingress()
        poll = channel._polling_task
        assert poll is None or poll.done()
        assert channel._credential_lease is lease
    finally:
        await channel.stop()
