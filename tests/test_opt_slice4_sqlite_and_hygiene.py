"""Regression tests for slice 4: SQLite WAL + vector cache, teardown guards, bounded hygiene."""

import asyncio
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raven.agent.loop import checkpoint
from raven.agent.task_board import hybrid
from raven.agent.task_board.store import EMBEDDINGS_FILENAME, _clear_vectors, remove_embeddings


@pytest.fixture(autouse=True)
def _fresh_cache():
    hybrid._VECTOR_CACHE.clear()
    yield
    hybrid._VECTOR_CACHE.clear()


def _vec(x):
    return [float(x), 0.0, 0.0]


def test_wal_and_busy_timeout(tmp_path):
    conn = hybrid._connect(tmp_path / "e.db")
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    finally:
        conn.close()


def test_read_vectors_caches_and_invalidates(tmp_path, monkeypatch):
    path = tmp_path / "e.db"
    items = [("g1", "text one")]
    hybrid._write_vectors(path, "m", [("g1", "text one", _vec(1))])
    first = hybrid._read_vectors(path, "m", items)
    assert first["g1"][0] == 1.0

    calls = []
    real = sqlite3.connect
    monkeypatch.setattr(hybrid.sqlite3, "connect", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    assert hybrid._read_vectors(path, "m", items)["g1"][0] == 1.0
    assert calls == []  # served from cache

    # same-process write invalidates
    hybrid._write_vectors(path, "m", [("g1", "text one", _vec(2))])
    assert hybrid._read_vectors(path, "m", items)["g1"][0] == 2.0

    # cross-connection write (WAL: main file untouched) is seen
    other = real(path)
    other.execute("PRAGMA journal_mode=WAL")
    key = hybrid._key("m", "text one")
    other.execute("UPDATE vec SET vec = ? WHERE key = ?", (np.asarray(_vec(3), dtype=np.float32).tobytes(), key))
    other.commit()
    try:
        assert hybrid._read_vectors(path, "m", items)["g1"][0] == 3.0
    finally:
        other.close()

    # clear invalidates
    _clear_vectors(path)
    assert hybrid._read_vectors(path, "m", items) == {}


def test_vector_cache_bounded(tmp_path):
    for i in range(hybrid._VECTOR_CACHE_MAX + 4):
        p = tmp_path / f"{i}.db"
        hybrid._write_vectors(p, "m", [("g", "t", _vec(i))])
        hybrid._read_vectors(p, "m", [("g", "t")])
    assert len(hybrid._VECTOR_CACHE) <= hybrid._VECTOR_CACHE_MAX


def test_remove_embeddings_invalidates_cache_and_removes_wal_sidecars(tmp_path):
    path = tmp_path / EMBEDDINGS_FILENAME
    items = [("g1", "text one")]
    hybrid._write_vectors(path, "m", [("g1", "text one", _vec(1))])
    assert hybrid._read_vectors(path, "m", items)["g1"][0] == 1.0
    assert (path.resolve(), "m") in hybrid._VECTOR_CACHE

    wal = path.with_name(path.name + "-wal")
    shm = path.with_name(path.name + "-shm")
    wal.write_bytes(b"stale-wal")
    shm.write_bytes(b"stale-shm")

    remove_embeddings(tmp_path)

    assert not path.exists()
    assert not wal.exists()
    assert not shm.exists()
    assert (path.resolve(), "m") not in hybrid._VECTOR_CACHE


def test_read_vectors_recovers_uncheckpointed_wal_without_shm(tmp_path):
    path = tmp_path / "wal_recovery.db"
    items = [("g1", "text one")]
    hybrid._write_vectors(path, "m", [("g1", "text one", _vec(1))])

    writer = sqlite3.connect(path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        key = hybrid._key("m", "text one")
        writer.execute("UPDATE vec SET vec = ? WHERE key = ?", (np.asarray(_vec(9), dtype=np.float32).tobytes(), key))
        writer.commit()
        # Snapshot DB + uncheckpointed WAL to a fresh directory with no -shm sidecar.
        wal = path.with_name(path.name + "-wal")
        assert wal.exists() and wal.stat().st_size > 0
        copy_dir = tmp_path / "copy"
        copy_dir.mkdir()
        copy_db = copy_dir / path.name
        copy_db.write_bytes(path.read_bytes())
        copy_db.with_name(copy_db.name + "-wal").write_bytes(wal.read_bytes())
    finally:
        writer.close()

    assert not copy_db.with_name(copy_db.name + "-shm").exists()
    found = hybrid._read_vectors(copy_db, "m", items)
    assert found["g1"][0] == 9.0


def test_fingerprint_detects_wal_header_change_with_same_size_and_mtime(tmp_path):
    path = tmp_path / "hdr.db"
    path.write_bytes(b"db")
    wal = path.with_name(path.name + "-wal")
    wal.write_bytes(b"\x00" * 64)
    st = wal.stat()
    fp1 = hybrid._fingerprint(path)

    wal.write_bytes(b"\x01" + b"\x00" * 63)
    os.utime(wal, ns=(st.st_atime_ns, st.st_mtime_ns))
    fp2 = hybrid._fingerprint(path)

    assert fp1 != fp2


def test_stage_locks_bounded_never_evict_held(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_STAGE_LOCKS_MAX", 3)
    checkpoint._STAGE_LOCKS.clear()
    held = tmp_path / "held"
    with checkpoint._stage_lock(held):
        for i in range(10):
            with checkpoint._stage_lock(tmp_path / f"i{i}"):
                pass
        assert held in checkpoint._STAGE_LOCKS
        assert checkpoint._STAGE_LOCKS[held][0].locked()
    assert len(checkpoint._STAGE_LOCKS) <= checkpoint._STAGE_LOCKS_MAX
    checkpoint._STAGE_LOCKS.clear()


def test_stage_lock_still_excludes(tmp_path):
    checkpoint._STAGE_LOCKS.clear()
    order = []
    idx = tmp_path / "x"

    def worker(n):
        with checkpoint._stage_lock(idx):
            order.append(("in", n))
            time.sleep(0.05)
            order.append(("out", n))

    ts = [threading.Thread(target=worker, args=(n,)) for n in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for a, b in zip(order[::2], order[1::2]):
        assert a[0] == "in" and b == ("out", a[1])


@pytest.mark.parametrize("transport_mode", ["none", "raises"])
def test_windows_transport_guard(monkeypatch, transport_mode):
    from raven.acp_client import windows

    class FakeJob:
        def __init__(self):
            self.closed = False

        def assign(self, pid):
            raise RuntimeError("assign boom")

        def close(self):
            self.closed = True

    class BadTransport:
        def __init__(self):
            self.called = False

        def close(self):
            self.called = True
            raise RuntimeError("close boom")

    class FakeProc:
        pid = 12345
        stdin = None

        def __init__(self, transport):
            self.killed = False
            self._transport = transport

        def kill(self):
            self.killed = True

    transport = None if transport_mode == "none" else BadTransport()
    proc = FakeProc(transport)
    job = FakeJob()

    async def fake_spawn(*args, **kwargs):
        return proc

    monkeypatch.setattr(windows, "JobObject", lambda: job)
    monkeypatch.setattr(windows, "_program", lambda argv, _cwd: list(argv))
    monkeypatch.setattr(windows.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(RuntimeError, match="assign boom"):
        asyncio.run(windows.launch(["echo", "hi"]))

    assert job.closed is True
    assert proc.killed is True
    if transport is not None:
        assert transport.called is True


def test_mcp_event_task_exception_logged():
    from loguru import logger

    from raven.agent.loop.mcp_glue import McpGlueMixin

    messages = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")

    async def boom(method, params):
        raise RuntimeError("sink broke")

    async def run():
        host = McpGlueMixin.__new__(McpGlueMixin)
        host._mcp_event_sink = boom
        host._mcp_event_tasks = set()
        host._emit_mcp_event("mcp.status", {})
        assert len(host._mcp_event_tasks) == 1
        await asyncio.sleep(0.05)
        assert not host._mcp_event_tasks

    try:
        asyncio.run(run())
    finally:
        logger.remove(sink_id)
    assert any("sink broke" in m for m in messages)


def test_read_stdout_survives_dispatch_error():
    from raven.acp_client.client import AcpClient

    class Endpoint:
        returncode = 0

        def ended(self):
            return "gone"

        def stderr_tail(self, n=0):
            return ""

        def __init__(self):
            self.lines = [b"not json\n", b'{"jsonrpc":"2.0","method":"a"}\n', b'{"jsonrpc":"2.0","method":"b"}\n', b"",
            ]

        async def readline(self):
            return self.lines.pop(0)

    seen = []

    async def dispatch(frame):
        seen.append(frame["method"])
        if frame["method"] == "a":
            raise ValueError("bad frame")

    async def settle():
        pass

    client = AcpClient.__new__(AcpClient)
    client._endpoint = Endpoint()
    client._journal = None
    client._closed = False
    client._answer_tasks = set()
    client._settle_exit = settle
    client.name = "t"
    client._dispatch = dispatch
    client._pending = {}
    client._fail_pending = lambda exc: None
    client._ended_error = lambda: RuntimeError("ended")
    client._stderr_task = None
    client._last_frame_at = 0.0
    asyncio.run(client._read_stdout())
    assert seen == ["a", "b"]


def test_server_log_rotates(tmp_path, monkeypatch):
    from raven_everos import server

    log = tmp_path / "everos-server.log"
    log.write_bytes(b"x" * 100)
    server._rotate_server_log(log, max_bytes=50)
    assert not log.exists() and (tmp_path / "everos-server.log.1").exists()

    log.write_bytes(b"x" * 10)
    server._rotate_server_log(log, max_bytes=50)
    assert log.exists()

    def deny(*a, **k):
        raise PermissionError("held")

    log.write_bytes(b"x" * 100)
    monkeypatch.setattr(server.os, "replace", deny)
    server._rotate_server_log(log, max_bytes=50)  # no raise
    assert log.exists()


def test_background_prune(tmp_path, monkeypatch):
    from raven.agent.tools import background_exec as bg

    monkeypatch.setattr(bg, "_root", lambda: tmp_path)
    old = time.time() - 30 * 24 * 3600
    stale = tmp_path / "bg-1-1-1.log"
    live = tmp_path / "bg-2-2-2.log"
    (tmp_path / "bg-2-2-2.json").write_text("{}")
    fresh = tmp_path / "bg-3-3-3.log"
    for f in (stale, live, fresh):
        f.write_text("x")
    for f in (stale, live):
        os.utime(f, (old, old))
    bg._prune_old_logs()
    assert not stale.exists() and live.exists() and fresh.exists()
