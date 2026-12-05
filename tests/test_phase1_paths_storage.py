"""Phase 1: slot/lane path split (SG-1, SG-6) and storage concurrency (SG-8)."""

from __future__ import annotations

import multiprocessing as mp
import sqlite3
from pathlib import Path

import pytest

from raven.agent.task_board import files
from raven.home import get_lane_dir, get_slot_dir


def test_lane_defaults_to_slot(monkeypatch, tmp_path):
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.delenv("RAVEN_LANE_DIR", raising=False)
    assert get_slot_dir() == tmp_path / "slot"
    assert get_lane_dir() == get_slot_dir()


def test_lane_dir_override_and_lock_path(monkeypatch, tmp_path):
    from raven.gateway.lock import LOCK_FILENAME, _lock_path

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    assert get_lane_dir() == tmp_path / "lane"
    assert _lock_path() == tmp_path / "lane" / LOCK_FILENAME


def test_state_roots_fence_slot_and_lane(monkeypatch, tmp_path):
    from raven.rpc.files import _raven_state_roots

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    roots = _raven_state_roots()
    assert (tmp_path / "slot").resolve() in roots
    assert (tmp_path / "lane").resolve() in roots


def test_no_hardcoded_home_raven():
    root = Path(__file__).resolve().parents[1] / "raven"
    for rel in (
        "knowledge/_embedding.py",
        "routing/cache.py",
        "routing/knn_router.py",
        "browser/driver.py",
        "skill_hub/client.py",
    ):
        assert 'Path.home() / ".raven"' not in (root / rel).read_text(encoding="utf-8"), rel


def test_replace_retries_permission_error(monkeypatch, tmp_path):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("x")
    real, calls = files.os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(32, "in use")
        return real(a, b)

    monkeypatch.setattr(files.os, "replace", flaky)
    monkeypatch.setattr(files, "PAUSE_S", 0)
    files.replace(src, dst)
    assert dst.read_text() == "x" and len(calls) == 3


def test_clear_vectors_sets_wal(tmp_path):
    from raven.agent.task_board.store import _clear_vectors

    db = tmp_path / "e.db"
    sqlite3.connect(db).close()
    _clear_vectors(db)
    assert sqlite3.connect(db).execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def _writer(db: str, tag: int, n: int, q) -> None:
    try:
        c = sqlite3.connect(db, timeout=5.0)
        c.execute("PRAGMA busy_timeout=5000")
        c.execute("PRAGMA journal_mode=WAL")
        for i in range(n):
            c.execute("INSERT INTO t VALUES (?, ?)", (tag, i))
            c.commit()
        q.put(None)
    except Exception as exc:  # noqa: BLE001
        q.put(repr(exc))


def test_dual_process_wal_no_busy(tmp_path):
    db = str(tmp_path / "w.db")
    c = sqlite3.connect(db)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE t (a INT, b INT)")
    c.commit()
    c.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_writer, args=(db, t, 200, q)) for t in (1, 2)]
    for p in ps:
        p.start()
    results = [q.get(timeout=60) for _ in ps]
    for p in ps:
        p.join(30)
    assert results == [None, None]
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM t").fetchone()[0] == 400


def test_skillpack_dir_follows_lane(monkeypatch, tmp_path):
    from raven.home import get_skillpack_dir

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.delenv("RAVEN_LANE_DIR", raising=False)
    assert get_skillpack_dir() == tmp_path / "slot" / "skillpack"
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    assert get_skillpack_dir() == tmp_path / "lane" / "skillpack"
