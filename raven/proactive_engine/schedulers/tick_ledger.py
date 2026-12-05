"""Lane-local claims for autonomous schedule ticks, keyed by UTC milliseconds."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic, time
from typing import Literal
from uuid import uuid4

from raven.home import get_lane_dir
from raven.utils.pid import pid_alive

TickStatus = Literal["CLAIMED", "SUCCEEDED", "FAILED", "INCOMPLETE_CRASH", "MISSED_HIBERNATION"]

_gate = RLock()
_paused = False
_epoch = 0


def autonomous_schedules_enabled() -> bool:
    """Allow production timers only in live mode; sandbox requires isolated sinks."""
    return not _paused and os.environ.get("RAVEN_SCHEDULE_MODE", "live").strip().lower() == "live"


def pause_claims() -> None:
    """Stop this process taking new autonomous claims; in-flight ticks can finish."""
    global _paused
    with _gate:
        _paused = True


def resume_claims(*, epoch: int) -> None:
    """Resume after acquiring lane ownership. Schedule mode still applies."""
    global _epoch, _paused
    with _gate:
        if epoch < _epoch:
            raise ValueError("Cannot resume schedule claims at an older epoch")
        _epoch = epoch
        _paused = False


def reset_for_tests() -> None:
    """Reset process-wide claim gate state for isolated unit tests."""
    global _epoch, _paused
    with _gate:
        _epoch = 0
        _paused = False


@dataclass(frozen=True)
class TickClaim:
    schedule_id: str
    nominal_tick_utc: int
    idempotency_token: str


class TickLedger:
    """Commit claims before dispatch and never replay an existing tick."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else get_lane_dir() / "cron" / "ticks.sqlite3"
        self._initialized = False

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.execute("PRAGMA busy_timeout=5000")
            if not self._initialized:
                if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                        raise RuntimeError("Cannot enable WAL on the Tick Ledger")
                db.execute("""
                    CREATE TABLE IF NOT EXISTS ticks (
                        schedule_id TEXT NOT NULL,
                        nominal_tick_utc INTEGER NOT NULL,
                        claimed_epoch INTEGER NOT NULL,
                        claimed_by_pid INTEGER NOT NULL,
                        idempotency_token TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (status IN (
                            'CLAIMED', 'SUCCEEDED', 'FAILED', 'INCOMPLETE_CRASH', 'MISSED_HIBERNATION'
                        )),
                        completed_at INTEGER,
                        PRIMARY KEY (schedule_id, nominal_tick_utc)
                    ) WITHOUT ROWID
                    """)
                db.execute("CREATE INDEX IF NOT EXISTS pending_ticks ON ticks (claimed_by_pid) WHERE status='CLAIMED'")
                self._initialized = True
            with db:
                yield db

    def claim(self, schedule_id: str, nominal_tick_utc: int, *, epoch: int | None = None) -> TickClaim | TickStatus | None:
        """Return a new claim, the existing status, or None if claiming is gated."""
        with _gate:
            if not autonomous_schedules_enabled() or (epoch is not None and epoch != _epoch):
                return None
            token = uuid4().hex
            with self._transaction() as db:
                inserted = db.execute(
                    "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, 'CLAIMED', NULL) ON CONFLICT DO NOTHING",
                    (schedule_id, nominal_tick_utc, _epoch, os.getpid(), token),
                ).rowcount
                if not inserted:
                    return db.execute(
                        "SELECT status FROM ticks WHERE schedule_id=? AND nominal_tick_utc=?",
                        (schedule_id, nominal_tick_utc),
                    ).fetchone()[0]
            return TickClaim(schedule_id, nominal_tick_utc, token)

    def finish(self, claim: TickClaim, status: Literal["SUCCEEDED", "FAILED", "INCOMPLETE_CRASH"]) -> bool:
        """Finish only this claim, even after pause or promotion."""
        if status not in ("SUCCEEDED", "FAILED", "INCOMPLETE_CRASH"):
            raise ValueError(f"Invalid terminal claim status: {status}")
        with self._transaction() as db:
            return bool(db.execute(
                "UPDATE ticks SET status=?, completed_at=? WHERE schedule_id=? AND nominal_tick_utc=?"
                " AND idempotency_token=? AND status='CLAIMED'",
                (status, utc_now_ms(), claim.schedule_id, claim.nominal_tick_utc, claim.idempotency_token),
            ).rowcount)

    def recover_crashed(self) -> int:
        """Close abandoned claims on startup without disturbing a draining live peer."""
        with self._transaction() as db:
            owners = db.execute("SELECT DISTINCT claimed_by_pid FROM ticks WHERE status='CLAIMED'").fetchall()
            return sum(
                db.execute(
                    "UPDATE ticks SET status='INCOMPLETE_CRASH', completed_at=?"
                    " WHERE claimed_by_pid=? AND status='CLAIMED'",
                    (utc_now_ms(), pid),
                ).rowcount
                for (pid,) in owners
                if not pid_alive(pid)
            )

    def mark_missed(self, schedule_id: str, ticks: Iterable[int]) -> int:
        """Record expired ticks without overwriting a peer's claim or result."""
        with _gate:
            if not autonomous_schedules_enabled():
                return 0
            with self._transaction() as db:
                return db.executemany(
                    "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, 'MISSED_HIBERNATION', ?) ON CONFLICT DO NOTHING",
                    ((schedule_id, tick, _epoch, os.getpid(), uuid4().hex, utc_now_ms()) for tick in ticks),
                ).rowcount

    async def run(self, schedule_id: str, tick: int, dispatch: Callable[[], Awaitable[object]]) -> bool:
        """Claim and run a periodic callback; return False when gated or deduplicated."""
        claim = self.claim(schedule_id, tick)
        if not isinstance(claim, TickClaim):
            return False
        try:
            await dispatch()
        except Exception:
            self.finish(claim, "FAILED")
            raise
        except BaseException:
            self.finish(claim, "INCOMPLETE_CRASH")
            raise
        self.finish(claim, "SUCCEEDED")
        return True


def utc_now_ms() -> int:
    return int(time() * 1000)


class WakeGap:
    """Detect a forward UTC jump relative to monotonic time between samples."""

    def __init__(self) -> None:
        self._last: tuple[int, float] | None = None

    def sample(self, utc_ms: int, monotonic_s: float | None = None) -> bool:
        current = utc_ms, monotonic() if monotonic_s is None else monotonic_s
        previous, self._last = self._last, current
        return previous is not None and utc_ms - previous[0] - (current[1] - previous[1]) * 1000 > 5_000


def periodic_tick(
    utc_ms: int, interval_s: float, woke: bool, *, wake_policy: Literal["skip", "coalesce"] = "coalesce"
) -> int | None:
    """Use the current UTC interval only; never replay elapsed intervals."""
    if woke and wake_policy == "skip":
        return None
    interval_ms = max(1, int(interval_s * 1000))
    return utc_ms - utc_ms % interval_ms
