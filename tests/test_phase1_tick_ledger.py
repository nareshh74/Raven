"""Verify Phase 1 schedule claims, wake handling, and autonomous gating."""

from __future__ import annotations

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from raven.config.paths import get_cron_dir
from raven.proactive_engine.schedulers import tick_ledger
from raven.proactive_engine.schedulers.cron.service import CronService
from raven.proactive_engine.schedulers.cron.types import CronSchedule
from raven.proactive_engine.schedulers.heartbeat.service import HeartbeatService
from raven.proactive_engine.sentinel.executor.runner import SentinelRunner


@pytest.fixture(autouse=True)
def lane(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    monkeypatch.delenv("RAVEN_SCHEDULE_MODE", raising=False)
    monkeypatch.setattr(tick_ledger, "_epoch", 0)
    monkeypatch.setattr(tick_ledger, "_paused", False)


def test_cutover_deduplicates_and_fences_old_epoch(tmp_path):
    old = tick_ledger.TickLedger()
    new = tick_ledger.TickLedger()
    assert old.path.is_relative_to(tmp_path / "lane")
    claim = old.claim("cron:reminder", 123, epoch=0)
    assert isinstance(claim, tick_ledger.TickClaim)
    tick_ledger.pause_claims()
    assert old.claim("cron:reminder", 124, epoch=0) is None
    tick_ledger.resume_claims(epoch=1)
    assert new.claim("cron:reminder", 123, epoch=1) == "CLAIMED"
    assert old.claim("cron:reminder", 124, epoch=0) is None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda ledger: ledger.claim("cron:reminder", 124, epoch=1), (old, new)))
    assert sum(isinstance(result, tick_ledger.TickClaim) for result in results) == 1
    assert old.finish(claim, "SUCCEEDED")
    with closing(sqlite3.connect(old.path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute("SELECT nominal_tick_utc, claimed_epoch, status FROM ticks ORDER BY 1").fetchall() == [
            (123, 0, "SUCCEEDED"), (124, 1, "CLAIMED"),
        ]


def test_crash_recovery_never_reclaims_a_tick(monkeypatch):
    crashed = tick_ledger.TickLedger()
    claim = crashed.claim("cron:reminder", 123, epoch=0)
    assert isinstance(claim, tick_ledger.TickClaim)
    fresh = tick_ledger.TickLedger()
    assert fresh.recover_crashed() == 0
    monkeypatch.setattr(tick_ledger, "pid_alive", lambda _pid: False)
    assert fresh.recover_crashed() == 1
    tick_ledger.resume_claims(epoch=1)
    assert fresh.claim("cron:reminder", 123, epoch=1) == "INCOMPLETE_CRASH"
    assert not crashed.finish(claim, "SUCCEEDED")


async def test_cron_catches_tick_due_during_cutover(tmp_path, monkeypatch):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "blue"))
    path = get_cron_dir() / "jobs.json"
    old_dispatch = AsyncMock()
    old = CronService(path, old_dispatch, now_fn=lambda: now)
    old.add_job("reminder", CronSchedule(kind="at", at_ms=int(now.timestamp() * 1000) + 1000), "reminder")
    tick_ledger.pause_claims()
    now += timedelta(seconds=2)
    await old._process_due()
    old_dispatch.assert_not_awaited()

    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "green"))
    assert get_cron_dir() / "jobs.json" == path
    tick_ledger.resume_claims(epoch=1)
    new_dispatch = AsyncMock()
    new = CronService(path, new_dispatch, now_fn=lambda: now)
    new._recompute_next_runs(preserve_due=True)
    await new._process_due()
    await new._process_due()
    new_dispatch.assert_awaited_once()


async def test_cron_wake_records_expired_ticks_and_runs_once(tmp_path, monkeypatch):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = [0.0]
    monkeypatch.setattr(tick_ledger, "monotonic", lambda: clock[0])
    dispatch = AsyncMock()
    cron = CronService(tmp_path / "jobs.json", dispatch, now_fn=lambda: now)
    expired = cron.add_job("expired", CronSchedule(kind="at", at_ms=int(now.timestamp() * 1000) + 1000), "expired")
    recent = cron.add_job("recent", CronSchedule(kind="every", every_ms=60_000), "recent")
    await cron._process_due()
    now += timedelta(hours=2)
    clock[0] += 1
    await cron._process_due()
    await cron._process_due()
    assert [call.args[0].id for call in dispatch.await_args_list] == [recent.id]
    with closing(sqlite3.connect(tick_ledger.TickLedger().path)) as db:
        rows = db.execute("SELECT schedule_id, status FROM ticks").fetchall()
    assert (f"cron:{expired.id}", "MISSED_HIBERNATION") in rows
    assert (f"cron:{recent.id}", "MISSED_HIBERNATION") in rows
    assert rows.count((f"cron:{recent.id}", "SUCCEEDED")) == 1


async def test_periodic_wake_coalesces_or_skips():
    clock = tick_ledger.WakeGap()
    clock.sample(1_000_000, 10)
    jumped = clock.sample(4_600_000, 11)
    assert jumped
    nominal = tick_ledger.periodic_tick(4_600_000, 60, jumped, wake_policy="coalesce")
    assert nominal == 4_560_000
    assert tick_ledger.periodic_tick(4_600_000, 60, jumped, wake_policy="skip") is None
    assert not clock.sample(4_660_000, 71)
    dispatch = AsyncMock()
    assert await tick_ledger.TickLedger().run("heartbeat", nominal, dispatch)
    assert not await tick_ledger.TickLedger().run("heartbeat", nominal, dispatch)
    dispatch.assert_awaited_once()


@pytest.mark.parametrize("mode", ["manual-only", "sandbox", "invalid"])
async def test_modes_gate_all_autonomous_loops_without_claiming(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("RAVEN_SCHEDULE_MODE", mode)
    assert not tick_ledger.autonomous_schedules_enabled()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "agents/raven-oncall/plugins/oncall-flow"))
    from oncall_flow.watcher import OpsEventWatcher

    dispatch = AsyncMock()
    cron = CronService(tmp_path / "jobs.json", dispatch)
    job = cron.add_job("test", CronSchedule(kind="every", every_ms=1000), "test")
    cron._now_fn = lambda: datetime.now(timezone.utc) + timedelta(seconds=2)
    await cron.start()
    await cron._process_due()
    dispatch.assert_not_awaited()
    assert await cron.run_job(job.id)
    dispatch.assert_awaited_once()

    heartbeat = HeartbeatService(tmp_path, None, "test")
    sentinel = object.__new__(SentinelRunner)
    sentinel.enabled = True
    sentinel._running = False
    watcher = OpsEventWatcher(None, poll_interval=0.01)
    watcher_dispatch = AsyncMock()
    watcher.tick = watcher_dispatch
    await heartbeat.start()
    await sentinel.start()
    scheduler = SimpleNamespace(wake_scheduler=object())
    await watcher.start(scheduler)
    # Watcher loop stays alive idling so promote can wake it; it must never claim.
    assert not cron._running and not heartbeat._running and not sentinel._running
    assert watcher.running
    await asyncio.sleep(0.05)
    assert not tick_ledger.TickLedger().path.exists()
    await watcher.stop()
    watcher_dispatch.assert_not_awaited()


def test_unset_schedule_mode_is_live():
    assert tick_ledger.autonomous_schedules_enabled()
