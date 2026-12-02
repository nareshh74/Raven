"""Exercise the gateway's out-of-loop stall detector."""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from raven.gateway import watchdog as mod
from raven.gateway.watchdog import LoopWatchdog


def test_watchdog_dumps_during_loop_stall_and_stops(tmp_path):
    path = tmp_path / "gateway-hangs.log"
    observed_while_blocked = threading.Event()
    done = threading.Event()

    def observer():
        while not done.wait(0.01):
            if path.exists() and "gateway event loop stalled" in path.read_text(encoding="utf-8"):
                observed_while_blocked.set()
                return

    async def run():
        watchdog = LoopWatchdog(
            asyncio.get_running_loop(),
            path,
            interval=0.01,
            poll_interval=0.01,
            warn_threshold=0.02,
            threshold=0.05,
        )
        watchdog.start()
        observer_thread = threading.Thread(target=observer, daemon=True)
        observer_thread.start()
        handler = logging.StreamHandler()
        logger = logging.getLogger("raven.gateway.watchdog")
        logger.addHandler(handler)
        handler.acquire()
        try:
            time.sleep(0.4)
            assert observed_while_blocked.is_set()
            text = path.read_text(encoding="utf-8")
            assert "gateway event loop stalled" in text
            assert "test_gateway_watchdog.py" in text
            assert text.count("gateway event loop stalled") == 1
            await asyncio.sleep(0.05)
        finally:
            handler.release()
            logger.removeHandler(handler)
            watchdog.stop()
            done.set()
            observer_thread.join(timeout=1)
        before = path.read_text(encoding="utf-8")
        time.sleep(0.15)
        assert path.read_text(encoding="utf-8") == before
        assert not watchdog._thread.is_alive()

    asyncio.run(run())


def test_healthy_loop_does_not_dump(tmp_path):
    path = tmp_path / "gateway-hangs.log"

    async def run():
        watchdog = LoopWatchdog(
            asyncio.get_running_loop(), path, interval=0.01, poll_interval=0.01, threshold=0.2
        )
        watchdog.start()
        try:
            await asyncio.sleep(0.3)
        finally:
            watchdog.stop()
        assert not path.exists()
        assert not watchdog._thread.is_alive()

    asyncio.run(run())


def test_warning_dump_thresholds_rate_limit_and_file_ownership(tmp_path, monkeypatch):
    detector = LoopWatchdog(Mock(), tmp_path / "gateway-hangs.log")
    detector._last_tick = 0.0
    detector._stopped = Mock()
    detector._stopped.wait.side_effect = [False] * 6 + [True]
    clock = iter((5.0, 5.1, 15.0, 15.1, 74.9, 75.2))
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    outputs = []

    def dump(*, file, all_threads):
        assert all_threads
        assert not file.closed
        outputs.append(file)

    monkeypatch.setattr(mod.faulthandler, "dump_traceback", dump)
    detector._watch()
    assert len(outputs) == 2
    assert all(output.closed for output in outputs)
    text = detector._path.read_text(encoding="utf-8")
    assert text.count("WARNING") == 1
    assert "5.1s" in text


def test_start_failure_cancels_heartbeat_and_stop_is_idempotent(tmp_path, monkeypatch):
    loop = Mock()
    detector = LoopWatchdog(loop, tmp_path / "gateway-hangs.log")
    monkeypatch.setattr(detector._thread, "start", Mock(side_effect=RuntimeError("cannot start")))
    with pytest.raises(RuntimeError, match="cannot start"):
        detector.start()
    assert detector._stopped.is_set()
    loop.call_later.return_value.cancel.assert_called_once()
    detector.stop()
    assert not detector._thread.is_alive()


def test_dump_error_closes_file_and_keeps_polling(tmp_path, monkeypatch):
    detector = LoopWatchdog(Mock(), tmp_path / "gateway-hangs.log")
    detector._last_tick = 0.0
    detector._stopped = Mock()
    detector._stopped.wait.side_effect = [False, False, True]
    clock = iter((16.0, 76.0))
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    outputs = []

    def dump(*, file, all_threads):
        outputs.append(file)
        raise OSError("dump failed")

    monkeypatch.setattr(mod.faulthandler, "dump_traceback", dump)
    detector._watch()
    assert len(outputs) == 2
    assert all(output.closed for output in outputs)
