"""Warn and dump stacks to a dedicated log without relying on the event loop.

The loop ticks every 0.5s; a daemon polls every 1s, warns after 5s and dumps
all threads after 15s, at most once per 60s across stalls.
"""

from __future__ import annotations

import asyncio
import faulthandler
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

class LoopWatchdog:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        path: Path,
        *,
        interval: float = 0.5,
        poll_interval: float = 1.0,
        warn_threshold: float = 5.0,
        threshold: float = 15.0,
        dump_interval: float = 60.0,
    ):
        for value in (interval, poll_interval, warn_threshold, threshold, dump_interval):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("watchdog intervals and thresholds must be finite and positive")
        self._loop = loop
        self._path = path
        self._interval = interval
        self._poll_interval = poll_interval
        self._warn_threshold = warn_threshold
        self._threshold = threshold
        self._dump_interval = dump_interval
        self._last_tick = time.monotonic()
        self._stopped = threading.Event()
        self._handle: asyncio.TimerHandle | None = None
        self._thread = threading.Thread(target=self._watch, name="gateway-loop-watchdog", daemon=True)

    def start(self) -> None:
        if self._stopped.is_set() or self._thread.ident is not None:
            return
        try:
            self._tick()
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    def _tick(self) -> None:
        if self._stopped.is_set():
            return
        self._last_tick = time.monotonic()
        self._handle = self._loop.call_later(self._interval, self._tick)

    def _watch(self) -> None:
        warned_tick = None
        last_dump = float("-inf")
        while not self._stopped.wait(self._poll_interval):
            tick = self._last_tick
            now = time.monotonic()
            lag = now - tick
            warn = lag > self._warn_threshold and tick != warned_tick
            dump = lag > self._threshold and now - last_dump >= self._dump_interval
            if not warn and not dump:
                continue
            if warn:
                warned_tick = tick
            if dump:
                last_dump = now
            try:
                # The stalled loop may hold a logging-handler lock.
                # Only this thread owns the file: stop() never closes an FD
                # that faulthandler might still be writing on Windows.
                with self._path.open("a", encoding="utf-8") as output:
                    timestamp = datetime.now(timezone.utc).isoformat()
                    if warn:
                        output.write(f"\n{timestamp} WARNING gateway event loop heartbeat delayed for {lag:.1f}s\n")
                    if dump:
                        output.write(f"\n{timestamp} gateway event loop stalled for {lag:.1f}s\n")
                    output.flush()
                    if dump:
                        faulthandler.dump_traceback(file=output, all_threads=True)
            except OSError:
                continue

    def stop(self) -> None:
        self._stopped.set()
        if self._handle is not None:
            self._handle.cancel()
        if self._thread.ident is not None:
            self._thread.join(timeout=1.0)
