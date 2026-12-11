"""Lease-ordered gateway drain, standby, promotion, and persisted work inventory."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import signal
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import IO, Any
from uuid import uuid4

from loguru import logger

from raven.gateway import lock
from raven.proactive_engine.schedulers import tick_ledger

_TERMINAL = frozenset(
    {"completed", "succeeded", "failed", "cancelled", "canceled", "skipped", "not_executed", "carried", "done", "closed"}
)


def _state_files(roots: Iterable[Path], *, wal: bool = False) -> Iterable[Path]:
    seen: set[Path] = set()
    for root in roots:
        root = root.resolve()
        if not root.exists():
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if d not in {".git", ".venv", "node_modules"}]
            for name in files:
                path = Path(directory) / name
                if path in seen or path.is_symlink():
                    continue
                parts = path.relative_to(root).parts
                wanted = name.endswith("-wal") if wal else (
                    name == "nodes.json"
                    or name == "watch_work.json"
                    or name.endswith(".json") and (
                        "watch_work" in parts or "watch-work" in parts
                        or "remote_runs" in parts
                        or ("machines" in parts and path.parent.name == "runs")
                    )
                )
                if wanted:
                    seen.add(path)
                    yield path


def _active(row: Any) -> bool:
    if not isinstance(row, dict):
        raise ValueError("Persisted work entry must be an object")
    return str(row.get("status", row.get("state", "running"))).lower() not in _TERMINAL


def persisted_work(roots: Iterable[Path]) -> dict[str, int]:
    """Count unfinished durable work without claiming, creating, or repairing records."""
    counts = {"watch_work": 0, "remote_runs": 0, "dag_store": 0}
    for path in _state_files(roots):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue  # An owner completed the work between the listing and the read.
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot inspect persisted work at {path}: {exc}") from exc
        if path.name == "nodes.json":
            if not isinstance(data, dict) or not isinstance(data.get("nodes"), dict):
                raise ValueError(f"Invalid node registry: {path}")
            counts["dag_store"] += sum(_active(row) for row in data["nodes"].values())
        elif "remote_runs" in path.parts or path.parent.name == "runs":
            counts["remote_runs"] += int(_active(data))
        else:
            if isinstance(data, dict):
                for key in ("watches", "work", "runs", "items"):
                    if key in data:
                        data = data[key]
                        break
            rows = data.values() if isinstance(data, dict) and "status" not in data and "state" not in data else (
                data if isinstance(data, list) else [data]
            )
            counts["watch_work"] += sum(_active(row) for row in rows)
    return counts


def checkpoint_wals(roots: Iterable[Path]) -> None:
    """Checkpoint open lane WALs; refuse handoff if a writer or reader prevents it."""
    for wal in _state_files(roots, wal=True):
        database = Path(str(wal)[:-4])
        if not database.exists():
            continue
        connection = sqlite3.connect(database.as_uri() + "?mode=rw", uri=True, timeout=5.0)
        try:
            busy, _, _ = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if busy:
                raise RuntimeError(f"SQLite WAL is still busy: {database}")
        finally:
            connection.close()


def set_gateway_role(role: str) -> None:
    """Publish the role to the scheduler (env) and flip the config write gate."""
    from raven.config.readonly import set_config_readonly

    os.environ["RAVEN_GATEWAY_ROLE"] = role
    os.environ.pop("RAVEN_ADMISSION_SEALED", None)
    set_config_readonly(None if role == "active" else True)


def seal_admission() -> None:
    """Scheduler admission stays closed (role "promoting") while the config gate is already writable."""
    from raven.config.readonly import set_config_readonly

    os.environ["RAVEN_GATEWAY_ROLE"] = "active"  # channel ingress may start; the scheduler may not admit
    os.environ["RAVEN_ADMISSION_SEALED"] = "1"
    set_config_readonly(None)


def _stop_threadsafe(loop: asyncio.AbstractEventLoop, stop: Callable[[], None]) -> None:
    try:
        loop.call_soon_threadsafe(stop)
    except RuntimeError:  # loop already closed: shutdown is under way
        pass


def install_shutdown_signals(loop: asyncio.AbstractEventLoop, stop: Callable[[], None]) -> Callable[[], None]:
    """Route SIGTERM and Windows CTRL_BREAK through the normal graceful shutdown."""
    previous: dict[int, Any] = {}
    loop_handlers: set[int] = set()
    for number in (signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
        if number is None:
            continue
        previous[number] = signal.getsignal(number)
        try:
            loop.add_signal_handler(number, stop)
            loop_handlers.add(number)
        except (NotImplementedError, RuntimeError, ValueError):
            signal.signal(number, lambda _number, _frame: _stop_threadsafe(loop, stop))

    def restore() -> None:
        for number, handler in previous.items():
            if number in loop_handlers:
                try:
                    loop.remove_signal_handler(number)
                except RuntimeError:  # closed loop
                    pass
            signal.signal(number, handler)

    return restore


class GatewayLifecycle:
    """Keep admission and claims sealed until a quiescent owner has released its lease."""

    def __init__(
        self, *, role: str, handle: IO[str] | None,
        snapshot: Callable[[], dict[str, int]], roots: Callable[[], Iterable[Path]],
        quiesce: Callable[[float], Awaitable[bool]], activate: Callable[[], Awaitable[None]],
        checkpoint: Callable[[], None] | None = None,
        detach: Callable[[], Awaitable[None]] | None = None,
        deactivate: Callable[[], Awaitable[None]] | None = None,
        release_ingress: Callable[[], Awaitable[None]] | None = None,
        drain: Callable[[], Awaitable[None]] | None = None,
        on_active: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if role not in {"active", "standby"} or (role == "active") != (handle is not None):
            raise ValueError("Only an active gateway may hold the lane lock")
        self.role = role
        self.initialized = False
        self.handle = handle
        self.activation_token = uuid4().hex if handle is not None else ""
        self.epoch = lock._read_payload(lock._lock_path()).epoch if handle is not None else 0
        self._snapshot, self._roots = snapshot, roots
        self._quiesce, self._activate = quiesce, activate
        self._checkpoint = checkpoint
        self._detach = detach
        self._deactivate = deactivate
        self._on_active = on_active
        self._drain = drain
        self._release_ingress = release_ingress
        self._transition = asyncio.Lock()
        if role == "standby":
            tick_ledger.pause_claims()
        else:
            tick_ledger.resume_claims(epoch=self.epoch)

    async def drain_status(self) -> dict[str, Any]:
        inventory = await asyncio.to_thread(persisted_work, tuple(self._roots()))
        snapshot = self._snapshot()
        return {
            "role": self.role, "epoch": self.epoch, **snapshot, **inventory,
            "drained": not any(snapshot.values()),
            "holds_lock": self.handle is not None,
        }

    async def demote(self, *, grace: float = 30.0) -> dict[str, Any]:
        from raven.acp_client.remote import leave_agents_running

        async with self._transition:
            if self.role == "standby":
                return {"ok": True, **await self.drain_status()}
            tick_ledger.pause_claims()
            self.role = "draining"
            set_gateway_role("draining")
            if self._deactivate is not None:
                deadline = asyncio.get_running_loop().time() + grace
                try:
                    takes_deadline = "deadline" in inspect.signature(self._deactivate).parameters
                except (TypeError, ValueError):
                    takes_deadline = False
                try:
                    if takes_deadline:
                        await self._deactivate(deadline=deadline)
                    else:
                        await self._deactivate()
                except TimeoutError:
                    return {"ok": False, "reason": "busy", **await self.drain_status()}
            leave_agents_running()
            if self._detach is not None:
                try:
                    await self._detach()
                except TimeoutError:
                    return {"ok": False, "reason": "busy", **await self.drain_status()}
            if not await self._quiesce(max(30.0, grace)):
                return {"ok": False, "reason": "busy", **await self.drain_status()}
            # Turns are quiescent: only now revoke write fencing, then drain marker I/O before the lock goes.
            self.activation_token = ""
            if self._drain is not None:
                try:
                    await self._drain()
                except TimeoutError:
                    return {"ok": False, "reason": "busy", **await self.drain_status()}
            # Inventory must be readable before handing its responsibility to a successor.
            await self.drain_status()
            if self._checkpoint is None:
                await asyncio.to_thread(checkpoint_wals, tuple(self._roots()))
            else:
                await asyncio.to_thread(self._checkpoint)
            if self._release_ingress is not None:
                await self._release_ingress()
            set_gateway_role("standby")
            self.role = "standby"
            self.close()
            return {"ok": True, **await self.drain_status()}

    async def promote(self, *, epoch: int | None = None) -> dict[str, Any]:
        from raven.acp_client.remote import staying

        async with self._transition:
            if self.role == "active":
                if epoch is not None and epoch != self.epoch:
                    raise ValueError(f"Gateway already owns epoch {self.epoch}")
                return {"ok": True, **await self.drain_status()}
            if self.handle is not None:
                if self.role != "draining":
                    raise RuntimeError("Gateway is still draining; demote must finish before promotion")
                # A refused/interrupted demote still owns the lock: resume ingress + claims.
                if epoch is not None and epoch != self.epoch:
                    raise ValueError(f"Gateway still owns epoch {self.epoch}")
                seal_admission()
                staying()
                tick_ledger.resume_claims(epoch=self.epoch)
                # A refused demote never revoked the token, so a turn that outlived it keeps its fence.
                prev_token = self.activation_token
                self.activation_token = prev_token or uuid4().hex
                try:
                    await self._activate()
                except BaseException:
                    # The lock is still held: a surviving turn's fence stays valid.
                    self.activation_token = prev_token
                    tick_ledger.pause_claims()
                    set_gateway_role("draining")
                    raise
                set_gateway_role("active")  # admission opens only after the store is attached
                self.role = "active"
                if self._on_active is not None:
                    await self._on_active()
                return {"ok": True, **await self.drain_status()}
            handle = await asyncio.to_thread(lock.acquire, now=time.time(), epoch=epoch)
            self.handle = handle
            self.epoch = lock._read_payload(lock._lock_path()).epoch
            try:
                self.role = "promoting"
                seal_admission()
                staying()
                tick_ledger.resume_claims(epoch=self.epoch)  # before activate: start() checks the gate
                self.activation_token = uuid4().hex
                await self._activate()
            except BaseException:
                # Stop admission and quiesce turns already admitted before their fence is revoked.
                try:
                    if self._deactivate is not None:
                        await self._deactivate()
                    quiet = await self._quiesce(30.0)
                except BaseException:
                    quiet = False
                if quiet:
                    self.activation_token = ""
                tick_ledger.pause_claims()
                set_gateway_role("standby")
                logger.exception("Gateway promotion failed; retaining the lane lock until demote quiesces it")
                self.role = "draining"
                raise
            set_gateway_role("active")  # admission opens only after the store is attached
            self.role = "active"
            if self._on_active is not None:
                await self._on_active()
            return {"ok": True, **await self.drain_status()}

    def close(self) -> None:
        self.activation_token = ""
        if self.handle is not None:
            self.handle.close()
            self.handle = None
