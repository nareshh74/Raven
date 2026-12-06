"""Host-wide credential ownership and durable lane-local Telegram cursors."""

from __future__ import annotations

import errno
import hashlib
import json
import threading
import os
from pathlib import Path
from typing import BinaryIO

import portalocker

from raven.utils.atomic_io import atomic_read_text, atomic_replace, atomic_update


def get_host_locks_dir() -> Path:
    """Resolve a host lock root independent of Raven slot and lane homes."""
    override = os.environ.get("RAVEN_HOST_LOCKS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        return (Path(local) if local else Path.home() / "AppData" / "Local") / "raven-ctl" / "locks"
    return Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".local" / "state") / "raven-ctl" / "locks"


def credential_fingerprint(channel: str, credential: str) -> str:
    if not channel or not credential:
        raise ValueError("A channel and credential are required for an exclusive lease")
    return hashlib.sha256(f"{channel}\0{credential}".encode()).hexdigest()


class CredentialLeaseUnavailable(RuntimeError):
    """Another process or handle owns this credential."""


class CredentialLease:
    """An OS-held, nonblocking lease; the lock file must never be unlinked."""

    def __init__(self, channel: str, credential: str) -> None:
        self.path = get_host_locks_dir() / f"{credential_fingerprint(channel, credential)}.lock"
        self._handle: BinaryIO | None = None

    def acquire(self) -> None:
        if self._handle is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            # portalocker: LockFileEx on Windows, flock on POSIX; held for the handle's lifetime.
            portalocker.lock(handle, portalocker.LOCK_EX | portalocker.LOCK_NB)
        except portalocker.exceptions.AlreadyLocked as exc:
            handle.close()
            raise CredentialLeaseUnavailable("Credential is already owned by another Raven slot") from exc
        except (OSError, portalocker.exceptions.LockException) as exc:
            handle.close()
            if isinstance(exc, OSError) and exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise CredentialLeaseUnavailable("Credential is already owned by another Raven slot") from exc
            raise
        self._handle = handle

    def release(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


_MAX_DONE = 1000


class TelegramOffsetStore:
    """Persist the next update ID, monotonically, scoped to a bot fingerprint."""

    def __init__(self, lane: Path, token: str) -> None:
        self.path = lane / "telegram_offset.json"
        self.fingerprint = credential_fingerprint("telegram", token)
        self._lock = threading.RLock()

    def _decode(self, raw: str | None) -> int | None:
        if raw is None:
            return None
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise ValueError("Invalid Telegram offset record")
        offset = record.get("offset")
        if offset is None and "done" in record:
            return None  # completions recorded before the first cursor checkpoint
        if type(offset) is not int or offset < 0:
            raise ValueError("Invalid Telegram update offset")
        return offset if record.get("fingerprint") == self.fingerprint else None

    def read(self) -> int | None:
        return self._decode(atomic_read_text(self.path))

    def write(self, offset: int) -> None:
        if type(offset) is not int or offset < 0:
            raise ValueError("Telegram update offset must be a nonnegative integer")

        def update(raw: str | None) -> tuple[str, None]:
            previous = self._decode(raw)
            new = max(previous if previous is not None else 0, offset)
            return json.dumps({
                "fingerprint": self.fingerprint,
                "offset": new,
                "done": self._prune_completed_ids(self._done(raw)),
            }), None

        with self._lock:  # a marker survives until its staged file is gone
            atomic_update(self.path, update)
            self._sync_parent()

    def _done(self, raw: str | None) -> list[int]:
        """Completed update IDs above the cursor (bounded); empty for a foreign bot."""
        if raw is None:
            return []
        record = json.loads(raw)
        if not isinstance(record, dict) or record.get("fingerprint") != self.fingerprint:
            return []
        return sorted(i for i in record.get("done", []) if type(i) is int and i >= 0)

    def completed(self) -> set[int]:
        return set(self._done(atomic_read_text(self.path)))

    def _prune_completed_ids(self, completed_ids: list[int], max_keep: int = 1000) -> list[int]:
        staged, other = [], []
        for update_id in sorted(set(completed_ids)):
            (staged if self.is_staged(update_id) else other).append(update_id)
        return sorted(staged + (other[-max_keep:] if max_keep > 0 else []))

    def complete(self, update_id: int) -> None:
        """Record one update's work as finished, then drop it from the replay inbox."""
        self.complete_many([update_id])

    def complete_many(self, update_ids) -> None:
        """Atomically record a batch (e.g. an album) as finished in ONE file write."""
        ids = list(update_ids)
        if not ids:
            return
        if any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Telegram update id must be a nonnegative integer")

        def update(raw: str | None) -> tuple[str, None]:
            offset = self._decode(raw)
            done = self._prune_completed_ids([*self._done(raw), *ids], _MAX_DONE)
            record: dict = {"fingerprint": self.fingerprint, "done": done}
            if offset is not None:
                record["offset"] = offset
            return json.dumps(record), None

        with self._lock:
            atomic_update(self.path, update)
            self._sync_parent()
            for i in ids:  # completion is durable first; a crash here only leaves skippable files
                self.unstage(i)

    def is_completed(self, update_id: int) -> bool:
        return update_id in self._done(atomic_read_text(self.path))

    def is_staged(self, update_id: int) -> bool:
        return (self.inbox / f"{update_id}.json").is_file()

    def _sync_parent(self) -> None:
        self._sync_dir(self.path.parent)

    @staticmethod
    def _sync_dir(directory: Path) -> None:
        """Make a replace durable across power loss (POSIX dir fsync); failures propagate."""
        if os.name == "nt":
            return  # NTFS journals the replace; directories cannot be fsynced
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


    # -- durable inbox: updates are staged by ID before the cursor may pass them, and removed
    # only once the gateway has drained (all accepted work completed). A crash or an
    # interrupted handoff replays them (at-least-once) instead of losing acknowledged work.

    @property
    def inbox(self) -> Path:
        return self.path.parent / "telegram_inbox"

    def stage(self, update_id: int, payload: dict) -> None:
        if type(update_id) is not int or update_id < 0:
            raise ValueError("Telegram update id must be a nonnegative integer")
        with self._lock:
            target = self.inbox / f"{update_id}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace(target, json.dumps({"fingerprint": self.fingerprint, "update": payload}))
            self._sync_dir(target.parent)

    def staged(self) -> list[tuple[int, dict]]:
        out: list[tuple[int, dict]] = []
        if not self.inbox.is_dir():
            return out
        for entry in self.inbox.glob("*.json"):
            try:
                record = json.loads(entry.read_text(encoding="utf-8"))
                if record.get("fingerprint") == self.fingerprint:
                    out.append((int(entry.stem), record["update"]))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(out, key=lambda item: item[0])

    def unstage(self, update_id: int) -> None:
        """Drop one staged update once its work completed successfully."""
        with self._lock:
            (self.inbox / f"{update_id}.json").unlink(missing_ok=True)

    def clear_staged(self) -> None:
        with self._lock:
            if self.inbox.is_dir():
                for entry in self.inbox.glob("*.json"):
                    entry.unlink(missing_ok=True)
