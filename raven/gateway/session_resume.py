"""Lane-owned, fail-closed recovery indexed by tiny active-turn markers, not session scans."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from raven.agent.autopilot import stored_mode
from raven.agent.subagent.dag_store import index_guard
from raven.agent.subagent.history import nodes_root_in, session_history_root
from raven.config.live import autopilot_mode
from raven.session.manager import SYNTHETIC_INTERRUPTED_KEY, read_session_file
from raven.spine import ChatType, Origin, Source, TurnRequest
from raven.spine.events import TurnFailed
from raven.utils.atomic_io import atomic_replace

_STATES = {"running", "interrupted_restart", "parked_mutating", "quarantined_poison"}
_SURFACES = {"tui", "web", "page", "web_gateway", "web_ui", "cli", "acp", "telegram"}
_NONTERMINAL = {"interrupted_restart", "resumed", "parked_mutating", "quarantined_poison"}
_START_WINDOW, _START_CAP = 300.0, 10
_CHILD_TTL, _CHILD_ATTEMPTS = 6 * 3600, 3
_CHILD_WAKE = "The gateway restarted while delegated work from this conversation was in flight."
_CONTINUATION = "Continue the unfinished user turn from its saved progress. Do not repeat completed work."


def is_context_overflow(exc: BaseException | None) -> bool:
    """True only for a confirmed context-window overflow; anything else must take the normal failure path.

    A provider error wrapped into AnswerlessTurnError keeps its verdict in ``error_category`` or its
    ``__cause__``/``__context__`` chain, so the walk looks there before classifying the type itself.
    """
    from raven.providers.base import LLMProvider

    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        category = getattr(exc, "error_category", None)
        if category:
            return category == "context_overflow"
        if LLMProvider._classify(exc).category == "context_overflow":
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _autonomy_hold(agent: Any, session: Any, tail: list[dict[str, Any]]) -> str | None:
    """Why an unattended wake must not run: the user holds the wheel or a question is still open."""
    if (stored_mode(session.metadata) or autopilot_mode(agent._live_config)) == "manual":
        return "manual_autonomy"
    if session.pending_clarification or any(
        call.get("function", {}).get("name") == "ask_user" for row in tail for call in row.get("tool_calls", ())
    ):
        return "open_question"
    return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.bind(path=str(path)).warning("auto_resume.child_record_malformed")
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _restart_cut(entry: dict[str, Any], meta: dict[str, Any]) -> bool:
    """Whether this node was cut off by a gateway restart (a user's stop never counts)."""
    if entry.get("status") == "running":
        return True  # a hard kill: the claim was never closed
    ending = entry.get("ending") or meta.get("ending")
    # "skipped" is how recovery marks a never-dispatched node; it stays retryable until acknowledged.
    return entry.get("status") in ("cancelled", "skipped") and isinstance(ending, dict) \
        and ending.get("cause") == "gateway_restart"


def _stored_child_wakes(session: Any) -> set[str]:
    """A saved inbound wake is consumed only once its own durable assistant reply follows it."""
    consumed = set()
    replied = broken = False
    for row in reversed(session.messages):
        if row.get("role") == "user":
            text = row.get("content")
            if replied and not broken and row.get("origin") == Origin.SUBAGENT \
                    and isinstance(text, str) and text.startswith(_CHILD_WAKE):
                consumed.add(hashlib.sha256(text.encode()).hexdigest())
            replied = broken = False
        elif row.get("role") == "assistant":
            if row.get("turn_ended"):
                broken = broken or not replied  # text before a notice (a streamed partial) never completed; a later reply did
            elif row.get("content") and not row.get("tool_calls") and not broken:
                replied = True
    return consumed


def ephemeral_lane() -> bool:
    return os.environ.get("RAVEN_LANE_CLASS") == "ephemeral" or os.environ.get("RAVEN_STATE_MODE") == "fork-prod"


def scrub_active_turns(lane_dir: Path) -> None:
    """Remove only the ephemeral clone's recovery index."""
    root = lane_dir / "active_turns"
    if root.exists():
        shutil.rmtree(root)


RETIRED: list["ActiveTurnStore"] = []  # stores whose I/O outlived a drain; nothing new may attach until empty


PREPARING: list["ActiveTurnStore"] = []  # stores under construction: tracked before prepare() starts


async def drain_retired(timeout: float = 5.0) -> None:
    """Prune finished retired/in-construction stores; raise TimeoutError while any still has I/O in flight."""
    deadline = time.monotonic() + timeout
    while True:
        RETIRED[:] = [s for s in RETIRED if s.inflight_io]
        if not RETIRED and not any(s.inflight_io for s in PREPARING):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("a retired active-turn store still has marker I/O in flight")
        await asyncio.sleep(0.02)


class ActiveTurnStore:
    """One activation's marker writer and cancellable recovery task."""

    def __init__(
        self, root: Path, *, activation_token: str, is_owner: Callable[[], bool], epoch: int = 0
    ) -> None:
        self.root, self.activation_token, self.is_owner, self.epoch = root, activation_token, is_owner, epoch
        self.revoked = False
        self.inflight_io: set[asyncio.Task[Any]] = set()
        self.acks: set[asyncio.Task[Any]] = set()
        self.in_flight: dict[str, int] = {}  # per-key count of turns inside process_message, any origin
        self.worker: asyncio.Task[Any] | None = None
        self.pending_events: list[tuple[str, dict[str, Any] | None]] = []
        self.publish: Callable[[str, dict[str, Any]], Any] | None = None
        self._lock = threading.RLock()  # every marker and rate-file read-check-write runs under this
        self._session_locks: dict[str, asyncio.Lock] = {}

    def owns(self) -> bool:
        return bool(self.activation_token and not self.revoked and self.is_owner())

    def _check_owner(self) -> None:
        if not self.owns():
            raise RuntimeError("active-turn ownership was revoked")

    def _path(self, key: str) -> Path:
        return self.root / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")

    def prepare(self) -> None:
        self._check_owner()
        self.root.mkdir(parents=True, exist_ok=True)
        probe = self.root / "writable.tmp"
        atomic_replace(probe, "")
        probe.unlink()

    def write(self, marker: dict[str, Any]) -> None:
        with self._lock:
            self._write(marker)

    def _write(self, marker: dict[str, Any]) -> None:
        self._check_owner()
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            atomic_replace(self._path(marker["session_key"]), json.dumps(marker, separators=(",", ":")))
        except OSError:
            logger.bind(op="replace", retries=5, fail_closed=True).exception("auto_resume.marker_io_error")
            raise

    def _read(self, key: str) -> dict[str, Any] | None:
        try:
            disk = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return disk if isinstance(disk, dict) else None

    def _stamps(self, now: float) -> list[float] | None:
        """The live window of start stamps; None when the file is present but not a list of numbers."""
        path = self.root / "starts.rate"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            return None
        if not isinstance(raw, list) or any(type(t) not in (int, float) for t in raw):
            return None
        return [t for t in raw if now - _START_WINDOW < t <= now]

    def reserve_start(self) -> tuple[float, float | None]:
        """Take a slot in the lane-wide persisted window: (0, reservation) or (seconds until one opens, None)."""
        with self._lock:
            return self._reserve()

    def _reserve(self) -> tuple[float, float | None]:
        self._check_owner()
        now = time.time()
        path = self.root / "starts.rate"
        self.root.mkdir(parents=True, exist_ok=True)
        stamps = self._stamps(now)
        if stamps is None:
            # Unreadable or malformed is not "no history": fail closed for one window.
            logger.bind(fail_closed=True).error("auto_resume.rate_file_unreadable")
            atomic_replace(path, json.dumps([now] * _START_CAP))
            return _START_WINDOW, None
        if len(stamps) >= _START_CAP:
            return min(stamps) + _START_WINDOW - now + 0.05, None
        if stamps and now <= max(stamps):
            now = max(stamps) + 1e-6  # unique, so a refund names exactly one reservation
        atomic_replace(path, json.dumps([*stamps, now]))
        return 0.0, now

    def refund_start(self, reservation: float | None) -> None:
        if reservation is None:
            return
        with self._lock:
            stamps = self._stamps(time.time())
            if stamps is not None and reservation in stamps:
                stamps.remove(reservation)
                atomic_replace(self.root / "starts.rate", json.dumps(stamps))

    _CAS_FIELDS = ("turn_id", "state", "attempts", "tool_dispatched")

    def claim(self, key: str, candidate: dict[str, Any], epoch: int) -> tuple[float | None, float | None]:
        """Compare-and-swap the marker to its next attempt, atomically.
        (None, None): lost the race to a live turn. (wait, None): rate-capped, nothing mutated.
        (0.0, reservation): claimed."""
        with self._lock:
            self._check_owner()
            disk = self._read(key)
            if disk is None or any(disk.get(f) != candidate.get(f) for f in self._CAS_FIELDS):
                return None, None
            wait, reservation = self._reserve()
            if wait:
                return wait, None
            self._write({**disk, "attempts": disk["attempts"] + 1, "activation_token": self.activation_token,
                         "owner_epoch": epoch, "owner_pid": os.getpid(), "state": "running"})
            return 0.0, reservation

    def swap(self, key: str, candidate: dict[str, Any], **fields: Any) -> bool:
        """Update the marker only while it is still the candidate this scan read."""
        with self._lock:
            self._check_owner()
            disk = self._read(key)
            if disk is None or any(disk.get(f) != candidate.get(f) for f in self._CAS_FIELDS):
                return False
            self._write({**disk, **fields})
            return True

    def release_claim(self, key: str, original: dict[str, Any], reservation: float | None) -> None:
        """Undo a claim a live turn pre-empted: restore the marker only if still ours, refund that slot."""
        with self._lock:
            self._check_owner()
            disk = self._read(key)
            if disk is not None and disk.get("turn_id") == original.get("turn_id") \
                    and disk.get("attempts") == original["attempts"] + 1:
                self._write(original)
            self.refund_start(reservation)

    def enter_turn(self, key: str) -> None:
        self.in_flight[key] = self.in_flight.get(key, 0) + 1

    def leave_turn(self, key: str) -> None:
        n = self.in_flight.get(key, 0) - 1
        if n > 0:
            self.in_flight[key] = n
        else:
            self.in_flight.pop(key, None)

    def is_in_flight(self, key: str) -> bool:
        return self.in_flight.get(key, 0) > 0

    def write_running(self, req: TurnRequest) -> None:
        if req.source.channel == "telegram" or req.source.surface == "telegram" or ephemeral_lane():
            return
        key = req.conversation or f"{req.source.channel}:{req.source.chat_id}"
        if req.resume_continuation:
            return  # The recovery claim already preserved the original start time and attempt count.
        self.write({
            "session_key": key, "turn_id": req.turn_id, "started_at": time.time(),
            "surface": req.source.surface if req.source.surface in _SURFACES else req.source.channel,
            "activation_token": self.activation_token, "tool_dispatched": False, "attempts": 0,
            "state": "running", "park_reason": None, "owner_pid": os.getpid(), "owner_epoch": self.epoch,
        })

    def mark_tool_dispatched(self, key: str) -> None:
        with self._lock:
            self._check_owner()
            marker = self._read(key)
            if marker is None:
                return  # Telegram and runtime-originated turns have no core recovery marker.
            self._write({**marker, "tool_dispatched": True})

    def mark_interrupted_restart(self, key: str) -> None:
        with self._lock:
            self._check_owner()
            marker = self._read(key)
            if marker is not None:
                self._write({**marker, "state": "interrupted_restart"})

    def clear(self, key: str, expected_turn_id: str | None = None) -> None:
        """Delete the marker only while it still belongs to ``expected_turn_id`` (never a newer live turn's)."""
        with self._lock:
            self._check_owner()
            marker = self._read(key)
            if marker is not None and marker.get("turn_id") != expected_turn_id:
                return
            try:
                self._path(key).unlink(missing_ok=True)
            except OSError:
                logger.bind(op="unlink", retries=0, fail_closed=False).exception("auto_resume.marker_io_error")
                raise

    delete = clear

    async def load_session(self, sessions: Any, key: str) -> Any:
        """Cache load under the session gate, so it cannot interleave with a recovery notice save/invalidate."""
        async with self.session_lock(key):
            return sessions.get_or_create(key)

    def session_lock(self, key: str) -> asyncio.Lock:
        return self._session_locks.setdefault(key, asyncio.Lock())

    @contextlib.asynccontextmanager
    async def admit(self, key: str):
        """Held by a live turn from before it loads the transcript until its running marker exists."""
        async with self.session_lock(key):
            yield

    def scan(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._scan()

    def _scan(self) -> list[dict[str, Any]]:
        self._check_owner()
        markers = []
        for path in self.root.glob("*"):
            self._check_owner()
            if path.suffix == ".tmp":
                path.unlink()
            elif path.suffix == ".json":
                try:
                    marker = json.loads(path.read_text(encoding="utf-8"))
                    key = marker["session_key"]
                    valid = (
                        isinstance(key, str) and bool(key) and path == self._path(key)
                        and marker["state"] in _STATES and type(marker["attempts"]) is int
                        and marker["attempts"] >= 0 and type(marker["tool_dispatched"]) is bool
                        and type(marker["started_at"]) in (int, float) and 0 < marker["started_at"] <= time.time()
                        and isinstance(marker["activation_token"], str)
                        and (marker["turn_id"] is None or isinstance(marker["turn_id"], str))
                        and marker["surface"] in _SURFACES
                    )
                except (ValueError, KeyError, TypeError):
                    valid = False
                if not valid:
                    path.replace(path.with_suffix(".corrupt"))
                    logger.bind(surface="cli", reason="corrupt_marker").warning("auto_resume.turn_parked")
                else:
                    markers.append(marker)
        return markers

    async def io(self, function: Callable[..., Any], *args: Any) -> Any:
        def run() -> Any:
            self._check_owner()
            return function(*args)

        task = asyncio.create_task(asyncio.to_thread(run))
        self.inflight_io.add(task)
        task.add_done_callback(self.inflight_io.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Callers hold session gates around this call: do not leave them until the thread is done.
            while not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError:
                    continue
            raise

    async def _publish(self, key: str, event: dict[str, Any] | None) -> None:
        if event is not None and self.publish is not None and self.owns():
            try:
                await self.publish(key, event)
            except Exception:
                logger.exception("auto_resume.notice_publish_failed")

    async def notify(self, agent: Any, session: Any, marker: dict[str, Any], status: str, reason: str = "") -> None:
        """Persist the notice, and only then publish it live."""
        event = await self.io(self._notice, agent, session, status, reason, marker.get("turn_id"))
        await self._publish(session.key, event)

    async def stop_recovery(self) -> None:
        """Stop scheduling recovery; already-admitted turns keep their fenced write access."""
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.cancel()
            await asyncio.wait({worker}, timeout=5)

    async def pause(self, *, epoch: int) -> None:
        self.revoked = True
        if self.worker is not None:
            self.worker.cancel()
        tasks = {*self.inflight_io, *([self.worker] if self.worker is not None else [])}
        done, pending = await asyncio.wait(tasks, timeout=5) if tasks else (set(), set())
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                logger.bind(op="write", retries=0, fail_closed=True).error("auto_resume.marker_io_error")
        if pending:
            if self not in RETIRED:
                RETIRED.append(self)  # the barrier keeps this store until its I/O ends
            raise TimeoutError("active-turn marker I/O did not drain; retain gateway.lock")
        logger.bind(epoch=epoch, drained_io_count=len(done)).info("auto_resume.detached")

    def _notice(self, agent: Any, session: Any, status: str, reason: str = "",
                turn_id: str | None = None) -> dict[str, Any] | None:
        self._check_owner()
        if session.messages and session.messages[-1].get("turn_ended", {}).get("status") == status:
            return None
        text = {
            "resumed": "Resumed after gateway restart.",
            "parked_mutating": "Turn parked after restart; outcome unknown. Ask before retrying.",
            "quarantined_poison": "Turn quarantined after three recovery attempts. Retry manually.",
        }[status]
        # Scoped to session and turn so two sessions never share an id.
        notice_id = f"{session.key}|{turn_id}|{status}|{reason}|{len(session.messages)}"
        session.record({"role": "assistant", "content": text,
                        "turn_ended": {"status": status, "reason": reason, "notice_id": notice_id}})
        agent.sessions.save(session)
        agent.sessions.invalidate(session.key)
        return {"type": "notice", "payload": {
            "kind": "session_resume", "detail": text, "reason": reason, "transient": False,
            "notice_id": notice_id,
        }}

    def park(self, agent: Any, session: Any, reason: str) -> None:
        with self._lock:
            marker = self._read(session.key)
            if marker is None:
                return
            marker.update(state="parked_mutating", park_reason=reason)
            self._write(marker)
        self.pending_events.append((session.key, self._notice(
            agent, session, "parked_mutating", reason, marker.get("turn_id"))))
        logger.bind(surface=marker["surface"], reason=reason).warning("auto_resume.turn_parked")

    async def park_async(self, agent: Any, session: Any, reason: str) -> None:
        await self.io(self.park, agent, session, reason)
        events, self.pending_events = self.pending_events, []
        for key, event in events:
            await self._publish(key, event)

    async def _quarantine(self, agent: Any, session: Any, marker: dict[str, Any],
                          is_lane_busy: Callable[[str], bool] | None = None) -> None:
        async with self.session_lock(marker["session_key"]):
            await self._quarantine_locked(agent, session, marker, is_lane_busy)

    async def _quarantine_locked(self, agent: Any, session: Any, marker: dict[str, Any],
                                 is_lane_busy: Callable[[str], bool] | None) -> None:
        if self.is_in_flight(marker["session_key"]) or (is_lane_busy is not None and is_lane_busy(marker["session_key"])):
            return
        def apply() -> bool:
          with self._lock:
            self._check_owner()
            disk = self._read(marker["session_key"])
            if disk is None:
                return False  # cleared meanwhile
            if disk.get("turn_id") != marker.get("turn_id"):
                return False  # a newer turn owns the key
            if disk.get("tool_dispatched") != marker.get("tool_dispatched") or (
                disk.get("state") == "parked_mutating" and disk.get("park_reason") == "context_overflow"
            ):
                return False  # the turn already reached a more specific terminal state
            self._write({**disk, "state": "quarantined_poison"})
            return True

        if not await self.io(apply):
            return
        await self.notify(agent, session, marker, "quarantined_poison")
        logger.bind(surface=marker["surface"], attempts=marker["attempts"]).warning("auto_resume.turn_quarantined")

    def _child_sessions(self, agent: Any, only: set[str] | None) -> list[tuple[str, Path]]:
        """Sessions that own a node registry: (key, history root). Telegram never recovers."""
        self._check_owner()
        found = []
        if getattr(agent, "subagents", None) is None:
            return found
        for info in agent.sessions.list_sessions():
            key = info.get("key")
            if not isinstance(key, str) or ":" not in key or key.startswith("telegram:"):
                continue
            if only is not None and key not in only:
                continue
            root = session_history_root(agent.subagents.session_dir_for(key))
            if (root / "nodes.json").is_file():
                found.append((key, root))
        return found

    def _child_candidates(self, root: Path, live_runs: set[str]) -> dict[str, Any] | None:
        """Reconcile the registry's run-wide claims with per-node evidence of execution."""
        from raven.acp_client import remote_runs

        registry = _read_json(root / "nodes.json")
        nodes = registry.get("nodes") if isinstance(registry.get("nodes"), dict) else {}
        remote_tasks = {run.task_id for run in remote_runs.pending()}
        out_dir = nodes_root_in(root)
        now = time.time() * 1000
        interrupted, completed, pending, targets = {}, {}, {}, {}
        manifests, graphs = {}, {}
        unfinished_runs: set[str] = set()
        changed = False
        # A summary written by a restart cancel is not delivery: it stays retryable until acknowledged.
        finalized = {r.get("run_id") for r in registry.get("runs") or [] if isinstance(r, dict) and "summary" in r
                     and (r.get("ending") or {}).get("cause") != "gateway_restart"}
        by_run: dict[Any, list[str]] = {}
        for entry in nodes.values():
            if isinstance(entry, dict) and entry.get("run_id"):
                by_run.setdefault(entry["run_id"], []).append(entry.get("status"))
        # Crash after the last node flushed but before _finalize: every claim is completed, the run row has no summary.
        unfinalized = {rid for rid, st in by_run.items() if rid not in finalized and set(st) == {"completed"}}
        for nid, entry in nodes.items():
            if not isinstance(entry, dict) or (rid := entry.get("run_id")) in live_runs:
                continue
            if not rid and nid in remote_tasks:
                continue
            meta = _read_json(out_dir / f"{nid}.meta.json")
            cut = _restart_cut(entry, meta)
            status = entry.get("status")
            if not rid and not cut:
                continue
            if rid and rid not in manifests:
                run_dir = root / "mas_dag" / str(rid)
                manifests[rid] = _read_json(run_dir / "manifest.json")
                graphs[rid] = {node["id"]: node for node in _read_json(run_dir / "graph.json").get("nodes", [])
                               if isinstance(node, dict) and isinstance(node.get("id"), str)}
            reported = manifests.get(rid, {}).get(nid) or {}
            spec = graphs.get(rid, {}).get(nid)
            output = out_dir / f"{nid}.out.md"
            has_output = output.is_file()
            receipt = entry.get("resume") or {}
            started = entry.get("started_at_ms") or entry.get("ended_at_ms")
            owed = (cut and not receipt.get("done") and not receipt.get("quarantined")
                    and isinstance(started, (int, float)) and now - started <= _CHILD_TTL * 1000)
            began = (meta or has_output or entry.get("dispatched") or reported.get("started_at")
                     or reported.get("status") in ("running", "completed")
                     or (out_dir / f"{nid}.prompt.md").is_file())
            if status == "completed":
                completed[nid] = (rid, str(output) if has_output else None)
            elif ((status == "running" and not began and (reported.get("status") == "pending" or spec is not None))
                  or (status == "skipped" and (entry.get("ending") or {}).get("cause") == "gateway_restart"
                      and not began)):
                pending[nid] = rid
            elif owed:
                interrupted[nid] = {
                    "agent": meta.get("agent") or reported.get("subagent") or (spec or {}).get("subagent"),
                    "handle": meta.get("handle") or reported.get("instance") or (spec or {}).get("instance"),
                    "working_directory": meta.get("working_directory"),
                    "task_summary": meta.get("task_summary") or (spec or {}).get("node_summary"),
                }
            if owed:
                targets[nid] = rid
            elif (status == "completed" and rid in unfinalized and not receipt.get("done")
                  and not receipt.get("quarantined")
                  and isinstance(ended := entry.get("ended_at_ms") or started, (int, float))
                  and now - ended <= _CHILD_TTL * 1000):
                targets[nid] = rid
                unfinished_runs.add(rid)
            if rid and status == "running":
                entry.update(status="skipped" if nid in pending else "cancelled", dispatched=bool(began),
                             ending={"kind": "cancelled", "cause": "gateway_restart"})
                changed = True
        if changed:
            with self._lock:
                self._check_owner()
                atomic_replace(root / "nodes.json", json.dumps(registry, ensure_ascii=False, indent=2))
        if not targets:
            return None
        runs = set(targets.values()) - {None}
        return {"unfinished_runs": sorted(unfinished_runs), "targets": list(targets), "interrupted": interrupted,
                "completed": {nid: path for nid, (rid, path) in completed.items() if rid in runs or nid in targets},
                "pending": [nid for nid, rid in pending.items() if rid in runs]}

    def _child_claim(self, root: Path, found: dict[str, Any], epoch: int, note: str | None,
                     parent_turn_id: str | None) -> tuple[str | None, int]:
        """Record an attempt before submission, without acknowledging consumption."""
        with self._lock:
            self._check_owner()
            registry = _read_json(root / "nodes.json")
            nodes = registry.get("nodes") if isinstance(registry.get("nodes"), dict) else {}
            claimed = []
            for nid in found["targets"]:
                entry = nodes.get(nid)
                if not isinstance(entry, dict) or (entry.get("resume") or {}).get("done"):
                    continue
                receipt = dict(entry.get("resume") or {})
                if receipt.get("quarantined"):
                    continue
                if receipt.get("attempts", 0) >= _CHILD_ATTEMPTS:
                    entry["resume"] = {**receipt, "quarantined": True}
                    logger.bind(node=nid).warning("auto_resume.child_quarantined")
                    continue
                claimed.append(nid)
            text = None
            if claimed:
                found["interrupted"] = {nid: found["interrupted"][nid] for nid in claimed if nid in found["interrupted"]}
                text = self._child_text(found, note)
                digest = hashlib.sha256(text.encode()).hexdigest()
                for nid in claimed:
                    attempts = (nodes[nid].get("resume") or {}).get("attempts", 0) + 1
                    nodes[nid]["resume"] = {"announced_ms": int(time.time() * 1000), "attempts": attempts,
                                            "owner_token": self.activation_token, "owner_epoch": epoch, "done": False,
                                            "wake_digest": digest, "parent_turn_id": parent_turn_id}
            atomic_replace(root / "nodes.json", json.dumps(registry, ensure_ascii=False, indent=2))
            return text, len(claimed)

    def _child_done(self, root: Path, key: str, consumed: set[str]) -> None:
        """Acknowledge durable parent replies, including across interrupted receipt writes."""
        if not consumed:
            return
        with self._lock:
            self._check_owner()
            registry = _read_json(root / "nodes.json")
            changed = False
            for entry in (registry.get("nodes") or {}).values():
                receipt = entry.get("resume") if isinstance(entry, dict) else None
                if receipt and not receipt.get("done") and receipt.get("wake_digest") in consumed:
                    if parent_turn_id := receipt.get("parent_turn_id"):
                        self.clear(key, parent_turn_id)
                    receipt["done"] = True
                    changed = True
            if changed:
                atomic_replace(root / "nodes.json", json.dumps(registry, ensure_ascii=False, indent=2))

    async def _ack_children(self, handle: Any, root: Path, key: str, session_path: Path) -> None:
        """Use turn completion to check for a durable acknowledgement, never as the acknowledgement itself."""
        try:
            if inspect.isawaitable(handle):
                await handle
            else:
                await handle.result()
            async with self.session_lock(key):
                session = await self.io(read_session_file, session_path, key)
                if session is not None:
                    async with index_guard(str(root)):
                        await self.io(self._child_done, root, key, _stored_child_wakes(session))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("auto_resume.child_ack_failed")

    @staticmethod
    def _child_text(found: dict[str, Any], parent_note: str | None) -> str:
        lines = [_CHILD_WAKE + " Nothing was restarted automatically."]
        if found["interrupted"]:
            lines.append("Interrupted:")
            for nid, meta in found["interrupted"].items():
                lines.append(f"- {nid}: agent={meta.get('agent') or '?'} handle={meta.get('handle') or '-'} "
                             f"cwd={meta.get('working_directory') or '-'} task={meta.get('task_summary') or '-'}")
        if found.get("unfinished_runs"):
            lines.append("Every node of DAG run(s) " + ", ".join(found["unfinished_runs"]) + " completed before the "
                         "restart, but the run was never finalized or delivered to you.")
        if found["completed"]:
            lines.append("Completed before the restart:")
            lines += [f"- {nid}: {path}" if path else f"- {nid}" for nid, path in found["completed"].items()]
        if found["pending"]:
            lines.append("Never dispatched (pending downstream): " + ", ".join(found["pending"]))
        if parent_note:
            lines.append(parent_note)
        lines.append("Verify the workspace, git state, remote processes and external effects before redispatching "
                     "any mutating work: an interrupted operation's outcome is unknown.")
        return "\n".join(lines)

    async def _wake_children(self, agent: Any, submit: Callable, key: str, root: Path, *,
                             is_lane_busy: Callable[[str], bool], epoch: int, deferred: dict[str, float]) -> bool:
        """One fenced Origin.SUBAGENT wake for a session's interrupted children. True once submitted."""
        from raven.agent.subagent.dag_live import live_run_ids

        gate = self.session_lock(key)
        async with gate, index_guard(str(root)):
            busy = lambda: not self.owns() or is_lane_busy(key) or agent.subagents.has_active(key)  # noqa: E731
            if busy():
                return False
            session_path = agent.sessions.session_path(key)
            session = await self.io(read_session_file, session_path, key)
            if session is None:
                return False
            await self.io(self._child_done, root, key, _stored_child_wakes(session))
            found = await self.io(self._child_candidates, root, set(live_run_ids(agent)))
            if found is None:
                return False
            rows = session.messages
            user = next((i for i in range(len(rows) - 1, -1, -1) if rows[i]["role"] == "user"), None)
            if (reason := _autonomy_hold(agent, session, rows[user + 1:] if user is not None else [])):
                logger.bind(reason=reason).info("auto_resume.child_skipped")
                return False
            marker = await self.io(self._read, key)
            if marker is not None and marker.get("state") == "quarantined_poison":
                logger.bind(reason="parent_quarantined").info("auto_resume.child_skipped")
                return False
            wait, reservation = await self.io(self.reserve_start)  # one slot per session wake, not per child
            if wait:
                deferred[key] = wait
                return False
            try:
                parked = marker is not None and (marker.get("tool_dispatched") or marker["state"] == "parked_mutating")
                note = ("The parent turn that was running also had a mutating tool in flight; its outcome is "
                        "unknown too." if parked else None)
                parent_turn_id = marker.get("turn_id") if marker is not None and not parked else None
                text, count = await self.io(self._child_claim, root, found, epoch, note, parent_turn_id)
                if text is not None and not busy():
                    channel, chat = key.split(":", 1)
                    handle = submit(TurnRequest(
                        origin=Origin.SUBAGENT, source=Source(channel, chat, "subagent", ChatType.DM),
                        conversation=key, text=text, dispatch_link=None,
                    ))
                    if handle is not None:
                        task = asyncio.create_task(self._ack_children(handle, root, key, session_path))
                        self.acks.add(task)
                        task.add_done_callback(self.acks.discard)
                    logger.bind(count=count).info("auto_resume.child_woken")
                    return True
                await self.io(self.refund_start, reservation)  # a live turn took the session: nothing was sent
            except asyncio.CancelledError:
                raise
            except Exception:
                await self.io(self.refund_start, reservation)
                logger.exception("auto_resume.child_wake_failed")
            return False

    async def recover_children(self, agent: Any, submit: Callable, *, is_lane_busy: Callable[[str], bool],
                               epoch: int, deferred: dict[str, float], only: set[str] | None = None) -> set[str]:
        sessions = await self.io(self._child_sessions, agent, only)
        semaphore = asyncio.Semaphore(2)
        submitted = set()

        async def one(key: str, root: Path) -> None:
            async with semaphore:
                try:
                    if await self._wake_children(agent, submit, key, root, is_lane_busy=is_lane_busy,
                                                 epoch=epoch, deferred=deferred):
                        submitted.add(key)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("auto_resume.child_wake_failed")

        await asyncio.gather(*(one(k, r) for k, r in sessions))
        return submitted

    async def recover(self, agent: Any, submit: Callable, *, is_lane_busy: Callable[[str], bool], epoch: int,
                      only: set[str] | None = None) -> None:
        if not self.owns():
            return
        scheduler_busy = is_lane_busy
        is_lane_busy = lambda key: self.is_in_flight(key) or scheduler_busy(key)  # noqa: E731  (any scheduler's turn)
        deferred: dict[str, float] = {}
        # Children first: a session that gets a child wake must not also get a second USER continuation.
        child_wakes = await self.recover_children(agent, submit, is_lane_busy=is_lane_busy, epoch=epoch,
                                                 deferred=deferred, only=only)
        markers = [m for m in await self.io(self.scan) if m["session_key"] not in child_wakes
                   and (only is None or m["session_key"] in only)]
        logger.bind(epoch=epoch, activation_token_prefix=self.activation_token[:8],
                    candidate_count=len(markers)).info("auto_resume.scan_started")
        semaphore = asyncio.Semaphore(2)

        async def resume(marker: dict[str, Any]) -> None:
            async with semaphore:
                if not self.owns():
                    return
                key, surface = marker["session_key"], marker["surface"]
                if surface == "telegram":
                    logger.bind(reason="telegram_excluded").info("auto_resume.turn_skipped")
                    return
                if is_lane_busy(key):
                    logger.bind(reason="session_active").info("auto_resume.turn_skipped")
                    return
                claimed = False
                gate = self.session_lock(key)
                held = False

                async def fail_attempt() -> None:
                    # The process lived to see the third failure: quarantine now, not on a fourth boot.
                    if marker["attempts"] >= 3 and self.owns():
                        async with gate:
                            failed = await self.io(read_session_file, agent.sessions.session_path(key), key)
                            if failed is not None:
                                await self._quarantine_locked(agent, failed, marker, is_lane_busy)

                try:
                    # From the busy check to the dispatch, no live turn can load this transcript.
                    await gate.acquire()
                    held = True
                    if not self.owns() or is_lane_busy(key):
                        return
                    session = await self.io(read_session_file, agent.sessions.session_path(key), key)
                    if not self.owns() or is_lane_busy(key):
                        return
                    rows = session.messages if session is not None else []
                    user = next((i for i in range(len(rows) - 1, -1, -1) if rows[i]["role"] == "user"), None)
                    tail = rows[user + 1:] if user is not None else []
                    last = tail[-1] if tail else {}
                    ended = last.get("turn_ended", {}).get("status")
                    terminal = ended not in _NONTERMINAL if ended else (
                        last.get("role") == "assistant" and not last.get("tool_calls")
                    )
                    if user is None or terminal:
                        await self.io(self.clear, key, marker.get("turn_id"))
                        logger.bind(reason="already_terminal").info("auto_resume.turn_skipped")
                        return
                    reason = marker.get("park_reason")
                    if marker["state"] not in {"parked_mutating", "quarantined_poison"}:
                        reason = (
                            "stale_ttl" if time.time() - marker["started_at"] > 6 * 3600 else
                            "mutating_tool" if marker["tool_dispatched"] else
                            _autonomy_hold(agent, session, tail)
                        )
                    if marker["attempts"] >= 3 or marker["state"] == "quarantined_poison":
                        await self._quarantine_locked(agent, session, marker, is_lane_busy)
                        return
                    if reason or marker["state"] == "parked_mutating":
                        original = dict(marker)
                        marker.update(state="parked_mutating", park_reason=reason)
                        if not await self.io(lambda: self.swap(key, original, state="parked_mutating", park_reason=reason)):
                            logger.bind(reason="live_turn").info("auto_resume.turn_skipped")
                            return
                        await self.notify(agent, session, marker, marker["state"], reason or "")
                        logger.bind(surface=surface, reason=reason).warning("auto_resume.turn_parked")
                        return
                    original = dict(marker)
                    wait, reservation = await self.io(self.claim, key, original, epoch)
                    if wait is None:
                        logger.bind(reason="live_turn").info("auto_resume.turn_skipped")
                        return
                    if wait:
                        deferred[key] = wait
                        logger.bind(reason="cooldown_cap", retry_in=round(wait, 1)).info("auto_resume.turn_deferred")
                        return
                    claimed = True
                    marker.update(attempts=marker["attempts"] + 1, activation_token=self.activation_token,
                                  owner_epoch=epoch, owner_pid=os.getpid(), state="running")
                    if is_lane_busy(key):  # a live turn took the session: give the attempt and slot back
                        await self.io(self.release_claim, key, original, reservation)
                        return
                    await self.notify(agent, session, marker, "resumed")
                    if not self.owns():
                        return
                    if is_lane_busy(key):
                        await self.io(self.release_claim, key, original, reservation)
                        return
                    channel, chat = key.split(":", 1)
                    handle = submit(TurnRequest(
                        origin=Origin.USER, source=Source(channel, chat, "resume", ChatType.DM, surface=surface),
                        conversation=key, text="", turn_id=marker["turn_id"], resume_continuation=True,
                    ))
                    logger.bind(surface=surface, attempt=marker["attempts"], had_orphan_repair=any(
                        row.get(SYNTHETIC_INTERRUPTED_KEY) for row in rows
                    )).info("auto_resume.turn_resumed")
                    gate.release()  # dispatched: the resumed turn admits itself through the same gate
                    held = False
                    if inspect.isawaitable(handle):
                        await handle
                    elif handle is not None:
                        outcome = await handle.result()
                        if isinstance(outcome, TurnFailed):
                            await fail_attempt()
                except asyncio.CancelledError:
                    raise
                except Exception:  # One reconstruction/dispatch failure must not crash gateway readiness.
                    if held:
                        gate.release()
                        held = False
                    if claimed:
                        try:
                            await fail_attempt()  # a synchronous submit error counts like a failed turn
                        except Exception:
                            logger.exception("auto_resume.quarantine_failed")
                    logger.bind(surface=surface, attempt=marker["attempts"]).exception("auto_resume.recovery_failed")
                finally:
                    if held:
                        gate.release()

        await asyncio.gather(*(resume(marker) for marker in markers))
        if deferred and self.owns():
            await asyncio.sleep(min(deferred.values()))
            await self.recover(agent, submit, is_lane_busy=is_lane_busy, epoch=epoch, only=set(deferred))


async def schedule_session_resume(agent: Any, submit: Callable, *, lifecycle: Any, config: Any,
                                  is_lane_busy: Callable[[str], bool], publish: Callable | None = None,
                                  start: bool = True) -> None:
    """Prepare runtime storage, then schedule recovery without delaying readiness."""
    from raven.home import get_lane_dir

    previous = getattr(agent, "_active_turn_store", None)
    if not ephemeral_lane():
        await drain_retired()  # old store I/O must end before admission reopens, enabled or not
    if ephemeral_lane():
        if config.sessions.auto_resume:  # disabled: not even a scrub may touch the lane dir
            await asyncio.to_thread(scrub_active_turns, get_lane_dir())
        logger.bind(reason="ephemeral_lane").info("auto_resume.turn_skipped")
        return
    if not config.sessions.auto_resume:
        # Rollback path: no marker directory, no preflight, no turn writes.
        if previous is not None:
            await previous.pause(epoch=lifecycle.epoch)
            agent._active_turn_store = None
        logger.bind(reason="disabled").info("auto_resume.turn_skipped")
        return
    if lifecycle.handle is None or not lifecycle.activation_token:
        logger.bind(reason="standby").info("auto_resume.turn_skipped")
        return
    if previous is not None and previous.activation_token == lifecycle.activation_token and previous.owns():
        # Same activation (a refused demote was undone): keep the store a live turn is writing through.
        await previous.stop_recovery()
        store = previous
    else:
        if previous is not None:
            await previous.pause(epoch=lifecycle.epoch)
        store = ActiveTurnStore(
            get_lane_dir() / "active_turns",
            activation_token=lifecycle.activation_token,
            is_owner=lambda: lifecycle.handle is not None and lifecycle.activation_token == store.activation_token,
            epoch=lifecycle.epoch,
        )
    store.publish = publish
    PREPARING.append(store)  # visible to every drain before its first thread starts
    try:
        await store.io(store.prepare)  # fully prepared before any turn can see the store
        agent._active_turn_store = store
    except BaseException:
        store.revoked = True
        PREPARING.remove(store)
        if store.inflight_io:
            RETIRED.append(store)
        raise
    PREPARING.remove(store)
    if start:
        start_session_recovery(agent, submit, is_lane_busy=is_lane_busy)


def start_session_recovery(agent: Any, submit: Callable, *, is_lane_busy: Callable[[str], bool]) -> None:
    """Spawn the recovery scan. Called only once admission is open, so a submit is never refused."""
    store = getattr(agent, "_active_turn_store", None)
    if store is None or not store.owns() or store.worker is not None:
        return

    async def later() -> None:
        try:
            await store.recover(agent, submit, is_lane_busy=is_lane_busy, epoch=store.epoch)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("auto_resume.recovery_failed")

    store.worker = asyncio.create_task(later(), name="session-auto-resume")


async def stop_session_recovery(agent: Any) -> None:
    store = getattr(agent, "_active_turn_store", None)
    if store is not None:
        await store.stop_recovery()


async def pause_session_resume(agent: Any, *, epoch: int) -> None:
    store = getattr(agent, "_active_turn_store", None)
    if store is not None:
        await store.pause(epoch=epoch)
    await drain_retired()  # every retired store drains too, or ownership is not released
