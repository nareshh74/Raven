"""Core shadow seam: run the V2 engine read-only beside legacy and log hash-only diffs.

Legacy stays the only committed plan. Nothing here may raise into, block, or
mutate the turn. V2 runs on at most ``MAX_INFLIGHT`` abandoned-on-timeout daemon
threads (a saturated guard records ``ShadowSaturated`` instead of spawning), and
JSONL disk I/O happens on one background writer, never on the awaited path.
"""

from __future__ import annotations

import asyncio
import hashlib
import queue
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any

from loguru import logger

MAX_INFLIGHT = 2
SATURATED = "ShadowSaturated"
_inflight = threading.Semaphore(MAX_INFLIGHT)
_FP: "weakref.WeakKeyDictionary[Any, str]" = weakref.WeakKeyDictionary()

_WRITE_Q: "queue.Queue[Any]" = queue.Queue(maxsize=64)
_writer_lock = threading.Lock()
_writer: threading.Thread | None = None


@dataclass(frozen=True)
class ShadowTurnCtx:
    """Frozen, read-only turn inputs handed to ``plan_turn_fast``."""

    session_key: str
    turn_index: int
    current_message: str
    workspace: Any
    router: Any
    skills: tuple[Any, ...]
    catalog_fingerprint: str
    system_full_ids: frozenset[str]
    resident_keys: frozenset[tuple[str, str]]
    resident_names: frozenset[str]
    touched_paths: tuple[str, ...]
    records: tuple[Any, ...]
    tool_advisory_ids: tuple[str, ...] = ()
    surface: str = "tui"


def _catalog_fp(router: Any) -> str:
    fp = _FP.get(router)
    if fp is None:  # snapshot is immutable: fingerprint once per router
        fp = hashlib.sha256(
            "|".join(f"{s.canonical_id}:{s.content_digest}" for s in router.snapshot.skills).encode(),
        ).hexdigest()
        _FP[router] = fp
    return fp


def snapshot_turn(
    *, router: Any, tracker: Any, session_key: str, message: str, workspace: Any,
    tool_advisory_ids: tuple[str, ...] = (),
) -> ShadowTurnCtx:
    if tracker is None:
        keys, names, touched, records = frozenset(), frozenset(), (), ()
    else:
        keys = frozenset(tracker.resident_keys(session_key=session_key))
        names = frozenset(tracker.read_skills(session_key=session_key))
        touched = tuple(tracker.touched_paths(session_key=session_key))
        records = tuple(tracker.most_recent_records(session_key=session_key, resident_only=False))
    snap = router.snapshot
    return ShadowTurnCtx(
        session_key, 0, message, workspace, router, snap.skills, _catalog_fp(router), snap.system_full_ids,
        keys, names, touched, records, tuple(tool_advisory_ids),
    )


def _run_boxed(fn: Any, timeout_s: float) -> tuple[Any, str | None, bool]:
    """``(result, error_class, timed_out)``; never waits past the timeout, never exceeds ``MAX_INFLIGHT`` threads."""
    if not _inflight.acquire(blocking=False):
        return None, SATURATED, True
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["result"] = fn()
        except Exception as exc:  # noqa: BLE001
            box["error"] = type(exc).__name__
        finally:
            _inflight.release()  # a wedged call holds its slot until it really ends

    try:
        t = threading.Thread(target=target, name="skill-shadow", daemon=True)
        t.start()
    except Exception:  # noqa: BLE001
        _inflight.release()
        raise
    t.join(timeout_s)
    if t.is_alive():
        return None, None, True
    return box.get("result"), box.get("error"), False


def _writer_loop() -> None:
    while True:
        job = _WRITE_Q.get()
        try:
            job()
        except Exception:  # noqa: BLE001
            logger.debug("shadow write job failed", exc_info=True)
        finally:
            _WRITE_Q.task_done()


def _enqueue_write(job: Any) -> bool:
    global _writer
    with _writer_lock:
        if _writer is None or not _writer.is_alive():
            _writer = threading.Thread(target=_writer_loop, name="skill-shadow-writer", daemon=True)
            _writer.start()
    try:
        _WRITE_Q.put_nowait(job)
        return True
    except queue.Full:  # drop, never block the turn
        return False


def flush_shadow_writes() -> None:
    """Block until queued JSONL writes landed (tests and shutdown)."""
    _WRITE_Q.join()


def _advisory_ids(ctx: ShadowTurnCtx) -> tuple[str, ...]:
    if ctx.tool_advisory_ids:  # what the tool loop really surfaced this turn
        return tuple(ctx.tool_advisory_ids)
    try:
        return tuple(
            s.canonical_id for s in ctx.router.match_advisory_paths(
                ctx.touched_paths, workspace=ctx.workspace, read_skill_names=ctx.resident_names,
            )
        )
    except Exception:  # noqa: BLE001 - a broken helper must not lose the record
        logger.debug("shadow advisory capture failed", exc_info=True)
        return ()


def _observe_sync(
    engine: Any, ctx: ShadowTurnCtx, legacy_plan: Any, legacy_source: str, legacy_ms: float,
    timeout_ms: int, log_path: str | None,
) -> None:
    def plan() -> Any:
        resolve_fn = getattr(engine, "resolve_input_shadow", engine.resolve_input)
        resolution = resolve_fn(ctx.current_message, ctx.surface, ctx)
        return engine.plan_turn_fast(resolution, ctx, read_only=True)

    start = time.perf_counter()
    v2_plan, error_class, timed_out = _run_boxed(plan, timeout_ms / 1000.0)
    v2_ms = (time.perf_counter() - start) * 1000.0
    rec = engine.record_shadow(
        prompt=ctx.current_message, legacy_plan=legacy_plan, legacy_source=legacy_source,
        path_advisory_ids=_advisory_ids(ctx), v2_plan=v2_plan, legacy_ms=legacy_ms, v2_ms=v2_ms,
        timed_out=timed_out, error_class=error_class, log_path=None,
    )
    try:
        from raven.skills.telemetry import record_skill_turn

        deltas = tuple(getattr(v2_plan, "deltas", ()) or ()) if v2_plan is not None else ()
        full_deltas = [d for d in deltas if getattr(d, "mode", None) == "full_body"]
        selected = (
            (set(getattr(v2_plan, "auto_ids", ()) or ()) | set(getattr(v2_plan, "explicit_ids", ()) or ()) | set(getattr(v2_plan, "skipped_ids", ()) or ()))
            if v2_plan is not None else set()
        )
        candidates = [
            cid for cid in (getattr(v2_plan, "semantic_candidate_ids", ()) or ()) if cid not in selected
        ] if v2_plan is not None else []
        record_skill_turn(
            engine="shadow",
            full_injected=[str(d.skill_id) for d in full_deltas if getattr(d, "skill_id", None)],
            full_sources={
                str(d.skill_id): str(getattr(d, "injection_source", "") or "unknown")
                for d in full_deltas if getattr(d, "skill_id", None)
            },
            anchor_count=sum(1 for d in deltas if getattr(d, "mode", None) == "anchor_reminder"),
            candidate_count=len(candidates),
            delta_tokens=sum(int(getattr(d, "token_cost", 0) or 0) for d in deltas),
            degraded=bool(timed_out or error_class),
            fail_open=bool(timed_out or error_class),
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("shadow skill.turn telemetry emit failed: {}", type(exc).__name__)
    if log_path:
        _enqueue_write(lambda: engine.write_record(rec, log_path))


async def observe_turn(
    engine: Any, ctx: ShadowTurnCtx, *, legacy_plan: Any, legacy_source: str, legacy_ms: float,
    timeout_ms: int, log_path: str | None,
) -> None:
    """Never raises. ``plan_turn_semantic`` is deliberately not called (SG-P4)."""
    try:
        await asyncio.to_thread(
            _observe_sync, engine, ctx, legacy_plan, legacy_source, legacy_ms, timeout_ms, log_path,
        )
    except Exception:  # noqa: BLE001
        logger.exception("skill shadow observation failed; legacy plan unaffected")
