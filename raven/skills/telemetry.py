"""Nonblocking, fail-open, zero-PII structured JSONL telemetry for skill events.

Appends ``skill.turn`` and ``skill.gate`` rows to the dedicated daily stream
``{telemetry_dir}/skill-events-YYYY-MM-DD.jsonl`` via a bounded background
writer thread so disk I/O never stalls the event loop and ``usage-*.jsonl``
LLM billing collectors are never polluted.
"""

from __future__ import annotations

import json
import queue
import re
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

_QUEUE_MAX = 256
_WRITE_Q: "queue.Queue[tuple[Path, str]]" = queue.Queue(maxsize=_QUEUE_MAX)
_writer_lock = threading.Lock()
_writer: threading.Thread | None = None

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:[/\\]+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._:@-]")
_SAFE_ENUM_RE = re.compile(r"[^A-Za-z0-9._-]")
_MAX_ID_LEN = 96


def _telemetry_path() -> Path:
    from raven.token_wise import usage_context
    from raven.token_wise.usage_tracker import _default_telemetry_dir

    base = Path(usage_context.telemetry_dir() or _default_telemetry_dir())
    return base / f"skill-events-{date.today().isoformat()}.jsonl"


def _sanitize_identifier(raw: Any, *, allow_scope: bool = False) -> str:
    text = _CTRL_RE.sub("", str(raw or "")).strip()
    if not text:
        return "unknown"
    text = _DRIVE_PREFIX_RE.sub("", text).replace("\\", "/")
    parts = [p for p in text.split("/") if p and p not in (".", "..")]
    if not parts:
        return "unknown"
    if allow_scope and len(parts) == 2 and all(len(p) <= 48 for p in parts):
        scope = _SAFE_SEGMENT_RE.sub("_", parts[0]).strip("._-")
        slug = _SAFE_SEGMENT_RE.sub("_", parts[1]).strip("._-")
        if scope and slug:
            return f"{scope}/{slug}"[:_MAX_ID_LEN]
    leaf = _SAFE_SEGMENT_RE.sub("_", parts[-1]).strip("._-")
    return (leaf or "unknown")[:_MAX_ID_LEN]


def _sanitize_enum(raw: Any, *, default: str = "unknown") -> str:
    cleaned = _SAFE_ENUM_RE.sub("_", _CTRL_RE.sub("", str(raw or "")).strip()).strip("._-")
    return (cleaned or default)[:48]


def _writer_loop() -> None:
    while True:
        path, line = _WRITE_Q.get()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
        except Exception as exc:  # noqa: BLE001
            logger.warning("skill telemetry write failed: {}", type(exc).__name__)
        finally:
            _WRITE_Q.task_done()


def _ensure_writer() -> None:
    global _writer
    with _writer_lock:
        if _writer is None or not _writer.is_alive():
            _writer = threading.Thread(target=_writer_loop, name="skill-telemetry-writer", daemon=True)
            _writer.start()


def flush(timeout: float = 5.0) -> None:
    """Block until queued skill-event writes have been drained (for tests and shutdown)."""
    done = threading.Event()

    def _join() -> None:
        _WRITE_Q.join()
        done.set()

    t = threading.Thread(target=_join, daemon=True)
    t.start()
    done.wait(timeout)


def _emit_event(event: str, payload: dict[str, Any]) -> None:
    row = {"event": event, "ts": datetime.now(timezone.utc).isoformat(), **payload}
    try:
        path = _telemetry_path()
        line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
        _ensure_writer()
        _WRITE_Q.put_nowait((path, line))
    except queue.Full:
        logger.debug("{} telemetry dropped: queue full", event)
    except Exception as exc:  # noqa: BLE001
        logger.warning("{} telemetry enqueue failed: {}", event, type(exc).__name__)


def record_skill_turn(
    *,
    engine: str,
    full_injected: list[str],
    full_sources: dict[str, str] | list[str],
    anchor_count: int,
    candidate_count: int,
    delta_tokens: int,
    degraded: bool = False,
    fail_open: bool = False,
) -> None:
    """Enqueue a zero-PII ``skill.turn`` record to the daily skill-events JSONL; never raises."""
    if isinstance(full_sources, dict):
        sources_payload: dict[str, str] | list[str] = {
            _sanitize_identifier(k, allow_scope=True): _sanitize_enum(v)
            for k, v in full_sources.items()
        }
    else:
        sources_payload = [_sanitize_enum(s) for s in full_sources]
    _emit_event(
        "skill.turn",
        {
            "engine": _sanitize_enum(engine),
            "full_injected": [_sanitize_identifier(s, allow_scope=True) for s in full_injected],
            "full_sources": sources_payload,
            "anchor_count": int(anchor_count),
            "candidate_count": int(candidate_count),
            "delta_tokens": int(delta_tokens),
            "degraded": bool(degraded),
            "fail_open": bool(fail_open),
        },
    )


def record_skill_gate(
    *,
    tool_name: str,
    required_skills: list[str],
    outcome: str,
    missing_skills: list[str],
) -> None:
    """Enqueue a zero-PII ``skill.gate`` record to the daily skill-events JSONL; never raises."""
    _emit_event(
        "skill.gate",
        {
            "tool_name": _sanitize_identifier(tool_name, allow_scope=False),
            "required_skills": [_sanitize_identifier(s, allow_scope=False) for s in required_skills],
            "outcome": _sanitize_enum(outcome),
            "missing_skills": [_sanitize_identifier(s, allow_scope=False) for s in missing_skills],
        },
    )
