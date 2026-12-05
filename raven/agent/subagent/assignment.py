"""One decision-model specialist assignment, shared by spawn and DAG nodes.

The decision model always picks; the agent the caller named is only the fallback.
Every assignment writes one structured log line and one row in the telemetry usage jsonl.
"""

import asyncio
import json
import time
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from raven.agent.decision_model import select_specialist_with_decision_model
from raven.agent.subagent.builtin_agents import GENERIC_AGENT
from raven.agent.subagent.coding_scoreboard import CODING_AGENTS, classify_coding_task, select_coding_agent

EVENT = "subagent.assignment"


def _telemetry_path() -> Path:
    from raven.token_wise import usage_context
    from raven.token_wise.usage_tracker import _default_telemetry_dir

    base = Path(usage_context.telemetry_dir() or _default_telemetry_dir())
    return base / f"usage-{date.today().isoformat()}.jsonl"


def record_assignment(row: dict[str, Any]) -> None:
    """Log the row and append it to the telemetry usage jsonl; never raises."""
    row = {"event": EVENT, "ts": datetime.now(timezone.utc).isoformat(), **row}
    try:
        logger.bind(**row).info(
            "{} kind={} id={} outcome={} requested={} pick={} final={} overridden={} latency_ms={}",
            EVENT, row["kind"], row["call_id"], row["outcome"], row["caller_requested_agent"],
            row["decision_pick"], row["final_agent"], row["coding"]["overridden"], row["latency_ms"],
        )
        path = _telemetry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("{} record failed: {}", EVENT, exc)


def _flag(requested: str | None) -> str:
    if requested is None:
        return "none"
    from raven.agent.subagent.delegate import current_delegate

    table = current_delegate()
    return "worker_label" if table and requested in table else "user_named"


def record_pinned(*, kind: str, call_id: str, agent: str, requested: str | None) -> None:
    record_assignment({
        "kind": kind, "call_id": call_id, "caller_requested_agent": requested,
        "decision_model": None, "outcome": "pinned", "fallback_reason": None,
        "decision_pick": None, "confidence": None, "latency_ms": 0,
        "coding": {"category": None, "heuristic_pick": None, "overridden": False,
                   "from": None, "to": None},
        "final_agent": agent, "flag": "instance_pinned",
    })


def _reason(info: dict, chosen: str | None) -> str:
    raw = info.get("fallback_reason")
    if raw is None:
        return "invalid" if chosen is not None else "error"
    if raw in ("timeout", "circuit_open"):
        return raw
    return "invalid" if raw == "invalid_output" else "error"


async def assign_specialist(
    binding: Any, *, kind: str, call_id: str, requested: str | None, task_text: str,
    roster_text: str, names: Sequence[str], named: str | None = None,
) -> str | None:
    """The decision model's agent, else ``requested``, else the generic agent, else ``None``.

    ``named`` is what the caller literally wrote, kept for the log when it was not a roster name.
    """
    requested = None if requested in (None, "", "auto") else requested
    named = named if named not in ("", "auto") else None
    info: dict = {}
    started = time.monotonic()
    error = False
    try:
        chosen = await select_specialist_with_decision_model(binding, task_text, roster_text, names, info=info)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        chosen = None
        error = True
    latency = info.get("latency_ms")
    if latency is None:
        latency = round((time.monotonic() - started) * 1000, 2)
    coding = {"category": None, "heuristic_pick": None, "overridden": False, "from": None, "to": None}
    valid = chosen is not None and chosen in names
    final: str | None
    if valid:
        final = chosen
        if chosen in CODING_AGENTS:
            coding["category"] = classify_coding_task(task_text)
            if coding["category"] is not None:
                try:
                    picked = await asyncio.to_thread(select_coding_agent, task_text, list(names))
                except (OSError, ValueError, TypeError, AttributeError):
                    picked = None
                coding["heuristic_pick"] = picked
                if picked and picked != chosen:
                    coding.update(overridden=True, **{"from": chosen, "to": picked})
                    final = picked
        outcome, reason = "routed", None
    else:
        reason = "error" if error else _reason(info, chosen)
        if requested is not None:
            final, outcome = requested, "fallback_requested"
        else:
            final = GENERIC_AGENT if GENERIC_AGENT in names else None
            outcome = "fallback_default"
    record_assignment({
        "kind": kind, "call_id": call_id, "caller_requested_agent": requested or named,
        "decision_model": info.get("model"), "outcome": outcome, "fallback_reason": reason,
        "decision_pick": chosen, "confidence": info.get("confidence"), "latency_ms": latency,
        "coding": coding, "final_agent": final, "flag": _flag(requested or named),
    })
    return final
