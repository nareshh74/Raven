"""One decision-model specialist assignment, shared by spawn and DAG nodes.

Only automatic requests consult the decision model.
Every assignment writes one structured log line and one row in the telemetry usage jsonl.
"""

import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from raven.agent.decision_model import select_specialist_with_decision_model
from raven.agent.subagent.builtin_agents import GENERIC_AGENT
from raven.agent.subagent.pool_balancer import (
    AUTO_SUBAGENTS,
    CODING_POOL_DESCRIPTION,
    CODING_POOL_NAME,
    Lease,
    get_coding_pool_balancer,
)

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


@dataclass(frozen=True)
class Assignment:
    target: str | None
    row: dict[str, Any]

    def dispatch(self, groups: dict[str, str]) -> tuple[str | None, Lease | None]:
        """Reserve capacity and record the actual routing decision."""
        target, lease, panic, cooled = self.target, None, False, False
        mode = self.row["outcome"]
        if target == CODING_POOL_NAME and groups:
            lease, panic = get_coding_pool_balancer().reserve(groups)
            target, mode = lease.harness, "pool_auto"
        elif target in groups:
            lease, cooled = get_coding_pool_balancer().reserve_pinned(target, groups[target])
        if mode not in {"explicit", "pinned", "pool_auto"}:
            mode = "decision_auto"
        picked = self.row["decision_pick"] or self.target
        record_assignment({**self.row, "final_agent": target, "selection_mode": mode,
            "coding": {"category": None, "heuristic_pick": None, "overridden": mode == "pool_auto" and picked != target,
                       "from": picked if lease else None, "to": target if lease else None,
                       "pool": CODING_POOL_NAME if lease else None, "panic_fallback": panic,
                       "cooled_override": cooled}})
        return target, lease


def _reason(info: dict, chosen: str | None) -> str:
    raw = info.get("fallback_reason")
    if raw is None:
        return "invalid" if chosen is not None else "error"
    if raw in ("timeout", "circuit_open"):
        return raw
    return "invalid" if raw == "invalid_output" else "error"


def _collapse_roster_text(roster_text: str, groups: dict[str, str], virtual: str) -> str:
    if "\n" in roster_text:
        kept = [
            line for line in roster_text.splitlines()
            if not any(
                line.lstrip().startswith((f"- {name} ", f"- {name}(", f"- {name}:", f"{name}:", f"{name} [", f"{name} ("))
                or line.strip() == name
                for name in groups
            )
        ]
        return "\n".join([*kept, virtual])
    kept = [
        part for part in (p.strip() for p in roster_text.split(";"))
        if part and not any(part == name or part.startswith((f"{name} [", f"{name} (", f"{name}:")) for name in groups)
    ]
    return "; ".join([*kept, virtual])


async def assign_specialist(
    binding: Any, *, kind: str, call_id: str, requested: str | None, task_text: str,
    roster_text: str, names: Sequence[str], groups: dict[str, str] | None = None,
    pinned: str | None = None,
) -> Assignment:
    """Resolve the semantic role without acquiring a lease."""
    groups = groups or {}
    if pinned or (requested not in AUTO_SUBAGENTS and requested in names):
        return Assignment(pinned or requested, {
            "kind": kind, "call_id": call_id, "caller_requested_agent": requested,
            "decision_model": None, "outcome": "pinned" if pinned else "explicit", "fallback_reason": None,
            "decision_pick": None, "confidence": None, "latency_ms": 0,
            "flag": "instance_pinned" if pinned else _flag(requested),
        })
    candidates = names
    if len(groups) >= 2:
        candidates = [name for name in names if name not in groups] + [CODING_POOL_NAME]
        from raven.agent.subagent.backends import AgentMeta, format_agent_listing

        virtual = format_agent_listing([AgentMeta(CODING_POOL_NAME, CODING_POOL_DESCRIPTION, False, True)])
        roster_text = _collapse_roster_text(roster_text, groups, virtual)
    info: dict = {}
    started = time.monotonic()
    error = False
    try:
        chosen = await select_specialist_with_decision_model(binding, task_text, roster_text, candidates, info=info) if binding else None
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        chosen = None
        error = True
    latency = info.get("latency_ms")
    if latency is None:
        latency = round((time.monotonic() - started) * 1000, 2)
    valid = chosen in candidates or (chosen is not None and chosen in groups)
    reason = None if valid else "error" if error else _reason(info, chosen)
    if groups and (requested == CODING_POOL_NAME or chosen == CODING_POOL_NAME or chosen in groups or not valid):
        final = CODING_POOL_NAME
    else:
        final = chosen if valid else GENERIC_AGENT if GENERIC_AGENT in names else None
    outcome = "routed" if valid else "fallback_default"
    return Assignment(final, {
        "kind": kind, "call_id": call_id, "caller_requested_agent": requested,
        "decision_model": info.get("model"), "outcome": outcome, "fallback_reason": reason,
        "decision_pick": chosen, "confidence": info.get("confidence"), "latency_ms": latency,
        "flag": _flag(requested if requested not in AUTO_SUBAGENTS else None),
    })
