"""One decision-model specialist assignment, shared by spawn and DAG nodes.

The decision model always picks; the agent the caller named is only the fallback.
"""

import asyncio
from collections.abc import Sequence
from typing import Any

from raven.agent.decision_model import select_specialist_with_decision_model
from raven.agent.subagent.builtin_agents import GENERIC_AGENT
from raven.agent.subagent.coding_scoreboard import CODING_AGENTS, classify_coding_task, select_coding_agent


async def assign_specialist(
    binding: Any, *, kind: str, call_id: str, requested: str | None, task_text: str,
    roster_text: str, names: Sequence[str],
) -> str | None:
    """The decision model's agent, else ``requested``, else the generic agent, else ``None``."""
    requested = None if requested in (None, "", "auto") else requested
    try:
        chosen = await select_specialist_with_decision_model(binding, task_text, roster_text, names)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        chosen = None
    if chosen is not None and chosen in names:
        if chosen in CODING_AGENTS and classify_coding_task(task_text) is not None:
            try:
                picked = await asyncio.to_thread(select_coding_agent, task_text, list(names))
            except (OSError, ValueError, TypeError, AttributeError):
                picked = None
            return picked or chosen
        return chosen
    if requested is not None:
        return requested
    return GENERIC_AGENT if GENERIC_AGENT in names else None
