"""Route coding tasks and record subagent outcomes in the local scoreboard."""

import json
import math
import os
import re
from pathlib import Path
from typing import Any

from raven.agent.subagent.probe_state import default_state_path
from raven.home import raven_home
from raven.utils.atomic_io import atomic_update

CODING_AGENTS = frozenset({"Raven-Code", "Claude Code", "Codex", "GitHub Copilot", "DSH", "Hermes Agent"})
_HERMES_CATEGORIES = ("devops_scripting", "general_coding", "python_backend")

_CATEGORY_PATTERNS = (
    ("bugfix_debugging", r"\b(?:bug(?:fix)?s?|debug\w*|regressions?|root[- ]cause|failing tests?|race conditions?)\b"),
    ("refactor_architecture", r"\b(?:refactor\w*|restructur\w*|migrat\w*|module boundaries|type hints?)\b"),
    ("devops_scripting", r"\b(?:devops|ci(?:/cd)?|docker\w*|wsl|deploy\w*|automat\w*|(?:ba)?sh|powershell|cli)\b"),
    ("frontend_ui", r"\b(?:front[- ]?end|react|typescript|javascript|css|html|web ui|tui|ui components?)\b"),
    ("python_backend", r"\b(?:python|back[- ]?end|apis?|fastapi|django|flask|data pipelines?|async(?:io)?)\b"),
)
_NON_CODING = re.compile(
    r"\b(?:read[- ]only|without (?:writing|changing|editing|modifying) (?:any )?(?:code|files)|"
    r"(?:no|do not make) (?:code|file) changes|(?:research|market) reports?|"
    r"(?:draft|write|edit|publish) (?:\w+ ){0,3}(?:blog posts?|e-?mails?|(?:youtube|video) scripts?))\b"
)
_INSPECTION = re.compile(
    r"^(?:please\s+)?(?:(?:pr|code)\s+)?(?:research|review|inspect|audit|explain|summari[sz]e|read|analy[sz]e)\b"
)
_CHANGE = re.compile(r"\b(?:add|build|fix|implement|patch|refactor|write)\b")
_CODING = re.compile(
    r"\b(?:cod(?:e|ing|ebase)|program(?:ming)?|tests?|algorithms?|software|implement\w*|"
    r"crash\w*|errors?|exceptions?|endpoints?|functions?|methods?|classes?|modules?|handlers?|"
    r"\w+\.(?:py|tsx?|jsx?|ps1|go|rs|java))\b"
)
_SPECIALIST = re.compile(r"\b(?:visual design|e-?mails?|calendar|blog(?: posts?)?|marketing|youtube|videos?|trading)\b")
_QUOTA = re.compile(r"\b(?:429|402|quota|rate[-_\s]*limit\w*|usage[-_\s]*limit\w*|exhausted|credits?)\b", re.I)


def classify_coding_task(task_text: str) -> str | None:
    """Return a scoreboard category only when the task looks like coding work."""
    task = task_text.casefold().strip()
    if _NON_CODING.search(task):
        return None
    lines = [line.strip() for line in task.splitlines() if line.strip()]
    if lines and all(_INSPECTION.match(line) for line in lines[:2]) and not _CHANGE.search(task):
        return None
    if _INSPECTION.match(task) and not _CHANGE.search(task):
        return None
    categories = [category for category, pattern in _CATEGORY_PATTERNS if re.search(pattern, task)]
    coding = _CODING.search(task)
    if _SPECIALIST.search(task) and not (_CHANGE.search(task) and (categories or coding)):
        return None
    if re.search(r"\bfix\b", task) and (categories or coding):
        return "bugfix_debugging"
    if categories:
        return categories[0]
    return "general_coding" if coding or re.search(r"\bscripts?\b", task) else None


def _stats_path(path: Path | None) -> Path:
    default = raven_home() / "workspace/agent_memory/coding-agent-stats.json"
    return Path(path or os.environ.get("RAVEN_CODING_STATS_PATH") or default).expanduser()


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_num(value: Any, default: float) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _as_int(value: Any, default: int) -> int:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else default


def _read_json(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _unhealthy_agents(path: Path) -> set[str]:
    verdicts = _read_json(path).get("verdicts")
    if not isinstance(verdicts, list):
        return set()
    latest: dict[str, tuple[float, object]] = {}
    for row in verdicts:
        if not isinstance(row, dict):
            continue
        name, tested = row.get("name"), row.get("testedAtMs", 0)
        if (
            isinstance(name, str)
            and name in CODING_AGENTS
            and isinstance(tested, (int, float))
            and not isinstance(tested, bool)
            and (name not in latest or float(tested) >= latest[name][0])
        ):
            latest[name] = (float(tested), row.get("ok"))
    return {name for name, (_, ok) in latest.items() if ok is False}


def select_coding_agent(
    task_text: str,
    enabled_agents: list[str],
    *,
    stats_path: Path | None = None,
    probe_state_path: Path | None = None,
) -> str | None:
    """Rank healthy, eligible coding agents with cold start followed by EWMA/UCB."""
    category = classify_coding_task(task_text)
    if category is None:
        return None
    stats = _read_json(_stats_path(stats_path))
    probe_path = Path(probe_state_path or os.environ.get("RAVEN_CODING_PROBE_STATE_PATH") or default_state_path())
    unhealthy = _unhealthy_agents(probe_path.expanduser())
    agents = _as_dict(stats.get("agents"))
    primary = []
    fallback = []
    for name in dict.fromkeys(enabled_agents):
        if name not in CODING_AGENTS or name in unhealthy:
            continue
        meta = _as_dict(agents.get(name))
        hermes = name == "Hermes Agent"
        eligible = meta.get("eligible_categories")
        if not isinstance(eligible, (list, tuple, set)):
            eligible = _HERMES_CATEGORIES if hermes else (category,)
        if category in eligible:
            primary.append(name)
        elif meta.get("fallback_coding", hermes):
            fallback.append(name)
    candidates = primary or fallback
    if not candidates:
        return None

    category_stats = _as_dict(_as_dict(stats.get("categories")).get(category))
    dispatches = _as_int(stats.get("total_dispatches"), 0)
    cold_start_min = max(0, _as_int(stats.get("cold_start_min_attempts"), 2))
    total_attempts = sum(_as_int(_as_dict(category_stats.get(name)).get("attempts"), 0) for name in candidates)
    ucb_c = max(0.0, _as_num(stats.get("ucb_c"), 0.10))

    def rank(name: str) -> tuple[float, ...]:
        meta = _as_dict(agents.get(name))
        row = _as_dict(category_stats.get(name))
        attempts = _as_int(row.get("attempts"), 0)
        last_used = max(_as_int(row.get("last_used_seq"), 0), _as_int(meta.get("last_used_seq"), 0))
        cooling = dispatches < _as_int(meta.get("cooldown_until_seq"), 0)
        if attempts < cold_start_min and not cooling:
            return (0, attempts, _as_int(meta.get("global_attempts"), 0), last_used)
        win_rate = (_as_num(row.get("successes"), 0.0) + 1) / (attempts + 2)
        bonus = ucb_c * math.sqrt(math.log(total_attempts + 1) / (attempts + 1))
        score = 0.7 * _as_num(row.get("ewma_score"), 0.5) + 0.3 * win_rate + bonus - (0.35 if cooling else 0)
        return (1, -round(score, 4), last_used)

    return min(candidates, key=rank)


def record_coding_outcome(
    agent_name: str,
    task_text: str,
    ok: bool,
    error_text: str | None = None,
    *,
    stats_path: Path | None = None,
) -> None:
    """Apply one completed coding outcome without losing concurrent updates."""
    category = classify_coding_task(task_text)
    if agent_name not in CODING_AGENTS or category is None:
        return
    quota_error = not ok and bool(_QUOTA.search(error_text or ""))

    def update(current: str | None) -> tuple[str, None]:
        if current is None:
            stats: dict[str, Any] = {"version": 1}
        else:
            parsed = json.loads(current)
            if not isinstance(parsed, dict):
                raise ValueError("coding-agent-stats.json root must be a JSON object")
            stats = parsed
        alpha = min(1.0, max(0.0, _as_num(stats.get("ewma_alpha"), 0.3)))
        cooldown_span = max(0, _as_int(stats.get("cooldown_dispatches"), 3))
        seq = stats["total_dispatches"] = _as_int(stats.get("total_dispatches"), 0) + 1
        agents = stats["agents"] = _as_dict(stats.get("agents"))
        meta = agents[agent_name] = _as_dict(agents.get(agent_name))
        categories = stats["categories"] = _as_dict(stats.get("categories"))
        cat_rows = categories[category] = _as_dict(categories.get(category))
        row = cat_rows[agent_name] = _as_dict(cat_rows.get(agent_name))
        row["last_used_seq"] = meta["last_used_seq"] = seq
        if quota_error:
            row["quota_failures"] = _as_int(row.get("quota_failures"), 0) + 1
            meta["global_quota_failures"] = _as_int(meta.get("global_quota_failures"), 0) + 1
            meta["cooldown_until_seq"] = seq + cooldown_span
        else:
            row["attempts"] = _as_int(row.get("attempts"), 0) + 1
            meta["global_attempts"] = _as_int(meta.get("global_attempts"), 0) + 1
            row["ewma_score"] = round(alpha * int(ok) + (1.0 - alpha) * _as_num(row.get("ewma_score"), 0.5), 4)
            if ok:
                row["successes"] = _as_num(row.get("successes"), 0.0) + 1.0
                meta["global_successes"] = _as_num(meta.get("global_successes"), 0.0) + 1.0
            else:
                row["rework_requests"] = _as_int(row.get("rework_requests"), 0) + 1
        return json.dumps(stats, indent=2) + "\n", None

    atomic_update(_stats_path(stats_path), update)
