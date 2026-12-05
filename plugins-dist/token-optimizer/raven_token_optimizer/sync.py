"""Canonical Raven telemetry rollup and alexgreensh/token-optimizer trends.db sync."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_TRENDS_DB = (
    Path.home()
    / ".claude"
    / "plugins"
    / "data"
    / "token-optimizer-alexgreensh-token-optimizer"
    / "data"
    / "trends.db"
)
DEFAULT_LEDGER_DB = Path.home() / ".raven" / "token-optimizer" / "rollup_ledger.sqlite3"
DEFAULT_TELEMETRY_DIR = Path.home() / ".raven" / "telemetry"
DEFAULT_SESSIONS_DIR = Path.home() / ".raven" / "workspace" / "sessions"
DEFAULT_ESTIMATED_USD_PER_MTOK = 3.0

# Bump when the aggregate rebuild changes; sessions' dates are rebuilt once on upgrade.
_AGGREGATE_VERSION = "3"

_RAVEN_NAMESPACE = uuid.UUID("a3f0a4b8-5e2a-4c36-9f67-86a4c2a49b10")

_LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS synced_sessions (
    session_key TEXT PRIMARY KEY,
    session_uuid TEXT NOT NULL,
    last_activity_day TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    api_calls INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    fingerprint TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_savings_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backfill_key TEXT UNIQUE NOT NULL,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    tokens_saved INTEGER NOT NULL DEFAULT 0,
    cost_saved_usd REAL NOT NULL DEFAULT 0.0,
    session_id TEXT NOT NULL,
    session_uuid TEXT NOT NULL,
    detail TEXT,
    model TEXT,
    synced_to_trends INTEGER NOT NULL DEFAULT 0
);
"""

_MINIMAL_TRENDS_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    jsonl_path TEXT UNIQUE,
    date TEXT NOT NULL,
    project TEXT,
    duration_minutes REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    message_count INTEGER,
    api_calls INTEGER,
    cache_hit_rate REAL,
    cache_create_1h_tokens INTEGER DEFAULT 0,
    cache_create_5m_tokens INTEGER DEFAULT 0,
    cache_ttl_scanned INTEGER DEFAULT 0,
    avg_call_gap_seconds REAL,
    max_call_gap_seconds REAL,
    p95_call_gap_seconds REAL,
    skills_json TEXT,
    subagents_json TEXT,
    tool_calls_json TEXT,
    model_usage_json TEXT,
    all_model_usage_json TEXT,
    model_usage_breakdown_json TEXT,
    version TEXT,
    slug TEXT,
    topic TEXT,
    collected_at TEXT,
    quality_score REAL,
    quality_grade TEXT,
    stale_waste_tokens INTEGER DEFAULT 0,
    session_uuid TEXT,
    is_sidechain INTEGER DEFAULT 0,
    sidechain_reason TEXT,
    reported_input_tokens INTEGER,
    reported_output_tokens INTEGER,
    reported_model_usage_json TEXT,
    daily_usage_json TEXT,
    origin TEXT,
    cost_usd REAL,
    cost_source TEXT,
    credits REAL,
    platform TEXT,
    incomplete INTEGER DEFAULT 0,
    usage_parser_version INTEGER,
    first_activity_day TEXT,
    last_activity_day TEXT,
    transcript_mtime REAL,
    parent_daily_usage_json TEXT,
    daily_calls_json TEXT,
    daily_metrics_json TEXT
);

CREATE TABLE IF NOT EXISTS savings_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    tokens_saved INTEGER DEFAULT 0,
    cost_saved_usd REAL DEFAULT 0.0,
    session_id TEXT,
    session_uuid TEXT,
    detail TEXT,
    model TEXT,
    unjoinable INTEGER DEFAULT 0,
    origin TEXT,
    pause_key TEXT,
    backfill_key TEXT
);
"""


def session_uuid_for(session_key: str) -> str:
    """Return a deterministic UUIDv5 for a Raven session_key."""
    return str(uuid.uuid5(_RAVEN_NAMESPACE, f"raven:{session_key}"))


def resolve_trends_db_path(configured: str | Path | None = None) -> Path:
    if configured:
        return Path(configured).expanduser()
    env_override = os.environ.get("TOKEN_OPTIMIZER_TRENDS_DB", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return DEFAULT_TRENDS_DB


def resolve_ledger_db_path(configured: str | Path | None = None) -> Path:
    if configured:
        return Path(configured).expanduser()
    env_override = os.environ.get("RAVEN_TOKEN_OPTIMIZER_LEDGER_DB", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return DEFAULT_LEDGER_DB


def resolve_telemetry_dir(configured: str | Path | None = None) -> Path:
    if configured:
        return Path(configured).expanduser()
    env_override = os.environ.get("RAVEN_TELEMETRY_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return DEFAULT_TELEMETRY_DIR


def resolve_sessions_dir(configured: str | Path | None = None) -> Path:
    if configured:
        return Path(configured).expanduser()
    return DEFAULT_SESSIONS_DIR


def _open_sqlite(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _parse_iso_ts(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _day_from_ts(ts: datetime | None, fallback_day: str) -> str:
    if ts is not None:
        return ts.strftime("%Y-%m-%d")
    return fallback_day


_SONNET_LEGACY_RE = re.compile(
    r"(?:^|[^0-9])(?:4[-._]?6|4[-._]?5|4[-._]?0|4|3[-._]?7|3[-._]?5|3)(?:[^0-9]|$)"
)


def _normalize_model_name(model_id: Any) -> str | None:
    """Mirror upstream ``_normalize_model_name`` so model_daily buckets match."""
    if not isinstance(model_id, str) or not model_id or model_id.startswith("<"):
        return None
    m = model_id.lower()
    if "fable" in m:
        return "fable"
    if "opus" in m:
        return "opus"
    if "sonnet" in m:
        return "sonnet_legacy" if _SONNET_LEGACY_RE.search(m) else "sonnet"
    if "haiku" in m:
        return "haiku"
    return model_id


def _estimate_model_cost(
    model: str,
    fresh_input: int,
    output_tokens: int,
    cache_read: int,
    cache_write: int,
) -> float:
    """Estimate cost using Raven's pricing helper when available, else 0.0."""
    try:
        from raven.token_wise.pricing import estimate_cost_usd

        est = estimate_cost_usd(
            model,
            fresh_input,
            output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )
        if isinstance(est, (int, float)) and est >= 0:
            return float(est)
    except Exception:
        pass
    return 0.0


def _compute_quality(cache_hit_rate: float, api_calls: int) -> tuple[float, str]:
    """Derive a bounded 0-100 quality score and letter grade."""
    if api_calls <= 0:
        return 75.0, "C"
    score = round(min(100.0, max(35.0, 50.0 + cache_hit_rate * 50.0)), 1)
    if score >= 90.0:
        grade = "A"
    elif score >= 80.0:
        grade = "B"
    elif score >= 70.0:
        grade = "C"
    elif score >= 60.0:
        grade = "D"
    else:
        grade = "F"
    return score, grade


@dataclass
class _SessionRollup:
    session_key: str
    root_session_key: str | None = None
    project: str = "raven"
    timestamps: list[datetime] = field(default_factory=list)
    fresh_input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output_tokens: int = 0
    api_calls: int = 0
    message_count: int = 0
    cost_usd: float = 0.0
    tool_calls: dict[str, int] = field(default_factory=dict)
    daily_usage: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    daily_calls: dict[str, int] = field(default_factory=dict)
    daily_cost: dict[str, float] = field(default_factory=dict)
    daily_tools: dict[str, dict[str, int]] = field(default_factory=dict)
    daily_messages: dict[str, int] = field(default_factory=dict)
    model_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)
    slug: str | None = None
    topic: str | None = None
    transcript_mtime: float | None = None

    def add_usage(
        self,
        *,
        day: str,
        ts: datetime | None,
        model: str,
        fresh_input: int,
        cache_read: int,
        cache_write: int,
        output_tokens: int,
        cost_usd: float | None,
    ) -> None:
        if ts is not None:
            self.timestamps.append(ts)
        self.fresh_input += fresh_input
        self.cache_read += cache_read
        self.cache_write += cache_write
        self.output_tokens += output_tokens
        self.api_calls += 1
        self.daily_calls[day] = self.daily_calls.get(day, 0) + 1

        if cost_usd is not None and cost_usd >= 0:
            call_cost = float(cost_usd)
        else:
            call_cost = _estimate_model_cost(
                model, fresh_input, output_tokens, cache_read, cache_write
            )
        self.cost_usd += call_cost
        self.daily_cost[day] = self.daily_cost.get(day, 0.0) + call_cost

        day_models = self.daily_usage.setdefault(day, {})
        bucket = day_models.setdefault(
            model,
            {
                "fresh_input": 0,
                "cache_read": 0,
                "cache_create": 0,
                "cache_create_1h": 0,
                "cache_create_5m": 0,
                "output": 0,
            },
        )
        bucket["fresh_input"] += fresh_input
        bucket["cache_read"] += cache_read
        bucket["cache_create"] += cache_write
        bucket["cache_create_5m"] += cache_write
        bucket["output"] += output_tokens

        mb = self.model_breakdown.setdefault(
            model,
            {
                "fresh_input": 0,
                "cache_read": 0,
                "cache_create": 0,
                "cache_create_1h": 0,
                "cache_create_5m": 0,
                "output": 0,
            },
        )
        mb["fresh_input"] += fresh_input
        mb["cache_read"] += cache_read
        mb["cache_create"] += cache_write
        mb["cache_create_5m"] += cache_write
        mb["output"] += output_tokens

    def add_tool_call(self, *, day: str, ts: datetime | None, name: str) -> None:
        if ts is not None:
            self.timestamps.append(ts)
        self.tool_calls[name] = self.tool_calls.get(name, 0) + 1
        dt = self.daily_tools.setdefault(day, {})
        dt[name] = dt.get(name, 0) + 1


def _scan_session_metadata(
    sessions_dir: Path, *, include_topic: bool = False
) -> dict[str, dict[str, Any]]:
    """Collect lightweight metadata (message count, mtime, project, topic) from Raven session JSONLs."""
    meta: dict[str, dict[str, Any]] = {}
    if not sessions_dir.is_dir():
        return meta
    for jf in sessions_dir.rglob("*.jsonl"):
        # Skip subagent node transcripts when deriving top-level session keys
        if "subagents" in jf.parts:
            continue
        try:
            rel = jf.relative_to(sessions_dir)
            st = jf.stat()
        except OSError:
            continue
        channel = rel.parts[0] if len(rel.parts) > 1 else "raven"
        stem = jf.stem
        key = f"{channel}:{stem}" if ":" not in stem else stem
        msg_count = 0
        topic: str | None = None
        project = channel
        try:
            with jf.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("_type") == "metadata":
                        if isinstance(obj.get("key"), str) and obj["key"].strip():
                            key = obj["key"].strip()
                        md = obj.get("metadata")
                        if isinstance(md, dict):
                            if (
                                include_topic
                                and isinstance(md.get("title"), str)
                                and md["title"].strip()
                            ):
                                topic = md["title"].strip()[:160]
                            if isinstance(md.get("workdir"), str) and md["workdir"].strip():
                                project = Path(md["workdir"]).name or project
                    elif obj.get("role") in ("user", "assistant"):
                        msg_count += 1
                        if include_topic and topic is None and obj.get("role") == "user":
                            content = obj.get("content")
                            if isinstance(content, str) and content.strip():
                                topic = content.strip().splitlines()[0][:160]
        except OSError:
            continue
        meta[key] = {
            "message_count": msg_count,
            "topic": topic,
            "project": project,
            "transcript_mtime": st.st_mtime,
            "slug": stem,
        }
    return meta


def _session_keys_in_files(files: list[Path]) -> set[str]:
    keys: set[str] = set()
    for uf in files:
        fallback_day = uf.stem.removeprefix("usage-")
        try:
            with uf.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    skey = str(
                        row.get("session_key")
                        or row.get("root_session_key")
                        or f"raven:{fallback_day}"
                    ).strip()
                    keys.add(skey or f"raven:{fallback_day}")
        except OSError:
            continue
    return keys


def collect_raven_sessions(
    *,
    telemetry_dir: Path | None = None,
    sessions_dir: Path | None = None,
    days: int | None = None,
    include_topic: bool = False,
) -> dict[str, _SessionRollup]:
    """Parse Raven usage-*.jsonl telemetry and enrich with session JSONL metadata.

    With ``days``, sessions active in the window are selected, but their usage is
    aggregated across ALL telemetry files so lifetime totals stay complete.
    """
    tel_dir = telemetry_dir or resolve_telemetry_dir()
    sess_dir = sessions_dir or resolve_sessions_dir()
    rollups: dict[str, _SessionRollup] = {}

    if tel_dir.is_dir():
        usage_files = sorted(tel_dir.glob("usage-*.jsonl"))
        only_keys: set[str] | None = None
        if days is not None and days > 0:
            cutoff = (datetime.now().astimezone().date() - timedelta(days=int(days) - 1)).isoformat()
            only_keys = _session_keys_in_files(
                [f for f in usage_files if f.stem.removeprefix("usage-") >= cutoff]
            )
        for uf in usage_files:
            fallback_day = uf.stem.removeprefix("usage-")
            if len(fallback_day) != 10:
                fallback_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            try:
                with uf.open("r", encoding="utf-8", errors="replace") as handle:
                    for raw_line in handle:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(row, dict):
                            continue
                        skey = str(
                            row.get("session_key")
                            or row.get("root_session_key")
                            or f"raven:{fallback_day}"
                        ).strip()
                        if not skey:
                            skey = f"raven:{fallback_day}"
                        if only_keys is not None and skey not in only_keys:
                            continue
                        rollup = rollups.get(skey)
                        if rollup is None:
                            rollup = _SessionRollup(
                                session_key=skey,
                                root_session_key=(
                                    str(row["root_session_key"]).strip()
                                    if isinstance(row.get("root_session_key"), str)
                                    and row["root_session_key"].strip()
                                    else None
                                ),
                                project=(skey.split(":", 1)[0] if ":" in skey else "raven"),
                            )
                            rollups[skey] = rollup

                        ts = _parse_iso_ts(row.get("ts"))
                        day = _day_from_ts(ts, fallback_day)
                        if row.get("_type") == "tool_call":
                            tname = str(row.get("name") or "unknown").strip() or "unknown"
                            rollup.add_tool_call(day=day, ts=ts, name=tname)
                            continue

                        model = str(row.get("model") or "unknown").strip() or "unknown"
                        fresh_in = max(0, int(row.get("input_tokens") or 0))
                        cache_rd = max(0, int(row.get("cache_read_tokens") or 0))
                        cache_wr = max(0, int(row.get("cache_write_tokens") or 0))
                        out_tok = max(0, int(row.get("output_tokens") or 0))
                        raw_cost = row.get("cost_usd")
                        cost_val = float(raw_cost) if isinstance(raw_cost, (int, float)) else None
                        rollup.add_usage(
                            day=day,
                            ts=ts,
                            model=model,
                            fresh_input=fresh_in,
                            cache_read=cache_rd,
                            cache_write=cache_wr,
                            output_tokens=out_tok,
                            cost_usd=cost_val,
                        )
            except OSError:
                continue

    session_meta = _scan_session_metadata(sess_dir, include_topic=include_topic)
    for skey, meta in session_meta.items():
        rollup = rollups.get(skey)
        if rollup is None:
            continue
        rollup.message_count = max(rollup.message_count, int(meta.get("message_count") or 0))
        if meta.get("topic"):
            rollup.topic = str(meta["topic"])
        if meta.get("project"):
            rollup.project = str(meta["project"])
        if meta.get("slug"):
            rollup.slug = str(meta["slug"])
        if isinstance(meta.get("transcript_mtime"), (int, float)):
            rollup.transcript_mtime = float(meta["transcript_mtime"])

    return rollups


def record_savings_event(
    *,
    backfill_key: str,
    event_type: str,
    tokens_saved: int,
    session_id: str,
    detail: str,
    model: str | None = None,
    cost_saved_usd: float | None = None,
    ledger_db_path: Path | None = None,
    trends_db_path: Path | None = None,
    timestamp: str | None = None,
) -> bool:
    """Persist a realized savings event to Raven's ledger and idempotently mirror to trends.db."""
    if tokens_saved <= 0:
        return False
    full_key = backfill_key if backfill_key.startswith("raven:") else f"raven:{backfill_key}"
    ts = timestamp or datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    suuid = session_uuid_for(session_id)
    cost = (
        float(cost_saved_usd)
        if cost_saved_usd is not None
        else round((tokens_saved / 1_000_000.0) * DEFAULT_ESTIMATED_USD_PER_MTOK, 6)
    )

    ledger_path = ledger_db_path or resolve_ledger_db_path()
    synced = 0

    # Mirror directly into trends.db when accessible (fail-open on lock/missing schema).
    trends_path = trends_db_path or resolve_trends_db_path()
    try:
        if trends_path.exists():
            tconn = _open_sqlite(trends_path)
            try:
                _ensure_trends_tables(tconn)
                _upsert_savings_event_trends(
                    tconn,
                    backfill_key=full_key,
                    timestamp=ts,
                    event_type=event_type,
                    tokens_saved=int(tokens_saved),
                    cost_saved_usd=cost,
                    session_id=session_id,
                    session_uuid=suuid,
                    detail=detail,
                    model=model,
                )
                tconn.commit()
                synced = 1
            finally:
                tconn.close()
    except Exception:
        synced = 0

    try:
        lconn = _open_sqlite(ledger_path)
        try:
            lconn.executescript(_LEDGER_SCHEMA)
            lconn.execute(
                """
                INSERT OR IGNORE INTO pending_savings_events
                    (backfill_key, timestamp, event_type, tokens_saved, cost_saved_usd,
                     session_id, session_uuid, detail, model, synced_to_trends)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    full_key,
                    ts,
                    event_type,
                    int(tokens_saved),
                    cost,
                    session_id,
                    suuid,
                    detail,
                    model,
                    synced,
                ),
            )
            lconn.commit()
            return True
        finally:
            lconn.close()
    except Exception:
        return bool(synced)


def _ensure_trends_tables(conn: sqlite3.Connection) -> None:
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    if "session_log" not in tables or "savings_events" not in tables:
        conn.executescript(_MINIMAL_TRENDS_SCHEMA)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(savings_events)")}
        if "backfill_key" in cols:
            _ensure_backfill_index(conn)


def _ensure_backfill_index(conn: sqlite3.Connection) -> None:
    """Drop duplicate non-NULL backfill_keys (keep MIN(id)), then add the unique index."""
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_savings_events_backfill_key'"
    ).fetchone():
        return
    conn.execute(
        "DELETE FROM savings_events WHERE backfill_key IS NOT NULL AND id NOT IN "
        "(SELECT MIN(id) FROM savings_events WHERE backfill_key IS NOT NULL GROUP BY backfill_key)"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_savings_events_backfill_key "
        "ON savings_events (backfill_key) WHERE backfill_key IS NOT NULL"
    )


def _upsert_savings_event_trends(
    conn: sqlite3.Connection,
    *,
    backfill_key: str,
    timestamp: str,
    event_type: str,
    tokens_saved: int,
    cost_saved_usd: float,
    session_id: str,
    session_uuid: str,
    detail: str | None,
    model: str | None,
) -> bool:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(savings_events)").fetchall()}
    if "backfill_key" not in cols:
        conn.execute("ALTER TABLE savings_events ADD COLUMN backfill_key TEXT")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_savings_events_backfill_key "
            "ON savings_events (backfill_key) WHERE backfill_key IS NOT NULL"
        )
    if "origin" not in cols:
        conn.execute("ALTER TABLE savings_events ADD COLUMN origin TEXT")
    _ensure_backfill_index(conn)
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO savings_events
            (timestamp, event_type, tokens_saved, cost_saved_usd, session_id,
             session_uuid, detail, model, unjoinable, origin, backfill_key)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'local', ?)
        """,
        (
            timestamp,
            event_type,
            int(tokens_saved),
            float(cost_saved_usd),
            session_id,
            session_uuid,
            detail,
            model,
            backfill_key,
        ),
    )
    return cur.rowcount > 0


def _session_payload(rollup: _SessionRollup) -> dict[str, Any]:
    days_sorted = sorted(rollup.daily_usage.keys()) or sorted(rollup.daily_tools.keys())
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    first_day = days_sorted[0] if days_sorted else today
    last_day = days_sorted[-1] if days_sorted else today

    total_input = rollup.fresh_input + rollup.cache_read + rollup.cache_write
    cache_hit_rate = (rollup.cache_read / total_input) if total_input > 0 else 0.0

    ts_sorted = sorted(rollup.timestamps)
    duration_minutes = 0.0
    avg_gap: float | None = None
    max_gap: float | None = None
    p95_gap: float | None = None
    if len(ts_sorted) >= 2:
        duration_minutes = round((ts_sorted[-1] - ts_sorted[0]).total_seconds() / 60.0, 2)
        gaps = sorted(
            max(0.0, (ts_sorted[i] - ts_sorted[i - 1]).total_seconds())
            for i in range(1, len(ts_sorted))
        )
        if gaps:
            avg_gap = round(sum(gaps) / len(gaps), 2)
            max_gap = round(gaps[-1], 2)
            p95_idx = min(len(gaps) - 1, int(len(gaps) * 0.95))
            p95_gap = round(gaps[p95_idx], 2)

    model_usage = {
        m: int(b["fresh_input"] + b["cache_create"] + b["output"])
        for m, b in rollup.model_breakdown.items()
    }
    daily_usage_json = json.dumps(rollup.daily_usage, sort_keys=True)
    daily_calls_json = json.dumps(rollup.daily_calls, sort_keys=True) if rollup.daily_calls else None
    daily_metrics: dict[str, dict[str, Any]] = {}
    for d in sorted(set(rollup.daily_usage) | set(rollup.daily_tools)):
        dm: dict[str, Any] = {}
        if d in rollup.daily_tools:
            dm["tool_calls"] = rollup.daily_tools[d]
        if d == last_day and rollup.message_count > 0:
            dm["message_count"] = rollup.message_count
            dm["duration_minutes"] = duration_minutes
        if dm:
            daily_metrics[d] = dm
    daily_metrics_json = json.dumps(daily_metrics, sort_keys=True) if daily_metrics else None

    q_score, q_grade = _compute_quality(cache_hit_rate, rollup.api_calls)
    msg_count = rollup.message_count if rollup.message_count > 0 else rollup.api_calls
    suuid = session_uuid_for(rollup.session_key)
    collected_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    is_sidechain = 1 if (rollup.root_session_key and rollup.root_session_key != rollup.session_key) else 0
    sidechain_reason = "raven_subagent" if is_sidechain else None

    return {
        "jsonl_path": f"raven:{rollup.session_key}",
        "date": last_day,
        "project": rollup.project or "raven",
        "duration_minutes": duration_minutes,
        "input_tokens": total_input,
        "output_tokens": rollup.output_tokens,
        "message_count": msg_count,
        "api_calls": rollup.api_calls,
        "cache_hit_rate": round(cache_hit_rate, 6),
        "cache_create_1h_tokens": 0,
        "cache_create_5m_tokens": rollup.cache_write,
        "cache_ttl_scanned": 1,
        "avg_call_gap_seconds": avg_gap,
        "max_call_gap_seconds": max_gap,
        "p95_call_gap_seconds": p95_gap,
        "skills_json": "{}",
        "subagents_json": "{}",
        "tool_calls_json": json.dumps(rollup.tool_calls, sort_keys=True),
        "model_usage_json": json.dumps(model_usage, sort_keys=True),
        "all_model_usage_json": json.dumps(model_usage, sort_keys=True),
        "model_usage_breakdown_json": json.dumps(rollup.model_breakdown, sort_keys=True),
        "version": "raven-plugin",
        "slug": rollup.slug or rollup.session_key,
        "topic": rollup.topic,
        "collected_at": collected_at,
        "quality_score": q_score,
        "quality_grade": q_grade,
        "stale_waste_tokens": 0,
        "session_uuid": suuid,
        "is_sidechain": is_sidechain,
        "sidechain_reason": sidechain_reason,
        "reported_input_tokens": total_input,
        "reported_output_tokens": rollup.output_tokens,
        "reported_model_usage_json": json.dumps(model_usage, sort_keys=True),
        "daily_usage_json": daily_usage_json,
        "parent_daily_usage_json": daily_usage_json,
        "origin": "local",
        "cost_usd": round(rollup.cost_usd, 6),
        "cost_source": "raven_usage",
        "platform": "raven",
        "incomplete": 0,
        "usage_parser_version": 1,
        "first_activity_day": first_day,
        "last_activity_day": last_day,
        "transcript_mtime": rollup.transcript_mtime,
        "daily_calls_json": daily_calls_json,
        "daily_metrics_json": daily_metrics_json,
    }


def _upsert_session_row(conn: sqlite3.Connection, payload: dict[str, Any]) -> str:
    """Insert or update a Raven row in trends.db session_log, respecting existing columns."""
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(session_log)").fetchall()}
    filtered = {k: v for k, v in payload.items() if k in existing_cols}
    if not filtered or "jsonl_path" not in filtered:
        return "skipped"

    row = conn.execute(
        "SELECT id, api_calls, "
        + ("last_activity_day" if "last_activity_day" in existing_cols else "date")
        + ", "
        + ("transcript_mtime" if "transcript_mtime" in existing_cols else "NULL")
        + " FROM session_log WHERE jsonl_path = ?",
        (filtered["jsonl_path"],),
    ).fetchone()
    if row is not None:
        # Stale-snapshot guard: never replace a newer/larger row with an older one.
        old_calls = int(row[1] or 0)
        old_day = str(row[2] or "")
        new_calls = int(filtered.get("api_calls") or 0)
        new_day = str(filtered.get("last_activity_day") or filtered.get("date") or "")
        if new_calls < old_calls or new_day < old_day:
            return "stale"
        old_mt = row[3]
        new_mt = filtered.get("transcript_mtime")
        if (
            new_calls == old_calls
            and new_day == old_day
            and isinstance(old_mt, (int, float))
            and isinstance(new_mt, (int, float))
            and new_mt < old_mt
        ):
            return "stale"
    if row is None:
        cols = list(filtered.keys())
        placeholders = ", ".join("?" for _ in cols)
        col_sql = ", ".join(cols)
        conn.execute(
            f"INSERT INTO session_log ({col_sql}) VALUES ({placeholders})",
            [filtered[c] for c in cols],
        )
        return "inserted"

    update_cols = [c for c in filtered.keys() if c != "jsonl_path"]
    set_sql = ", ".join(f"{c} = ?" for c in update_cols)
    conn.execute(
        f"UPDATE session_log SET {set_sql} WHERE jsonl_path = ?",
        [filtered[c] for c in update_cols] + [filtered["jsonl_path"]],
    )
    return "updated"


def _ensure_rebuild_view(conn: sqlite3.Connection) -> None:
    """TEMP projection mirroring alexgreensh ``session_activity`` for the aggregate columns.

    Same semantics: per-day rows from COALESCE(daily_usage_json, parent_daily_usage_json),
    cohort fields (quality, duration, skills...) only on the session's own ``date`` day,
    ``daily_metrics_json`` per-day overrides for skills/subagents, plus metadata-only
    days (in daily_metrics_json but not in usage) with zero tokens.
    """
    conn.execute("DROP VIEW IF EXISTS temp.ro_activity")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(session_log)")}

    def s(name: str, default: str = "NULL") -> str:
        return "s." + name if name in cols else default

    usage = f"COALESCE({s('daily_usage_json')},{s('parent_daily_usage_json')})"
    metrics = s("daily_metrics_json")

    def tot(f: str) -> str:
        return f"COALESCE((SELECT SUM(COALESCE(json_extract(value,'$.{f}'),0)) FROM json_each(d.value)),0)"

    inp = f"({tot('fresh_input')}+{tot('cache_read')}+{tot('cache_create')})"
    mix = (
        "(SELECT json_group_object(key, COALESCE(json_extract(value,'$.fresh_input'),0)"
        "+COALESCE(json_extract(value,'$.cache_create'),0)+COALESCE(json_extract(value,'$.output'),0)"
        "+COALESCE(json_extract(value,'$.unsplit'),0)) FROM json_each(d.value))"
    )

    def cohort(name: str, default: str) -> str:
        return f"CASE WHEN d.key={s('date')} THEN {s(name, default)} ELSE {default} END"

    def metric(name: str, key: str, default: str) -> str:
        return f"COALESCE(json_extract({metrics}, '$.\"' || d.key || '\".{key}'), {default})"

    base = {
        "date": "d.key",
        "duration_minutes": cohort("duration_minutes", "0"),
        "quality_score": cohort("quality_score", "NULL"),
        "quality_grade": cohort("quality_grade", "NULL"),
    }
    skills = metric("skills", "skills", cohort("skills_json", "'{}'"))
    agents = metric("subagents", "subagents", cohort("subagents_json", "'{}'"))
    base["duration_minutes"] = metric(
        "duration_minutes", "duration_minutes", cohort("duration_minutes", "0")
    )
    day_ok = (
        "length(d.key)=10 AND d.key GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]' "
        "AND date(d.key)=d.key AND d.type='object'"
    )
    head = ", ".join(f'{e} AS "{n}"' for n, e in base.items())
    conn.execute(
        f"""CREATE TEMP VIEW ro_activity AS
        SELECT {head}, {inp} AS input_tokens, {tot('output')} AS output_tokens,
               CASE WHEN {inp}>0 THEN 1.0*{tot('cache_read')}/{inp} ELSE 0 END AS cache_hit_rate,
               {mix} AS model_usage_json, {skills} AS skills_json, {agents} AS subagents_json
        FROM main.session_log s, json_each(CASE WHEN json_valid({usage}) THEN {usage} ELSE '{{}}' END) d
        WHERE {day_ok}
        UNION ALL
        SELECT {head}, 0, 0, 0, '{{}}', {skills}, {agents}
        FROM main.session_log s, json_each(CASE WHEN json_valid({metrics}) THEN {metrics} ELSE '{{}}' END) d
        WHERE {day_ok}
          AND CASE WHEN json_valid({usage}) THEN json_extract({usage}, '$.\"' || d.key || '\"') END IS NULL"""
    )


def _stored_raven_days(conn: sqlite3.Connection) -> set[str]:
    """Every date persisted Raven rows touch, even when their raw telemetry is gone."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(session_log)")}
    pick = [c for c in ("date", "daily_usage_json", "daily_metrics_json", "parent_daily_usage_json") if c in cols]
    if not pick:
        return set()
    out: set[str] = set()
    for row in conn.execute(f"SELECT {', '.join(pick)} FROM session_log WHERE jsonl_path LIKE 'raven:%'"):
        for c, v in zip(pick, row):
            if c == "date":
                if v:
                    out.add(str(v))
                continue
            try:
                d = json.loads(v) if v else {}
            except ValueError:
                d = {}
            if isinstance(d, dict):
                out.update(str(k) for k in d)
    return out


def _rebuild_daily_aggregates(conn: sqlite3.Connection, days: set[str]) -> bool:
    """Recompute daily_stats/model_daily/skill_daily/subagent_daily for ``days``
    from the session_activity-equivalent projection, so non-Raven rows keep their
    per-day metrics and multi-day sessions split per calendar day."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "daily_stats" not in tables:
        return False
    if not days:
        return True
    _ensure_rebuild_view(conn)

    def _load(raw: Any) -> dict:
        try:
            v = json.loads(raw) if raw else {}
        except ValueError:
            return {}
        return v if isinstance(v, dict) else {}

    def _num(v: Any) -> int:
        return int(v) if isinstance(v, (int, float)) else 0

    try:
        for d in sorted(days):
            for table in ("daily_stats", "model_daily", "skill_daily", "subagent_daily"):
                if table in tables:
                    conn.execute(f"DELETE FROM {table} WHERE date = ?", (d,))
            conn.execute(
                """INSERT INTO daily_stats
                       (date, session_count, total_input, total_output, total_duration,
                        avg_cache_hit, avg_quality_score, worst_grade)
                   SELECT date, COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0),
                          COALESCE(SUM(duration_minutes),0), COALESCE(AVG(cache_hit_rate),0),
                          COALESCE(AVG(quality_score),0),
                          SUBSTR('FDCBAS', MIN(NULLIF(INSTR('FDCBAS', quality_grade),0)),1)
                   FROM ro_activity WHERE date = ? GROUP BY date""",
                (d,),
            )
            model: dict[str, int] = {}
            skill: dict[str, list[int]] = {}
            agent: dict[str, int] = {}
            for mj, sj, aj in conn.execute(
                "SELECT model_usage_json, skills_json, subagents_json FROM ro_activity WHERE date = ?", (d,)
            ):
                for k, v in _load(mj).items():
                    nk = _normalize_model_name(k)
                    if nk is not None:
                        model[nk] = model.get(nk, 0) + _num(v)
                for k, v in _load(sj).items():
                    sk = skill.setdefault(k, [0, 0])
                    sk[0] += 1
                    sk[1] += _num(v)
                for k, v in _load(aj).items():
                    agent[k] = agent.get(k, 0) + _num(v)
            if "model_daily" in tables:
                conn.executemany(
                    "INSERT INTO model_daily (date, model, total_tokens) VALUES (?, ?, ?)",
                    [(d, k, v) for k, v in model.items()],
                )
            if "skill_daily" in tables:
                conn.executemany(
                    "INSERT INTO skill_daily (date, skill, session_count, invocations) VALUES (?, ?, ?, ?)",
                    [(d, k, c, i) for k, (c, i) in skill.items()],
                )
            if "subagent_daily" in tables:
                conn.executemany(
                    "INSERT INTO subagent_daily (date, agent_type, spawn_count) VALUES (?, ?, ?)",
                    [(d, k, v) for k, v in agent.items()],
                )
    finally:
        conn.execute("DROP VIEW IF EXISTS temp.ro_activity")
    return True


def _payload_days(payload: dict[str, Any]) -> set[str]:
    """Every date a session touches: usage days, metrics-only days, and its own date."""
    days = set(json.loads(payload["daily_usage_json"] or "{}"))
    days.update(json.loads(payload.get("daily_metrics_json") or "{}"))
    days.add(payload["date"])
    return days


def sync_raven_to_trends(
    *,
    telemetry_dir: Path | None = None,
    sessions_dir: Path | None = None,
    trends_db_path: Path | None = None,
    ledger_db_path: Path | None = None,
    days: int | None = None,
    create_trends_if_missing: bool = True,
    include_topic: bool = False,
) -> dict[str, Any]:
    """Roll up Raven telemetry into canonical ledger and sync into alexgreensh trends.db."""
    tel_dir = telemetry_dir or resolve_telemetry_dir()
    sess_dir = sessions_dir or resolve_sessions_dir()
    trends_path = trends_db_path or resolve_trends_db_path()
    ledger_path = ledger_db_path or resolve_ledger_db_path()

    rollups = collect_raven_sessions(
        telemetry_dir=tel_dir,
        sessions_dir=sess_dir,
        days=days,
        include_topic=include_topic,
    )

    inserted = 0
    updated = 0
    unchanged = 0
    savings_synced = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0

    lconn = _open_sqlite(ledger_path)
    try:
        lconn.executescript(_LEDGER_SCHEMA)
        if "transcript_mtime" not in {
            r[1] for r in lconn.execute("PRAGMA table_info(synced_sessions)")
        }:
            lconn.execute("ALTER TABLE synced_sessions ADD COLUMN transcript_mtime REAL")
        lconn.commit()
        lconn.isolation_level = None
        lconn.execute("BEGIN IMMEDIATE")
        stale_aggregates = (
            lconn.execute("SELECT value FROM sync_state WHERE key='aggregate_version'").fetchone()
            or (None,)
        )[0] != _AGGREGATE_VERSION
        existing_fp = {r[0]: r[1] for r in lconn.execute("SELECT session_key, fingerprint FROM synced_sessions")}
        ledger_fresh = {
            r[0]: (int(r[1] or 0), str(r[2] or ""), r[3])
            for r in lconn.execute(
                "SELECT session_key, api_calls, last_activity_day, transcript_mtime FROM synced_sessions"
            )
        }

        can_write_trends = trends_path.exists() or create_trends_if_missing
        tconn: sqlite3.Connection | None = None
        if can_write_trends:
            tconn = _open_sqlite(trends_path)
            _ensure_trends_tables(tconn)
            tconn.commit()
            tconn.isolation_level = None
            tconn.execute("BEGIN IMMEDIATE")

        try:
            now_iso = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
            if tconn is not None and not include_topic:
                cols = {r[1] for r in tconn.execute("PRAGMA table_info(session_log)")}
                if {"topic", "platform"} <= cols:
                    tconn.execute(
                        "UPDATE session_log SET topic = NULL WHERE platform = 'raven' AND topic IS NOT NULL"
                    )
            touched_days: set[str] = set()
            for skey, rollup in sorted(rollups.items()):
                payload = _session_payload(rollup)
                if stale_aggregates:
                    touched_days.update(_payload_days(payload))
                total_input_tokens += int(payload["input_tokens"])
                total_output_tokens += int(payload["output_tokens"])
                total_cost_usd += float(payload["cost_usd"])

                fp_src = json.dumps(
                    {
                        "daily_usage_json": payload["daily_usage_json"],
                        "daily_metrics_json": payload.get("daily_metrics_json"),
                        "tool_calls_json": payload["tool_calls_json"],
                        "api_calls": payload["api_calls"],
                        "message_count": payload["message_count"],
                        "cost_usd": payload["cost_usd"],
                        "topic": payload["topic"],
                        "include_topic": bool(include_topic),
                    },
                    sort_keys=True,
                )
                fp = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()[:16]

                # Freshness against the ledger itself (atomic under BEGIN IMMEDIATE),
                # independent of whether trends.db exists or was rebuilt.
                prev = ledger_fresh.get(skey)
                if prev is not None:
                    n_mt = payload["transcript_mtime"]
                    if (
                        payload["api_calls"] < prev[0]
                        or payload["last_activity_day"] < prev[1]
                        or (
                            payload["api_calls"] == prev[0]
                            and payload["last_activity_day"] == prev[1]
                            and isinstance(n_mt, (int, float))
                            and isinstance(prev[2], (int, float))
                            and n_mt < prev[2]
                        )
                    ):
                        unchanged += 1
                        continue

                if existing_fp.get(skey) == fp and tconn is not None:
                    # Ensure row still exists in trends.db (e.g. after DB rebuild)
                    exists = tconn.execute(
                        "SELECT 1 FROM session_log WHERE jsonl_path = ?",
                        (payload["jsonl_path"],),
                    ).fetchone()
                    if exists is not None:
                        unchanged += 1
                        continue

                if tconn is not None:
                    action = _upsert_session_row(tconn, payload)
                    if action == "stale":
                        continue  # newer data already stored; keep ledger untouched too
                    if action != "stale":
                        touched_days.update(_payload_days(payload))
                    if action == "inserted":
                        inserted += 1
                    elif action == "updated":
                        updated += 1

                lconn.execute(
                    """
                    INSERT INTO synced_sessions
                        (session_key, session_uuid, last_activity_day, input_tokens,
                         output_tokens, cache_read_tokens, cache_write_tokens,
                         api_calls, cost_usd, fingerprint, updated_at, transcript_mtime)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_key) DO UPDATE SET
                        last_activity_day=excluded.last_activity_day,
                        input_tokens=excluded.input_tokens,
                        output_tokens=excluded.output_tokens,
                        cache_read_tokens=excluded.cache_read_tokens,
                        cache_write_tokens=excluded.cache_write_tokens,
                        api_calls=excluded.api_calls,
                        cost_usd=excluded.cost_usd,
                        fingerprint=excluded.fingerprint,
                        updated_at=excluded.updated_at,
                        transcript_mtime=excluded.transcript_mtime
                    WHERE excluded.api_calls >= synced_sessions.api_calls
                    """,
                    (
                        skey,
                        payload["session_uuid"],
                        payload["last_activity_day"],
                        int(payload["input_tokens"]),
                        int(payload["output_tokens"]),
                        rollup.cache_read,
                        rollup.cache_write,
                        rollup.api_calls,
                        float(payload["cost_usd"]),
                        fp,
                        now_iso,
                        payload["transcript_mtime"],
                    ),
                )

            # Flush any pending savings_events from Raven ledger into trends.db
            if tconn is not None:
                pending = lconn.execute(
                    """
                    SELECT id, backfill_key, timestamp, event_type, tokens_saved,
                           cost_saved_usd, session_id, session_uuid, detail, model
                    FROM pending_savings_events
                    WHERE 1 = 1
                    """
                ).fetchall()
                synced_ids: list[int] = []
                for row in pending:
                    added = _upsert_savings_event_trends(
                        tconn,
                        backfill_key=row[1],
                        timestamp=row[2],
                        event_type=row[3],
                        tokens_saved=row[4],
                        cost_saved_usd=row[5],
                        session_id=row[6],
                        session_uuid=row[7],
                        detail=row[8],
                        model=row[9],
                    )
                    if added:
                        savings_synced += 1
                    synced_ids.append(row[0])
                if synced_ids:
                    lconn.executemany(
                        "UPDATE pending_savings_events SET synced_to_trends = 1 WHERE id = ?",
                        [(i,) for i in synced_ids],
                    )
                if stale_aggregates and days is None:
                    touched_days.update(_stored_raven_days(tconn))
                rebuilt = _rebuild_daily_aggregates(tconn, touched_days)
                if days is None and rebuilt:  # a date-filtered sync has not repaired every session
                    lconn.execute(
                        "INSERT INTO sync_state (key, value) VALUES ('aggregate_version', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (_AGGREGATE_VERSION,),
                    )
                tconn.execute("COMMIT")
            lconn.execute("COMMIT")
        except BaseException:
            for c in (tconn, lconn):
                if c is not None and c.in_transaction:
                    c.execute("ROLLBACK")
            raise
        finally:
            if tconn is not None:
                tconn.close()
    finally:
        lconn.close()

    return {
        "ok": True,
        "sessions_scanned": len(rollups),
        "inserted": inserted,
        "updated": updated,
        "unchanged": unchanged,
        "savings_events_synced": savings_synced,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_cost_usd": round(total_cost_usd, 6),
        "trends_db": str(trends_path),
        "ledger_db": str(ledger_path),
    }


def summarize_raven_costs(
    *,
    telemetry_dir: Path | None = None,
    sessions_dir: Path | None = None,
    days: int | None = None,
    session_key: str | None = None,
) -> dict[str, Any]:
    """Summarize Raven token usage and USD cost by session and by date."""
    rollups = collect_raven_sessions(
        telemetry_dir=telemetry_dir,
        sessions_dir=sessions_dir,
        days=days,
    )
    if session_key:
        rollups = {k: v for k, v in rollups.items() if k == session_key or session_key in k}

    by_date: dict[str, dict[str, Any]] = {}
    sessions_out: list[dict[str, Any]] = []
    totals = {
        "sessions": 0,
        "api_calls": 0,
        "fresh_input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    }

    for skey, r in sorted(rollups.items()):
        total_in = r.fresh_input + r.cache_read + r.cache_write
        cache_hit = round((r.cache_read / total_in), 4) if total_in > 0 else 0.0
        days_sorted = sorted(r.daily_usage.keys())
        last_day = days_sorted[-1] if days_sorted else ""
        sessions_out.append(
            {
                "session_key": skey,
                "last_activity_day": last_day,
                "api_calls": r.api_calls,
                "fresh_input_tokens": r.fresh_input,
                "cache_read_tokens": r.cache_read,
                "cache_write_tokens": r.cache_write,
                "input_tokens": total_in,
                "output_tokens": r.output_tokens,
                "cache_hit_rate": cache_hit,
                "cost_usd": round(r.cost_usd, 6),
                "models": sorted(r.model_breakdown.keys()),
            }
        )
        totals["sessions"] += 1
        totals["api_calls"] += r.api_calls
        totals["fresh_input_tokens"] += r.fresh_input
        totals["cache_read_tokens"] += r.cache_read
        totals["cache_write_tokens"] += r.cache_write
        totals["input_tokens"] += total_in
        totals["output_tokens"] += r.output_tokens
        totals["cost_usd"] += r.cost_usd

        for day, models in r.daily_usage.items():
            d_entry = by_date.setdefault(
                day,
                {
                    "date": day,
                    "api_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            d_entry["api_calls"] += r.daily_calls.get(day, 0)
            for model, bucket in models.items():
                fi = int(bucket["fresh_input"])
                cr = int(bucket["cache_read"])
                cw = int(bucket["cache_create"])
                ot = int(bucket["output"])
                d_entry["input_tokens"] += fi + cr + cw
                d_entry["cache_read_tokens"] += cr
                d_entry["output_tokens"] += ot
            d_entry["cost_usd"] += r.daily_cost.get(day, 0.0)

    totals["cost_usd"] = round(totals["cost_usd"], 6)
    daily_list = [
        {**v, "cost_usd": round(v["cost_usd"], 6)}
        for _, v in sorted(by_date.items(), reverse=True)
    ]
    sessions_out.sort(key=lambda s: (s["last_activity_day"], s["input_tokens"]), reverse=True)
    return {
        "ok": True,
        "totals": totals,
        "by_date": daily_list,
        "sessions": sessions_out[:25],
    }
