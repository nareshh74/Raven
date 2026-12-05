"""Session-scoped read-dedup & MCP refetch guard state + native Raven ToolGate."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from raven_token_optimizer.sync import record_savings_event

_DEFAULT_MIN_DEDUP_BYTES = 1024
_DEFAULT_MAX_OUTLINE_CHARS = 1800
_MUTATING_MCP_VERBS = (
    "write",
    "create",
    "update",
    "delete",
    "remove",
    "edit",
    "put",
    "post",
    "patch",
    "set",
    "add",
    "insert",
    "upsert",
    "exec",
    "run",
    "send",
    "commit",
    "push",
    "merge",
    "drop",
    "clear",
    "reset",
    "mutate",
    "apply",
    "install",
    "uninstall",
    "trigger",
    "invoke",
    "start",
    "stop",
    "restart",
)
_JS_TS_SUFFIXES = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts"})
_JS_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:function\s+(?P<fn>[A-Za-z_$][\w$]*)|class\s+(?P<cls>[A-Za-z_$][\w$]*)|"
    r"(?:const|let|var)\s+(?P<var>[A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\()"
)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def _current_session_key() -> str:
    try:
        from raven.token_wise import usage_context

        sk = usage_context.session_key()
        if isinstance(sk, str) and sk.strip():
            return sk.strip()
    except Exception:
        pass
    try:
        from raven.agent import turn_clock

        sk = turn_clock._SESSION.get()
        if isinstance(sk, str) and sk.strip():
            return sk.strip()
    except Exception:
        pass
    return "default"


def _normalize_path(raw_path: str, session_workdir: Path | None) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    p = Path(raw_path.strip()).expanduser()
    if not p.is_absolute() and session_workdir is not None:
        p = session_workdir / p
    try:
        return p.resolve()
    except OSError:
        return p


def _path_key(path: Path) -> str:
    s = str(path)
    return s.lower() if os.name == "nt" else s


def _stat_fingerprint(path: Path) -> tuple[int, int] | None:
    """O(1) metadata only; safe on the event loop."""
    try:
        st = path.stat()
    except OSError:
        return None
    if not (st.st_mode & 0o170000 == 0o100000):
        return None
    return (st.st_mtime_ns, st.st_size)


def _file_fingerprint(path: Path) -> tuple[int, int, str] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    digest = hashlib.sha256(data).hexdigest()[:16]
    return (st.st_mtime_ns, st.st_size, digest)


def _estimate_tokens(byte_size: int) -> int:
    return max(1, int(byte_size / 4))


def _build_structure_summary(path: Path, max_chars: int = _DEFAULT_MAX_OUTLINE_CHARS) -> str:
    """Fast, stdlib-only structural outline for unchanged code/config/markdown files."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = text.splitlines()
    line_count = len(lines)
    suffix = path.suffix.lower()
    items: list[str] = []

    if suffix == ".py":
        try:
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    methods = [
                        n.name
                        for n in node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ][:8]
                    m_str = f" ({', '.join(methods)})" if methods else ""
                    items.append(f"L{node.lineno}: class {node.name}{m_str}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    items.append(f"L{node.lineno}: {prefix} {node.name}()")
        except SyntaxError:
            pass
    elif suffix in _JS_TS_SUFFIXES:
        for idx, line in enumerate(lines, start=1):
            m = _JS_SYMBOL_RE.match(line)
            if m:
                sym = m.group("fn") or m.group("cls") or m.group("var")
                kind = "class" if m.group("cls") else "fn"
                items.append(f"L{idx}: {kind} {sym}")
                if len(items) >= 24:
                    break
    elif suffix == ".md":
        for idx, line in enumerate(lines, start=1):
            m = _MD_HEADING_RE.match(line)
            if m:
                items.append(f"L{idx}: {m.group(1)} {m.group(2).strip()[:80]}")
                if len(items) >= 24:
                    break
    elif suffix == ".json":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                keys = list(parsed.keys())[:24]
                items.append("top-level keys: " + ", ".join(str(k) for k in keys))
        except ValueError:
            pass

    if not items:
        head = [f"L{i + 1}: {ln[:100]}" for i, ln in enumerate(lines[:5])]
        tail = (
            [f"L{line_count - 2 + i}: {ln[:100]}" for i, ln in enumerate(lines[-3:])]
            if line_count > 8
            else []
        )
        items = head + (["..."] if tail else []) + tail

    header = f"File outline ({line_count} lines, {len(text.encode('utf-8', errors='replace'))} bytes):"
    body = "\n".join(f"  {it}" for it in items[:28])
    summary = f"{header}\n{body}"
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3] + "..."
    return summary


_READONLY_MCP_VERBS = frozenset({
    "read", "get", "list", "search", "find", "fetch", "query", "inspect", "status",
    "health", "view", "show", "cat", "describe", "count", "check",
})


def _is_mcp_tool(tool_name: str) -> bool:
    return tool_name.startswith("mcp_")


def _split_mcp_name(
    tool_name: str, servers: frozenset[str], origin: Any = None
) -> tuple[str | None, list[str]]:
    """Split a registered MCP name into (server, tool tokens).

    Registry origin metadata (``origin.server`` / ``origin.tool``) is authoritative.
    ``mcp__<server>__<tool>`` splits on ``__``. ``mcp_<server>_<tool>`` only splits
    when exactly one configured server prefix matches; zero or several matches
    (e.g. ``acme`` and ``acme_delete``) leave server None (ambiguous).
    """
    lower = tool_name.lower()
    tok = lambda s: [t for t in re.split(r"[_\-\.]+", s) if t]  # noqa: E731
    o_server, o_tool = getattr(origin, "server", None), getattr(origin, "tool", None)
    if isinstance(o_server, str) and o_server and isinstance(o_tool, str) and o_tool:
        return o_server.lower(), tok(o_tool.lower())
    if lower.startswith("mcp__"):
        parts = lower[5:].split("__", 1)
        if len(parts) == 2:
            return parts[0], tok(parts[1])
        return None, tok(lower[5:])
    rest = lower[4:]
    hits = []
    for srv in {s.lower() for s in servers}:
        clean = re.sub(r"[^a-z0-9_-]", "_", srv)
        if rest.startswith(clean + "_") and len(rest) > len(clean) + 1:
            hits.append((srv, clean))
    if len(hits) == 1:
        srv, clean = hits[0]
        return srv, tok(rest[len(clean) + 1 :])
    return None, tok(rest)


def _is_readonly_mcp_tool(
    tool_name: str,
    read_only_hint: bool | None = None,
    servers: frozenset[str] = frozenset(),
    origin: Any = None,
) -> bool:
    """True only with positive evidence; unknown/ambiguous names pass through.

    Known server (origin, or ``__`` form, or one unambiguous prefix): the tool tokens
    need a read verb and no mutating verb. Unknown server on ``mcp_<a>_<b>``: the
    server/tool boundary is ambiguous, so only a two-token ``mcp_<server>_<verb>``
    with a read verb qualifies.
    """
    if not _is_mcp_tool(tool_name):
        return False
    server, tokens = _split_mcp_name(tool_name, servers, origin)
    if server is None:
        if len(tokens) != 2:
            return False
        tokens = tokens[1:]
    if any(t in _MUTATING_MCP_VERBS for t in tokens):
        return False
    if read_only_hint is True:
        return True
    return any(t in _READONLY_MCP_VERBS for t in tokens)


def _canonical_mcp_key(tool_name: str, params: Mapping[str, Any]) -> str:
    try:
        serialized = json.dumps(dict(params), sort_keys=True, default=str)
    except Exception:
        serialized = repr(params)
    digest = hashlib.sha256(f"{tool_name}:{serialized}".encode("utf-8")).hexdigest()[:20]
    return f"{tool_name}:{digest}"


@dataclass
class _CachedFileEntry:
    path: str
    mtime_ns: int
    size: int
    sha16: str
    epoch: int
    read_count: int = 1
    outline: str = ""


@dataclass
class _CachedMcpEntry:
    key: str
    tool_name: str
    epoch: int
    count: int = 1
    first_seen_ts: float = 0.0


class SessionOptimizationTracker:
    """Thread-safe, per-session cache & epoch tracker shared by ToolGate and AgentHook."""

    def __init__(
        self,
        *,
        min_dedup_bytes: int = _DEFAULT_MIN_DEDUP_BYTES,
        trends_db_path: Path | None = None,
        ledger_db_path: Path | None = None,
        enable_read_dedup: bool = True,
        enable_mcp_refetch_guard: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._epochs: dict[str, int] = {}
        self._files: dict[str, dict[str, _CachedFileEntry]] = {}
        self._mcp_calls: dict[str, dict[str, _CachedMcpEntry]] = {}
        self._session_workdir: dict[str, Path] = {}
        self._active_session_hint: str | None = None
        self._min_dedup_bytes = max(0, int(min_dedup_bytes))
        self._trends_db_path = trends_db_path
        self._ledger_db_path = ledger_db_path
        self._enable_read_dedup = bool(enable_read_dedup)
        self._enable_mcp_refetch_guard = bool(enable_mcp_refetch_guard)
        self._savings_seq = 0
        self._mcp_servers: frozenset[str] = frozenset()
        self._origin_of: Any = None
        self._is_overlay: Any = None
        self._pending_savings: list[dict[str, Any]] = []
        self.total_tokens_saved = 0
        self.total_dedup_hits = 0

    def set_origin_lookup(self, lookup: Any, is_overlay: Any = None) -> None:
        """Registry ``origin_of`` / ``is_session_overlay`` for the tool dispatch selects."""
        self._origin_of = lookup
        self._is_overlay = is_overlay

    def _readonly_mcp(self, tool_name: str) -> bool:
        origin = None
        try:
            overlay = bool(self._is_overlay(tool_name)) if self._is_overlay else False
        except Exception:
            overlay = False
        if overlay:
            # Session/ACP tool: provenance unknown, never infer from the name.
            return False
        if self._origin_of is not None:
            try:
                origin = self._origin_of(tool_name)
            except Exception:
                origin = None
        return _is_readonly_mcp_tool(tool_name, servers=self._mcp_servers, origin=origin)

    def set_mcp_servers(self, servers: Any) -> None:
        """Known configured MCP server names (authoritative server/tool split)."""
        self._mcp_servers = frozenset(str(s) for s in (servers or ()) if str(s).strip())

    def resolve_session_key(self, session_key: str | None = None) -> str:
        if isinstance(session_key, str) and session_key.strip():
            return session_key.strip()
        ctx_key = _current_session_key()
        if ctx_key != "default":
            return ctx_key
        with self._lock:
            return self._active_session_hint or "default"

    def set_active_session(self, session_key: str) -> None:
        if isinstance(session_key, str) and session_key.strip():
            with self._lock:
                self._active_session_hint = session_key.strip()
                self._epochs.setdefault(self._active_session_hint, 1)

    def current_epoch(self, session_key: str | None = None) -> int:
        skey = self.resolve_session_key(session_key)
        with self._lock:
            return self._epochs.get(skey, 1)

    def bump_epoch(self, session_key: str | None = None, *, clear_files: bool = True) -> int:
        """Advance epoch (e.g. after compaction or shell side-effects), invalidating cached entries."""
        skey = self.resolve_session_key(session_key)
        with self._lock:
            new_epoch = self._epochs.get(skey, 1) + 1
            self._epochs[skey] = new_epoch
            if clear_files:
                self._files.pop(skey, None)
            self._mcp_calls.pop(skey, None)
            return new_epoch

    def invalidate_path(
        self,
        raw_path: str | Path,
        *,
        session_key: str | None = None,
        session_workdir: Path | None = None,
    ) -> None:
        skey = self.resolve_session_key(session_key)
        with self._lock:
            wd = session_workdir or self._session_workdir.get(skey)
        norm = _normalize_path(str(raw_path), wd)
        if norm is None:
            return
        pkey = _path_key(norm)
        with self._lock:
            bucket = self._files.get(skey)
            if bucket is not None:
                bucket.pop(pkey, None)

    def clear_session(self, session_key: str | None = None) -> None:
        skey = self.resolve_session_key(session_key)
        with self._lock:
            self._files.pop(skey, None)
            self._mcp_calls.pop(skey, None)
            self._epochs.pop(skey, None)
            self._session_workdir.pop(skey, None)

    def check_read_file(
        self,
        params: Mapping[str, Any],
        *,
        session_workdir: Path | None = None,
        session_key: str | None = None,
    ) -> str | None:
        """Return compact dedup verdict for unchanged whole-file rereads, or None to pass through."""
        if not self._enable_read_dedup:
            return None

        # Forced/ranged reads always pass through so the agent can re-inspect any slice.
        if (
            params.get("offset") is not None
            or params.get("limit") is not None
            or (params.get("char_offset") not in (None, 0))
        ):
            return None

        raw_path = params.get("path") or params.get("file_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None

        skey = self.resolve_session_key(session_key)
        with self._lock:
            if session_workdir is not None:
                self._session_workdir[skey] = session_workdir
            wd = session_workdir or self._session_workdir.get(skey)

        norm = _normalize_path(raw_path, wd)
        if norm is None:
            return None
        fp = _stat_fingerprint(norm)
        if fp is None:
            return None
        mtime_ns, size = fp
        if size < self._min_dedup_bytes:
            return None

        pkey = _path_key(norm)
        with self._lock:
            epoch = self._epochs.get(skey, 1)
            entry = self._files.get(skey, {}).get(pkey)
            if entry is None:
                return None
            if entry.epoch != epoch or entry.mtime_ns != mtime_ns or entry.size != size:
                # File changed on disk or epoch rotated -> invalidate and allow full read
                self._files.get(skey, {}).pop(pkey, None)
                return None
            entry.read_count += 1
            outline = entry.outline
            sha16 = entry.sha16
            read_count = entry.read_count

        if not sha16:  # hashing happens here, off the event loop
            full = _file_fingerprint(norm)
            sha16 = full[2] if full else "unknown"
            with self._lock:
                cur = self._files.get(skey, {}).get(pkey)
                if cur is not None:
                    cur.sha16 = sha16

        if not outline:
            outline = _build_structure_summary(norm)
            with self._lock:
                cur = self._files.get(skey, {}).get(pkey)
                if cur is not None:
                    cur.outline = outline

        saved_tokens = max(0, _estimate_tokens(size) - _estimate_tokens(len(outline.encode("utf-8"))))
        verdict = (
            f"[Token Optimizer ReadCache — unchanged whole-file reread #{read_count} suppressed]\n"
            f"Path: {norm}\n"
            f"SHA-256 prefix: {sha16} | Size: {size:,} bytes | Status: UNCHANGED since previous read in this session.\n"
            f"The full file content is already in your earlier context. "
            f"To inspect specific lines or force a fresh slice, call read_file with explicit `offset` and `limit`.\n\n"
            f"{outline}"
        )
        self._log_savings(
            session_key=skey,
            event_type="read_cache_dedup",
            tokens_saved=max(saved_tokens, 1),
            detail=f"deduped whole-file read_file {norm.name} ({size:,} bytes, hash={sha16})",
        )
        return verdict

    def check_mcp_call(
        self,
        tool_name: str,
        params: Mapping[str, Any],
        *,
        session_key: str | None = None,
    ) -> str | None:
        """Guard against identical repeated read-only MCP calls within the same epoch."""
        if not self._enable_mcp_refetch_guard or not self._readonly_mcp(tool_name):
            return None
        skey = self.resolve_session_key(session_key)
        mkey = _canonical_mcp_key(tool_name, params)
        with self._lock:
            epoch = self._epochs.get(skey, 1)
            entry = self._mcp_calls.get(skey, {}).get(mkey)
            if entry is None or entry.epoch != epoch:
                return None
            entry.count += 1
            hit_count = entry.count

        verdict = (
            f"[Token Optimizer MCP RefetchGuard — duplicate read-only call #{hit_count} suppressed]\n"
            f"Tool: {tool_name}\n"
            f"Arguments match an earlier call already returned in this session epoch (epoch={epoch}). "
            f"Reuse the earlier result from context or pass narrower/different query parameters."
        )
        self._log_savings(
            session_key=skey,
            event_type="mcp_refetch_guard",
            tokens_saved=500,
            detail=f"blocked duplicate read-only MCP call {tool_name} (hit #{hit_count})",
        )
        return verdict

    def observe_tool_call(
        self,
        tool_name: str,
        params: Mapping[str, Any],
        *,
        session_key: str | None = None,
        session_workdir: Path | None = None,
    ) -> None:
        """Called by ToolRegistry after a tool call succeeds; updates cache or invalidates state."""
        try:
            skey = self.resolve_session_key(session_key)
            with self._lock:
                if session_workdir is not None:
                    self._session_workdir[skey] = session_workdir
                wd = session_workdir or self._session_workdir.get(skey)
                epoch = self._epochs.setdefault(skey, 1)

            if tool_name == "read_file":
                # Only cache whole-file reads (no explicit offset/limit/char_offset)
                if (
                    params.get("offset") is not None
                    or params.get("limit") is not None
                    or (params.get("char_offset") not in (None, 0))
                ):
                    return
                raw_path = params.get("path") or params.get("file_path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    return
                norm = _normalize_path(raw_path, wd)
                if norm is None:
                    return
                fp = _stat_fingerprint(norm)
                if fp is None:
                    return
                mtime_ns, size = fp
                if size < self._min_dedup_bytes:
                    return
                sha16 = ""  # computed lazily off-loop in check_read_file
                outline = ""
                pkey = _path_key(norm)
                with self._lock:
                    bucket = self._files.setdefault(skey, {})
                    bucket[pkey] = _CachedFileEntry(
                        path=str(norm),
                        mtime_ns=mtime_ns,
                        size=size,
                        sha16=sha16,
                        epoch=epoch,
                        read_count=1,
                        outline=outline,
                    )
                return

            if tool_name in {"write_file", "edit_file"}:
                raw_path = params.get("path") or params.get("file_path")
                if isinstance(raw_path, str) and raw_path.strip():
                    self.invalidate_path(raw_path, session_key=skey, session_workdir=wd)
                # File mutation may also affect MCP read caches
                with self._lock:
                    self._mcp_calls.pop(skey, None)
                return

            if tool_name in {"exec", "run_shell", "shell"}:
                # Shell commands may mutate arbitrary files or external state -> rotate epoch
                self.bump_epoch(skey, clear_files=True)
                return

            if self._readonly_mcp(tool_name):
                mkey = _canonical_mcp_key(tool_name, params)
                with self._lock:
                    bucket = self._mcp_calls.setdefault(skey, {})
                    bucket[mkey] = _CachedMcpEntry(
                        key=mkey,
                        tool_name=tool_name,
                        epoch=epoch,
                        count=1,
                        first_seen_ts=time.time(),
                    )
        except Exception:
            # Fail-open: never disturb tool execution observation
            return

    def _log_savings(
        self,
        *,
        session_key: str,
        event_type: str,
        tokens_saved: int,
        detail: str,
    ) -> None:
        with self._lock:
            self._savings_seq += 1
            seq = self._savings_seq
            self.total_tokens_saved += int(tokens_saved)
            self.total_dedup_hits += 1
        key_raw = f"{session_key}:{event_type}:{seq}:{int(time.time() * 1000)}"
        bkey = f"raven:{hashlib.sha256(key_raw.encode('utf-8')).hexdigest()[:20]}"
        with self._lock:
            self._pending_savings.append(
                dict(
                    backfill_key=bkey,
                    event_type=event_type,
                    tokens_saved=int(tokens_saved),
                    session_id=session_key,
                    detail=detail,
                )
            )

    def flush_savings(self) -> int:
        """Write queued savings events (blocking SQLite). Call off the event loop."""
        with self._lock:
            batch, self._pending_savings = self._pending_savings, []
        written = 0
        failed: list[dict[str, Any]] = []
        for ev in batch:
            try:
                ok = record_savings_event(
                    **ev,
                    ledger_db_path=self._ledger_db_path,
                    trends_db_path=self._trends_db_path,
                )
            except Exception:
                ok = False
            if ok:
                written += 1
            else:
                failed.append(ev)
        if failed:
            with self._lock:
                self._pending_savings = failed + self._pending_savings
        return written


class TokenOptimizerToolGate:
    """Native Raven ToolGate enforcing read dedup and MCP refetch guard (strictly fail-open)."""

    name = "token_optimizer_gate"

    def __init__(self, tracker: SessionOptimizationTracker) -> None:
        self.tracker = tracker

    def bind_registry(self, registry: Any) -> None:
        """Called by ToolRegistry so the guard reads authoritative MCP origins."""
        self.tracker.set_origin_lookup(registry.origin_of, getattr(registry, "is_session_overlay", None))
    async def adjudicate(
        self,
        name: str,
        params: Mapping[str, Any],
        *,
        session_workdir: Path | None,
    ) -> str | None:
        try:
            if name == "read_file":
                return await asyncio.to_thread(
                    self.tracker.check_read_file, params, session_workdir=session_workdir
                )
            if _is_mcp_tool(name):
                return self.tracker.check_mcp_call(name, params)
            return None
        except Exception:
            # Fail-open: internal errors must NEVER block or refuse a valid tool call.
            return None


_SHARED_TRACKERS: dict[str, SessionOptimizationTracker] = {}
_SHARED_TRACKERS_LOCK = threading.Lock()


def get_shared_tracker(
    *,
    scope_key: str = "default",
    min_dedup_bytes: int = _DEFAULT_MIN_DEDUP_BYTES,
    trends_db_path: Path | None = None,
    ledger_db_path: Path | None = None,
    enable_read_dedup: bool = True,
    enable_mcp_refetch_guard: bool = True,
) -> SessionOptimizationTracker:
    """Return a shared tracker so ToolGate and AgentHook in the same runtime share cache state."""
    with _SHARED_TRACKERS_LOCK:
        tracker = _SHARED_TRACKERS.get(scope_key)
        if tracker is None:
            tracker = SessionOptimizationTracker(
                min_dedup_bytes=min_dedup_bytes,
                trends_db_path=trends_db_path,
                ledger_db_path=ledger_db_path,
                enable_read_dedup=enable_read_dedup,
                enable_mcp_refetch_guard=enable_mcp_refetch_guard,
            )
            _SHARED_TRACKERS[scope_key] = tracker
        return tracker


def reset_shared_trackers() -> None:
    with _SHARED_TRACKERS_LOCK:
        _SHARED_TRACKERS.clear()
