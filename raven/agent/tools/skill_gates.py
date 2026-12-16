"""Declarative skill-invocation and pre-tool enforcement gates.

Provides a session-scoped skill-read tracker and a ``ToolGate`` implementation
that enforces skill prerequisites and deterministic pre-execution validators
before sensitive tool calls (such as ``gh pr create``, ``gh pr edit``, and
``gh pr merge``) execute.

Rules can come from two sources:
  1. Built-in default rules (e.g. ``ship`` gating ``gh pr create|edit|merge``).
  2. Declarative ``require_before_tool`` entries in any ``SKILL.md`` YAML
     frontmatter, discovered dynamically from a :class:`SkillRegistry`.

Set ``RAVEN_DISABLE_SKILL_GATES=1`` in the environment to bypass enforcement.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import posixpath
import re
import shlex
import subprocess
import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from raven.utils.processes import windows_no_window_kwargs
from raven.utils.text import parse_frontmatter

DISABLE_ENV_VAR = "RAVEN_DISABLE_SKILL_GATES"
DEFAULT_SESSION_KEY = "_default"
TOUCHED_PATHS_MAX = 32
_TOUCH_TOOLS = frozenset({"read_file", "edit_file", "write_file"})

_GH_PREFIX = (
    r"(?:^|[\s;|&(])"
    r"(?:[\"']?(?:[^\s;|&()\"']*[/\\])?gh(?:\.exe)?[\"']?)"
    r"(?:\s+(?:(?:-R|--repo|--hostname)(?:=\S+|\s+\S+)|--[A-Za-z0-9-]+(?:=\S+)?|-[A-Za-z]))*"
)
_GH_PR_CREATE_RE = re.compile(_GH_PREFIX + r"\s+pr\s+create\b", re.IGNORECASE)
_GH_PR_EDIT_RE = re.compile(_GH_PREFIX + r"\s+pr\s+edit\b", re.IGNORECASE)
_GH_PR_CREATE_OR_EDIT_RE = re.compile(_GH_PREFIX + r"\s+pr\s+(create|edit)\b", re.IGNORECASE)
_GH_PR_MERGE_RE = re.compile(_GH_PREFIX + r"\s+pr\s+merge\b", re.IGNORECASE)

_REQUIRED_PR_HEADINGS: tuple[str, ...] = (
    "## Problem",
    "## Solution",
    "## Changes",
    "## Evidences",
    "### 1. Functional End-to-End Validation",
    "### 2. Automated Tests & Static Checks",
)

_LOCAL_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]Users[/\\][^\s\"'`<>|()]+|/(?:Users|home)/[^\s\"'`<>|()]+)",
    re.IGNORECASE,
)

_WINDOWS_DRIVE_BACKSLASH_RE = re.compile(r"[A-Za-z]:\\")
_NON_EMPTY_FENCE_RE = re.compile(r"```[^\n]*\n[\s\S]*?\S[\s\S]*?```")

_UI_PATH_PREFIXES: tuple[str, ...] = ("ui-web/", "ui-shared/", "ui-tui/")
_UI_PATH_SUFFIXES: tuple[str, ...] = (".tsx", ".jsx", ".css", ".html")
_BACKEND_PATH_PREFIXES: tuple[str, ...] = ("raven/",)
_BACKEND_PATH_SUFFIXES: tuple[str, ...] = (".py",)

_VISUAL_EVIDENCE_RE = re.compile(
    r"!\[[^\]]*\]\([^)]+\)|<img\b|https?://\S+\.(?:png|jpe?g|gif|webm|mp4)\b|\S+\.(?:png|jpe?g|gif|webm|mp4)\b",
    re.IGNORECASE,
)

_SKILL_MD_PATH_RE = re.compile(r"(?:^|[/\\])([^/\\]+)[/\\]SKILL\.md$", re.IGNORECASE)


def skill_gates_disabled() -> bool:
    """Return True when the operator explicitly disabled skill gates via env."""
    val = os.environ.get(DISABLE_ENV_VAR, "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def normalize_skill_name(raw: str) -> str:
    """Normalize a qualified or bare skill identifier to its canonical lowercase name."""
    cleaned = raw.strip().strip("\"'")
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    if "\\" in cleaned:
        cleaned = cleaned.rsplit("\\", 1)[-1]
    return cleaned.strip().lower()


def extract_skill_name_from_path(path_value: str) -> str | None:
    """Return the normalized skill name when *path_value* ends in ``<skill>/SKILL.md``."""
    match = _SKILL_MD_PATH_RE.search(path_value.strip())
    if not match:
        return None
    name = match.group(1).strip()
    return name.lower() if name else None


@dataclass
class SkillResidencyRecord:
    """Per-session residency state for a read or auto-loaded skill."""

    canonical_id: str
    skill_name: str
    content_digest: str = ""
    delivered_in_session: bool = True
    resident_in_context: bool = True
    last_used_seq: int = 0
    loaded_sections: str | tuple[str, ...] = "FULL"


class SkillReadTracker:
    """Thread-safe, session-scoped tracker of skills read and resident in context."""

    def __init__(self, *, session_key_provider: Callable[[], str | None] | None = None, track_sections: bool = False) -> None:
        self._track_sections = track_sections
        self._lock = threading.Lock()
        self._read_by_session: dict[str, set[str]] = {}
        self._records_by_session: dict[str, dict[str, SkillResidencyRecord]] = {}
        self._session_start_by_session: dict[str, set[str]] = {}
        self._startup_seeded_by_session: dict[str, set[str]] = {}
        self._tail_read_by_session: dict[str, set[str]] = {}
        self._pending_batch_reads: dict[str, set[str]] = {}
        self._touched_by_session: dict[str, dict[str, None]] = {}
        self._seq: int = 0
        self._session_key_provider = session_key_provider

    def _resolve_session_key(self, session_key: str | None = None) -> str:
        if session_key:
            return session_key
        if self._session_key_provider is not None:
            current = self._session_key_provider()
            if current:
                return current
        return DEFAULT_SESSION_KEY

    def register_session_start_skills(
        self,
        names: Iterable[str],
        *,
        session_key: str | None = None,
    ) -> frozenset[str]:
        normalized = {normalize_skill_name(n) for n in names if n}
        normalized.discard("")
        key = self._resolve_session_key(session_key)
        with self._lock:
            registered = self._session_start_by_session.setdefault(key, set())
            registered.update(normalized)
            return frozenset(registered)

    def session_start_skill_names(self, *, session_key: str | None = None) -> frozenset[str]:
        key = self._resolve_session_key(session_key)
        with self._lock:
            return frozenset(self._session_start_by_session.get(key, ()))

    def reconcile_startup_skills(
        self,
        *,
        mandatory_names: Iterable[str],
        full_deltas: Iterable[tuple[str, str, str]],
        session_key: str | None = None,
    ) -> None:
        """Synchronize Layer 0 startup residency in both directions without touching Layer 2 tail reads."""
        norm_mandatory = {normalize_skill_name(n) for n in mandatory_names if n}
        norm_mandatory.discard("")
        norm_full: dict[str, tuple[str, str]] = {}
        for name, cid, digest in full_deltas:
            norm = normalize_skill_name(name)
            if norm:
                norm_full[norm] = (cid or f"local/{norm}", digest or "")
        all_start = norm_mandatory | set(norm_full)
        key = self._resolve_session_key(session_key)
        with self._lock:
            prev_seeded = self._startup_seeded_by_session.get(key, set())
            tail_reads = self._tail_read_by_session.get(key, set())
            records = self._records_by_session.setdefault(key, {})
            resident_names = self._read_by_session.setdefault(key, set())
            self._session_start_by_session[key] = set(all_start)

            removed = prev_seeded - set(norm_full)
            for name in removed:
                if name in tail_reads:
                    continue
                resident_names.discard(name)
                rec = records.get(name)
                if rec is not None:
                    rec.resident_in_context = False

            for name, (cid, digest) in norm_full.items():
                existing = records.get(name)
                resident_names.add(name)
                if existing is not None and existing.resident_in_context and existing.loaded_sections == "FULL":
                    records[name] = SkillResidencyRecord(
                        canonical_id=cid,
                        skill_name=name,
                        content_digest=digest or existing.content_digest,
                        delivered_in_session=True,
                        resident_in_context=True,
                        last_used_seq=existing.last_used_seq,
                        loaded_sections="FULL",
                    )
                else:
                    self._seq += 1
                    records[name] = SkillResidencyRecord(
                        canonical_id=cid,
                        skill_name=name,
                        content_digest=digest or (existing.content_digest if existing else ""),
                        delivered_in_session=True,
                        resident_in_context=True,
                        last_used_seq=self._seq,
                        loaded_sections="FULL",
                    )

            self._startup_seeded_by_session[key] = set(norm_full)

    def mark_read(
        self,
        skill_name: str,
        *,
        session_key: str | None = None,
        canonical_id: str = "",
        content_digest: str = "",
        resident_in_context: bool = True,
        delivered_in_session: bool = True,
        loaded_sections: str | tuple[str, ...] = "FULL",
        section: str | None = None,
    ) -> None:
        normalized = normalize_skill_name(skill_name)
        if not normalized:
            return
        if section is not None:
            cleaned = section.strip()
            if cleaned:
                loaded_sections = (cleaned,)
        key = self._resolve_session_key(session_key)
        with self._lock:
            self._seq += 1
            records = self._records_by_session.setdefault(key, {})
            existing = records.get(normalized)
            was_full_resident = bool(
                existing is not None and existing.resident_in_context and existing.loaded_sections == "FULL"
            ) or (normalized in self._read_by_session.get(key, ()))
            cid = canonical_id or (existing.canonical_id if existing else f"local/{normalized}")
            digest = content_digest or (existing.content_digest if existing else "")
            same = existing and existing.canonical_id == cid and existing.content_digest == digest
            if loaded_sections != "FULL":
                if existing is not None and existing.resident_in_context and existing.loaded_sections == "FULL":
                    loaded_sections = "FULL"
                elif same and existing.resident_in_context and existing.loaded_sections != "FULL":
                    loaded_sections = tuple(dict.fromkeys((*existing.loaded_sections, *loaded_sections)))
            full_resident = resident_in_context and loaded_sections == "FULL"
            if full_resident:
                if key in self._pending_batch_reads and not was_full_resident:
                    self._pending_batch_reads[key].add(normalized)
                self._read_by_session.setdefault(key, set()).add(normalized)
                self._tail_read_by_session.setdefault(key, set()).add(normalized)
            else:
                self._read_by_session.setdefault(key, set()).discard(normalized)
                self._tail_read_by_session.setdefault(key, set()).discard(normalized)
            records[normalized] = SkillResidencyRecord(
                canonical_id=cid,
                skill_name=normalized,
                content_digest=digest,
                delivered_in_session=delivered_in_session or (existing.delivered_in_session if same else False),
                resident_in_context=resident_in_context,
                last_used_seq=self._seq,
                loaded_sections=loaded_sections,
            )

    def prune_deliveries(
        self, retained: dict[str, set[str]], *, session_key: str
    ) -> None:
        with self._lock:
            for name, record in self._records_by_session.get(session_key, {}).items():
                sections = retained.get(record.canonical_id)
                if sections is None:
                    continue
                if "" in sections:
                    continue
                self._tail_read_by_session.get(session_key, set()).discard(name)
                if name in self._startup_seeded_by_session.get(session_key, ()):
                    continue
                self._read_by_session.get(session_key, set()).discard(name)
                self._pending_batch_reads.get(session_key, set()).discard(name)
                record.loaded_sections = tuple(sorted(sections))
                record.resident_in_context = bool(sections)

    def revoke(self, canonical_ids: Collection[str], *, session_key: str | None = None) -> None:
        key = self._resolve_session_key(session_key)
        with self._lock:
            for name, record in self._records_by_session.get(key, {}).items():
                if record.canonical_id not in canonical_ids:
                    continue
                record.resident_in_context = False
                self._read_by_session.get(key, set()).discard(name)
                self._session_start_by_session.get(key, set()).discard(name)
                self._startup_seeded_by_session.get(key, set()).discard(name)
                self._tail_read_by_session.get(key, set()).discard(name)
                self._pending_batch_reads.get(key, set()).discard(name)

    def has_read(self, skill_name: str, *, session_key: str | None = None) -> bool:
        """Return True only when the skill is currently resident in context (and not pending same-batch)."""
        normalized = normalize_skill_name(skill_name)
        if not normalized:
            return False
        key = self._resolve_session_key(session_key)
        with self._lock:
            if normalized in self._pending_batch_reads.get(key, ()):
                return False
            return normalized in self._read_by_session.get(key, ())

    def is_resident(
        self,
        skill_name: str,
        *,
        content_digest: str = "",
        session_key: str | None = None,
    ) -> bool:
        normalized = normalize_skill_name(skill_name)
        if not normalized:
            return False
        key = self._resolve_session_key(session_key)
        with self._lock:
            if normalized in self._pending_batch_reads.get(key, ()):
                return False
            rec = self._records_by_session.get(key, {}).get(normalized)
            if rec is None or not rec.resident_in_context or rec.loaded_sections != "FULL":
                return False
            if content_digest and rec.content_digest and rec.content_digest != content_digest:
                return False
            return True

    def was_delivered(self, skill_name: str, *, session_key: str | None = None) -> bool:
        normalized = normalize_skill_name(skill_name)
        if not normalized:
            return False
        key = self._resolve_session_key(session_key)
        with self._lock:
            rec = self._records_by_session.get(key, {}).get(normalized)
            return bool(rec and rec.delivered_in_session)

    def resident_keys(self, *, session_key: str | None = None) -> frozenset[tuple[str, str]]:
        """Return ``(canonical_id, content_digest)`` pairs currently resident in context."""
        key = self._resolve_session_key(session_key)
        with self._lock:
            records = self._records_by_session.get(key, {})
            return frozenset(
                (r.canonical_id, r.content_digest)
                for r in records.values()
                if r.resident_in_context and r.loaded_sections == "FULL"
            )

    def records(self, *, session_key: str | None = None) -> list[SkillResidencyRecord]:
        return self.most_recent_records(session_key=session_key, resident_only=False)

    def most_recent_records(
        self,
        *,
        session_key: str | None = None,
        resident_only: bool = True,
    ) -> list[SkillResidencyRecord]:
        """Return skill records ordered most-recently-used first.

        ``resident_only=True`` (default) prevents a subsequent compaction from
        resurrecting skills that an earlier compaction already evicted.
        """
        key = self._resolve_session_key(session_key)
        with self._lock:
            records = [
                r
                for r in self._records_by_session.get(key, {}).values()
                if not resident_only or r.resident_in_context
            ]
        records.sort(key=lambda r: r.last_used_seq, reverse=True)
        return records

    def apply_compaction(
        self,
        restored_names: Iterable[str],
        *,
        session_key: str | None = None,
        pinned_skill_ids: Iterable[str] = (),
        always_enabled: Iterable[str] = (),
    ) -> tuple[str, ...]:
        """Mark only ``restored_names`` (plus Class 1 session-start & pinned skills) as ``resident_in_context``; evict all others.

        Returns the tuple of evicted skill names so callers can log/inspect eviction.
        """
        restored_set = {normalize_skill_name(n) for n in restored_names if n}
        restored_set.update(normalize_skill_name(n) for n in pinned_skill_ids if n)
        restored_set.update(normalize_skill_name(n) for n in always_enabled if n)
        restored_set.discard("")
        key = self._resolve_session_key(session_key)
        evicted: list[str] = []
        with self._lock:
            restored_set.update(self._session_start_by_session.get(key, ()))
            records = self._records_by_session.setdefault(key, {})
            resident_names = self._read_by_session.setdefault(key, set())
            for name, rec in records.items():
                if name in restored_set and rec.loaded_sections == "FULL":
                    rec.resident_in_context = True
                    resident_names.add(name)
                else:
                    if rec.resident_in_context:
                        evicted.append(name)
                    rec.resident_in_context = False
                    resident_names.discard(name)
                    self._tail_read_by_session.get(key, set()).discard(name)
            # Also drop any legacy names not in records unless restored.
            for name in list(resident_names):
                if name not in restored_set:
                    resident_names.discard(name)
                    self._tail_read_by_session.get(key, set()).discard(name)
                    if name not in evicted:
                        evicted.append(name)
        return tuple(evicted)

    def begin_tool_batch(self, *, session_key: str | None = None) -> None:
        """Start tracking skills read in the current assistant tool batch.

        Skills read during an in-flight batch are held in ``_pending_batch_reads``
        so a gated tool emitted in the same assistant turn cannot bypass the gate
        before the model has actually seen the ``read_skill`` result.
        """
        key = self._resolve_session_key(session_key)
        with self._lock:
            self._pending_batch_reads[key] = set()

    def commit_tool_batch(self, *, session_key: str | None = None) -> None:
        """Commit pending batch reads once the batch finishes and returns to the model."""
        key = self._resolve_session_key(session_key)
        with self._lock:
            self._pending_batch_reads.pop(key, None)

    @contextlib.contextmanager
    def tool_batch(self, *, session_key: str | None = None, active: bool = True) -> Iterator[None]:
        """Context manager guaranteeing ``commit_tool_batch`` even on exceptions or cancellation."""
        if not active:
            yield
            return
        self.begin_tool_batch(session_key=session_key)
        try:
            yield
        finally:
            self.commit_tool_batch(session_key=session_key)

    def read_skills(self, *, session_key: str | None = None) -> frozenset[str]:
        key = self._resolve_session_key(session_key)
        with self._lock:
            pending = self._pending_batch_reads.get(key, ())
            return frozenset(n for n in self._read_by_session.get(key, ()) if n not in pending)

    def clear(self, *, session_key: str | None = None) -> None:
        with self._lock:
            if session_key is None:
                self._read_by_session.clear()
                self._records_by_session.clear()
                self._session_start_by_session.clear()
                self._startup_seeded_by_session.clear()
                self._tail_read_by_session.clear()
                self._pending_batch_reads.clear()
                self._touched_by_session.clear()
            else:
                self._read_by_session.pop(session_key, None)
                self._records_by_session.pop(session_key, None)
                self._session_start_by_session.pop(session_key, None)
                self._startup_seeded_by_session.pop(session_key, None)
                self._tail_read_by_session.pop(session_key, None)
                self._pending_batch_reads.pop(session_key, None)
                self._touched_by_session.pop(session_key, None)

    def touched_paths(self, *, session_key: str | None = None) -> tuple[str, ...]:
        """Files this session successfully read or wrote, oldest first (cap ``TOUCHED_PATHS_MAX``)."""
        key = self._resolve_session_key(session_key)
        with self._lock:
            return tuple(self._touched_by_session.get(key, ()))

    def _touch(self, raw_path: str, key: str) -> None:
        path = posixpath.normpath(raw_path.strip().replace("\\", "/"))
        if path in ("", "."):
            return
        if os.name == "nt":
            path = path.lower()
        with self._lock:
            lru = self._touched_by_session.setdefault(key, {})
            lru.pop(path, None)
            lru[path] = None
            while len(lru) > TOUCHED_PATHS_MAX:
                lru.pop(next(iter(lru)))

    def observe_tool_call(
        self,
        tool_name: str,
        params: Mapping[str, Any],
        *,
        session_key: str | None = None,
        canonical_id: str = "",
        content_digest: str = "",
    ) -> str | None:
        """Record a skill read from a succeeded ``read_skill``, ``use_skill``, or ``read_file`` call."""
        extracted_name: str | None = None
        if tool_name in _TOUCH_TOOLS:
            touched = params.get("path") or params.get("file_path")
            if isinstance(touched, str):
                self._touch(touched, self._resolve_session_key(session_key))
        if tool_name in {"read_skill", "use_skill"}:
            raw = params.get("skill_id") or params.get("name")
            if isinstance(raw, str) and raw.strip():
                extracted_name = normalize_skill_name(raw)
        elif tool_name == "read_file":
            raw_path = params.get("path") or params.get("file_path")
            if isinstance(raw_path, str) and raw_path.strip():
                extracted_name = extract_skill_name_from_path(raw_path)

        if not extracted_name:
            return None
        key = self._resolve_session_key(session_key)
        section = params.get("section") if tool_name == "read_skill" else None
        self.mark_read(
            extracted_name,
            session_key=key,
            canonical_id=canonical_id,
            content_digest=content_digest,
            loaded_sections=(section.strip(),) if isinstance(section, str) and section.strip() else "FULL",
        )
        return extracted_name


@dataclass(frozen=True)
class SkillGateRule:
    """Declarative rule tying a tool invocation pattern to a skill and optional validator."""

    skill_name: str
    tool_name: str
    command_pattern: re.Pattern[str] | None = None
    param_key: str = "command"
    require_skill_read: bool = True
    validator: Callable[[str, Mapping[str, Any], Path | None], Any] | None = None
    rule_id: str = ""

    def matches(self, tool_name: str, params: Mapping[str, Any]) -> bool:
        if tool_name != self.tool_name:
            return False
        if self.command_pattern is None:
            return True
        value = params.get(self.param_key, "")
        if not isinstance(value, str):
            return False
        return self.command_pattern.search(value) is not None


def _strip_outer_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def _split_shell_tokens(command: str) -> list[str]:
    """Tokenize a shell command while preserving Windows backslashes and stripping outer quotes."""
    use_non_posix = os.name == "nt" or _WINDOWS_DRIVE_BACKSLASH_RE.search(command) is not None
    if use_non_posix:
        try:
            raw_tokens = shlex.split(command, posix=False)
        except ValueError:
            raw_tokens = command.split()
        return [_strip_outer_quotes(tok) for tok in raw_tokens]
    try:
        return shlex.split(command, posix=True)
    except ValueError:
        try:
            return [_strip_outer_quotes(tok) for tok in shlex.split(command, posix=False)]
        except ValueError:
            return [_strip_outer_quotes(tok) for tok in command.split()]


def _extract_gh_pr_body_args(command: str) -> tuple[str | None, str | None, bool]:
    """Return ``(inline_body, body_file, has_fill)`` parsed from a ``gh pr`` command."""
    tokens = _split_shell_tokens(command)
    inline_body: str | None = None
    body_file: str | None = None
    has_fill = False

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in {"-b", "--body"} and idx + 1 < len(tokens):
            inline_body = _strip_outer_quotes(tokens[idx + 1])
            idx += 2
            continue
        if tok.startswith("--body="):
            inline_body = _strip_outer_quotes(tok.split("=", 1)[1])
            idx += 1
            continue
        if tok.startswith("-b") and len(tok) > 2:
            inline_body = _strip_outer_quotes(tok[2:])
            idx += 1
            continue
        if tok in {"-F", "--body-file"} and idx + 1 < len(tokens):
            body_file = _strip_outer_quotes(tokens[idx + 1])
            idx += 2
            continue
        if tok.startswith("--body-file="):
            body_file = _strip_outer_quotes(tok.split("=", 1)[1])
            idx += 1
            continue
        if tok.startswith("-F") and len(tok) > 2:
            body_file = _strip_outer_quotes(tok[2:])
            idx += 1
            continue
        if tok in {"-f", "--fill", "--fill-first", "--fill-verbose"}:
            has_fill = True
        idx += 1

    return inline_body, body_file, has_fill


def _resolve_workdir(params: Mapping[str, Any], session_workdir: Path | None) -> Path | None:
    raw_wd = params.get("working_dir")
    if isinstance(raw_wd, str) and raw_wd.strip():
        candidate = Path(raw_wd.strip())
        if not candidate.is_absolute() and session_workdir is not None:
            candidate = session_workdir / candidate
        return candidate
    return session_workdir


def _git_changed_files(workdir_path: Path | None) -> list[str]:
    """Return changed repository file paths (branch diff unioned with working tree status)."""
    if workdir_path is None or not workdir_path.exists():
        return []

    def _run_git(args: list[str]) -> list[str] | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(workdir_path), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                **windows_no_window_kwargs(),
            )
        except Exception:  # noqa: BLE001
            return None
        if proc.returncode != 0:
            return None
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]

    branch_files: list[str] = []
    for git_args in (
        ["diff", "--name-only", "origin/HEAD...HEAD"],
        ["diff", "--name-only", "origin/main...HEAD"],
        ["diff", "--name-only", "origin/master...HEAD"],
        ["diff", "--name-only", "HEAD~1..HEAD"],
    ):
        files = _run_git(git_args)
        if files is not None:
            branch_files = files
            break

    status_files: list[str] = []
    status_lines = _run_git(["status", "--porcelain"])
    if status_lines:
        for line in status_lines:
            path_part = line[3:].strip() if len(line) > 3 else line.strip()
            if " -> " in path_part:
                path_part = path_part.rsplit(" -> ", 1)[-1].strip()
            if path_part:
                status_files.append(path_part)

    return list(dict.fromkeys([*branch_files, *status_files]))


def _extract_markdown_section(body: str, heading: str) -> str:
    """Return the content under *heading* up to the next heading of same or higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    pattern = re.compile(rf"(?m)^{re.escape(heading)}[ \t]*$")
    match = pattern.search(body)
    if not match:
        return ""
    rest = body[match.end() :]
    next_heading = re.search(rf"(?m)^#{{1,{level}}}\s+", rest)
    return rest[: next_heading.start()] if next_heading else rest


def _is_ui_path(path_str: str) -> bool:
    normalized = path_str.replace("\\", "/").lower()
    return normalized.startswith(_UI_PATH_PREFIXES) or normalized.endswith(_UI_PATH_SUFFIXES)


def _is_backend_path(path_str: str) -> bool:
    normalized = path_str.replace("\\", "/").lower()
    return normalized.startswith(_BACKEND_PATH_PREFIXES) or normalized.endswith(_BACKEND_PATH_SUFFIXES)


def validate_ship_pr_command(
    tool_name: str,
    params: Mapping[str, Any],
    session_workdir: Path | None,
) -> str | None:
    """Validate PR body structure, PII hygiene, and change-matched evidence for ``gh pr create|edit``."""
    command = params.get("command", "")
    if not isinstance(command, str):
        return None

    is_create = _GH_PR_CREATE_RE.search(command) is not None
    is_edit = _GH_PR_EDIT_RE.search(command) is not None
    if not is_create and not is_edit:
        return None

    inline_body, body_file, has_fill = _extract_gh_pr_body_args(command)

    if is_edit and inline_body is None and body_file is None:
        return None

    issues: list[str] = []
    body_text: str | None = None

    if is_create and inline_body is None and body_file is None:
        if has_fill:
            issues.append(
                "Do not rely on --fill alone for `gh pr create`; pass an explicit --body or --body-file "
                "containing all 4 required PR sections and evidence."
            )
        else:
            issues.append(
                "Missing PR body: `gh pr create` must pass --body or --body-file containing all 4 required "
                "PR sections (`## Problem`, `## Solution`, `## Changes`, `## Evidences`)."
            )
    elif body_file is not None:
        if body_file.strip() == "-":
            issues.append(
                "Cannot validate PR body from stdin (`--body-file -` / `-F -`); write the PR body to a "
                "temporary file and pass `--body-file <path>` so the gate can validate it."
            )
        else:
            resolved_wd = _resolve_workdir(params, session_workdir)
            file_path = Path(body_file)
            if not file_path.is_absolute() and resolved_wd is not None:
                file_path = resolved_wd / file_path
            if not file_path.is_file():
                issues.append(f"PR body file does not exist or cannot be read: {file_path}")
            else:
                try:
                    body_text = file_path.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    issues.append(f"Failed to read PR body file {file_path}: {exc}")
    elif inline_body is not None:
        body_text = inline_body

    if body_text is not None:
        body_text = body_text.replace("\r\n", "\n").replace("\r", "\n")

        missing_headings = [
            h for h in _REQUIRED_PR_HEADINGS if not re.search(rf"(?m)^{re.escape(h)}[ \t]*$", body_text)
        ]
        if missing_headings:
            issues.append("Missing required PR body heading(s): " + ", ".join(missing_headings))

        home_matches = _LOCAL_HOME_PATH_RE.findall(body_text)
        if home_matches:
            issues.append(
                "PR body contains unredacted local home path(s); replace with `<REPO_ROOT>` or `<HOME>`: "
                + ", ".join(dict.fromkeys(home_matches[:3]))
            )

        changed_files = _git_changed_files(_resolve_workdir(params, session_workdir))
        if any(_is_ui_path(p) for p in changed_files):
            evidences_section = _extract_markdown_section(body_text, "## Evidences")
            if not _VISUAL_EVIDENCE_RE.search(evidences_section):
                issues.append(
                    "Changed files include UI paths, so `## Evidences` must include visual evidence "
                    "(markdown image `![...](...)`, `<img>`, or a `.png`/`.jpg`/`.gif`/`.webm`/`.mp4` link)."
                )

        if any(_is_backend_path(p) for p in changed_files):
            e2e_section = _extract_markdown_section(body_text, "### 1. Functional End-to-End Validation")
            if not _NON_EMPTY_FENCE_RE.search(e2e_section):
                issues.append(
                    "Changed files include Python/backend paths, so `### 1. Functional End-to-End Validation` "
                    "must include at least one non-empty fenced code block (```) with scrubbed runtime/E2E logs."
                )

    if not issues:
        return None

    numbered = "\n".join(f"{idx}. {msg}" for idx, msg in enumerate(issues, start=1))
    return (
        "Error: Skill gate blocked `gh pr` command. Fix the following PR requirements before retrying:\n"
        f"{numbered}"
    )


def builtin_skill_gate_rules() -> tuple[SkillGateRule, ...]:
    """Return built-in enforcement rules active even when SKILL.md has no frontmatter rules."""
    return (
        SkillGateRule(
            skill_name="ship",
            tool_name="exec",
            command_pattern=_GH_PR_CREATE_OR_EDIT_RE,
            require_skill_read=True,
            validator=validate_ship_pr_command,
            rule_id="builtin:ship:gh_pr_create_or_edit",
        ),
        SkillGateRule(
            skill_name="ship",
            tool_name="exec",
            command_pattern=_GH_PR_MERGE_RE,
            require_skill_read=True,
            validator=None,
            rule_id="builtin:ship:gh_pr_merge",
        ),
    )


def parse_frontmatter_rules(skill_name: str, frontmatter: Mapping[str, Any]) -> list[SkillGateRule]:
    """Parse optional ``require_before_tool`` entries from a skill's YAML frontmatter."""
    raw_entries = frontmatter.get("require_before_tool")
    if not isinstance(raw_entries, list):
        return []
    canonical_skill = normalize_skill_name(skill_name)
    if not canonical_skill:
        return []
    rules: list[SkillGateRule] = []
    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, Mapping):
            continue
        tool_name = entry.get("tool")
        if not isinstance(tool_name, str) or not tool_name.strip():
            continue
        regex_raw = entry.get("command_regex") or entry.get("pattern")
        compiled: re.Pattern[str] | None = None
        if isinstance(regex_raw, str) and regex_raw.strip():
            try:
                compiled = re.compile(regex_raw)
            except re.error as exc:
                logger.warning(
                    "skill_gate.invalid_regex skill={} index={} regex={!r} error={}",
                    canonical_skill,
                    idx,
                    regex_raw,
                    exc,
                )
                continue
        param_key = str(entry.get("param") or "command")
        require_read = bool(entry.get("require_skill_read", True))
        rules.append(
            SkillGateRule(
                skill_name=canonical_skill,
                tool_name=tool_name.strip(),
                command_pattern=compiled,
                param_key=param_key,
                require_skill_read=require_read,
                validator=None,
                rule_id=f"frontmatter:{canonical_skill}:{idx}",
            )
        )
    return rules


def load_rules_from_skill_md(skill_md_path: Path, *, fallback_name: str | None = None) -> list[SkillGateRule]:
    """Load declarative ``require_before_tool`` rules directly from a ``SKILL.md`` file."""
    try:
        raw = skill_md_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    frontmatter, _ = parse_frontmatter(raw, line_fallback=True, preserve_body_whitespace=True)
    skill_name = str(frontmatter.get("name") or fallback_name or skill_md_path.parent.name)
    return parse_frontmatter_rules(skill_name, frontmatter)


def discover_rules_from_registry(skill_registry: Any) -> list[SkillGateRule]:
    """Discover ``require_before_tool`` rules from every skill known to *skill_registry*."""
    if skill_registry is None:
        return []
    list_all = getattr(skill_registry, "list_all", None)
    if not callable(list_all):
        return []
    try:
        metas = list_all()
    except Exception:  # noqa: BLE001
        return []
    discovered: list[SkillGateRule] = []
    for meta in metas:
        name = getattr(meta, "name", "")
        raw_fm = getattr(meta, "raw_frontmatter", None)
        if isinstance(raw_fm, Mapping):
            discovered.extend(parse_frontmatter_rules(name, raw_fm))
    return discovered


class SkillEnforcementGate:
    """``ToolGate`` enforcing skill-read prerequisites and pre-tool validators."""

    name: str = "skill_enforcement_gate"

    def __init__(
        self,
        tracker: SkillReadTracker | None = None,
        *,
        rules: Sequence[SkillGateRule] | None = None,
        skill_registry_provider: Callable[[], Any] | None = None,
        include_builtins: bool = True,
    ) -> None:
        self.tracker = tracker or SkillReadTracker()
        self._static_rules: tuple[SkillGateRule, ...] = tuple(
            [
                *(builtin_skill_gate_rules() if include_builtins else ()),
                *(rules or ()),
            ]
        )
        self._skill_registry_provider = skill_registry_provider
        self._cache_lock = threading.Lock()
        self._cached_registry_key: Any = None
        self._cached_registry_rules: tuple[SkillGateRule, ...] = ()

    def _discovered_rules(self) -> tuple[SkillGateRule, ...]:
        if self._skill_registry_provider is None:
            return ()
        registry = self._skill_registry_provider()
        if registry is None:
            return ()
        list_all = getattr(registry, "list_all", None)
        if not callable(list_all):
            return ()
        try:
            metas = list_all()
        except Exception:  # noqa: BLE001
            return ()
        snapshot_key = (
            id(registry),
            tuple(
                (
                    getattr(m, "name", ""),
                    str(getattr(m, "path", "")),
                    id(getattr(m, "raw_frontmatter", None)),
                )
                for m in metas
            ),
        )
        with self._cache_lock:
            if snapshot_key == self._cached_registry_key:
                return self._cached_registry_rules
        discovered: list[SkillGateRule] = []
        for meta in metas:
            name = getattr(meta, "name", "")
            raw_fm = getattr(meta, "raw_frontmatter", None)
            if isinstance(raw_fm, Mapping):
                discovered.extend(parse_frontmatter_rules(name, raw_fm))
        result = tuple(discovered)
        with self._cache_lock:
            self._cached_registry_key = snapshot_key
            self._cached_registry_rules = result
        return result

    def _effective_rules(self) -> Iterable[SkillGateRule]:
        yield from self._static_rules
        yield from self._discovered_rules()

    @staticmethod
    def _emit_gate_telemetry(
        *,
        tool_name: str,
        required_skills: list[str],
        outcome: str,
        missing_skills: list[str],
    ) -> None:
        try:
            from raven.skills.telemetry import record_skill_gate

            record_skill_gate(
                tool_name=tool_name,
                required_skills=required_skills,
                outcome=outcome,
                missing_skills=missing_skills,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("skill.gate telemetry emit failed: {}", type(exc).__name__)

    async def adjudicate(
        self,
        name: str,
        params: Mapping[str, Any],
        *,
        session_workdir: Path | None,
    ) -> str | None:
        if skill_gates_disabled():
            return None

        matched_rules = [rule for rule in self._effective_rules() if rule.matches(name, params)]
        if not matched_rules:
            return None
        required_skills = list(dict.fromkeys(r.skill_name for r in matched_rules))

        for rule in matched_rules:
            if rule.require_skill_read and not self.tracker.has_read(rule.skill_name):
                reason = (
                    f"Skill '{rule.skill_name}' must be read before running `{name}` for this action. "
                    f"Call `read_skill(\"local/{rule.skill_name}\")` (or read its `SKILL.md`) first, then retry."
                )
                logger.warning(
                    "skill_gate.block skill={} tool={} rule={} reason={}",
                    rule.skill_name,
                    name,
                    rule.rule_id or rule.skill_name,
                    "skill_not_read",
                )
                missing_skills = list(
                    dict.fromkeys(
                        r.skill_name
                        for r in matched_rules
                        if r.require_skill_read and not self.tracker.has_read(r.skill_name)
                    )
                )
                self._emit_gate_telemetry(
                    tool_name=name,
                    required_skills=required_skills,
                    outcome="block",
                    missing_skills=missing_skills,
                )
                return f"Error: {reason}"

            if rule.validator is not None:
                if inspect.iscoroutinefunction(rule.validator):
                    verdict = await rule.validator(name, params, session_workdir)
                else:
                    verdict = await asyncio.to_thread(rule.validator, name, params, session_workdir)
                if verdict is not None:
                    logger.warning(
                        "skill_gate.block skill={} tool={} rule={} reason={}",
                        rule.skill_name,
                        name,
                        rule.rule_id or rule.skill_name,
                        "validator_failed",
                    )
                    self._emit_gate_telemetry(
                        tool_name=name,
                        required_skills=required_skills,
                        outcome="block",
                        missing_skills=[],
                    )
                    return verdict

            logger.info(
                "skill_gate.allow skill={} tool={} rule={} reason={}",
                rule.skill_name,
                name,
                rule.rule_id or rule.skill_name,
                "checks_passed",
            )
        self._emit_gate_telemetry(
            tool_name=name,
            required_skills=required_skills,
            outcome="allow",
            missing_skills=[],
        )
        return None


__all__ = [
    "DEFAULT_SESSION_KEY",
    "DISABLE_ENV_VAR",
    "SkillEnforcementGate",
    "SkillGateRule",
    "SkillReadTracker",
    "SkillResidencyRecord",
    "builtin_skill_gate_rules",
    "discover_rules_from_registry",
    "extract_skill_name_from_path",
    "load_rules_from_skill_md",
    "normalize_skill_name",
    "parse_frontmatter_rules",
    "skill_gates_disabled",
    "validate_ship_pr_command",
]
