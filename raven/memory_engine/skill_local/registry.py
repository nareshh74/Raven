"""SkillRegistry — data layer for skills.

Pure IO + frontmatter parsing + dependency checking. No rendering, no
retrieval logic; callers reach it through :class:`LocalSkillCatalog`. Three
pool layers, and the three-namespace metadata lookup
(``raven > nanobot > openclaw``).

Layers (highest priority first):

  workspace : ``<workspace>/skills/``      — user's session/project pool
  external  : each ``skillForge.localDirs`` entry — user's curated libraries
  builtin   : packaged ``raven/memory_engine/skills/`` — ships with the install

Disk layout supported per layer (auto-detected per top-level dir):

  Flat (legacy):
    <root>/<skill>/SKILL.md
        → source = layer label (``workspace`` / ``external`` / ``builtin``)

  Nested (mirror from skill_library):
    <root>/<source>/<skill>/SKILL.md
        → source = ``<source>`` (e.g. ``anthropics``, ``antigravity``,
          ``awesome:foo/bar``)

External callers should go through :class:`SkillService`; this module
is an internal data layer.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import stat
import threading
import time
from collections.abc import Collection
from pathlib import Path

from raven.memory_engine.skill_local.types import SkillMeta
from raven.utils.skill_meta import (
    nested_metadata as _parse_nested_metadata,
)
from raven.utils.skill_meta import (
    resolve_always as _resolve_always,
)
from raven.utils.text import parse_frontmatter

log = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)
_PATH_ALIASES = ("paths", "globs", "applyTo")


def _coerce_str_tuple(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        cleaned = raw.strip()
        return (cleaned,) if cleaned else ()
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    out.append(cleaned)
        return tuple(out)
    return ()


def _coerce_bool(raw: object, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        lower = raw.strip().lower()
        if lower in {"true", "1", "yes"}:
            return True
        if lower in {"false", "0", "no", ""}:
            return False
    return default


def _coerce_int(raw: object, default: int = 0) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _resolve_paths_aliases(frontmatter: dict, nested: dict) -> tuple[str, ...]:
    """Resolve ``paths`` / ``globs`` / ``applyTo`` aliases, rejecting conflicting values."""
    seen: list[tuple[str, tuple[str, ...]]] = []
    for source_map in (nested, frontmatter):
        if not isinstance(source_map, dict):
            continue
        for alias in _PATH_ALIASES:
            if alias in source_map and source_map[alias] is not None:
                vals = _coerce_str_tuple(source_map[alias])
                seen.append((alias, vals))
    if not seen:
        return ()
    canonical = seen[0][1]
    canonical_set = set(canonical)
    for alias, vals in seen[1:]:
        if set(vals) != canonical_set:
            raise ValueError(
                f"Conflicting path scope aliases in SKILL.md frontmatter: "
                f"'{seen[0][0]}'={list(canonical)!r} vs '{alias}'={list(vals)!r}"
            )
    return canonical


def extract_markdown_headings(content: str, *, max_tokens: int = 40) -> tuple[str, ...]:
    """Extract H1-H3 Markdown headings capped at approximately ``max_tokens`` words."""
    if not content:
        return ()
    headings: list[str] = []
    token_count = 0
    for match in _HEADING_RE.finditer(content):
        text = " ".join(match.group(1).strip().strip("#").strip().split())
        if not text:
            continue
        words = text.split()
        if token_count + len(words) > max_tokens:
            remaining = max_tokens - token_count
            if remaining > 0:
                headings.append(" ".join(words[:remaining]))
            break
        headings.append(text)
        token_count += len(words)
    return tuple(headings)


def compute_skill_digest(raw_text: str) -> str:
    """Return the SHA-256 hex digest of a SKILL.md document."""
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


# Default builtin skills directory.
#
# Resolves to ``raven/memory_engine/skills/`` — the built-in markdown
# library lives under the memory_engine package alongside the skill code
# itself.
_DEFAULT_BUILTIN_SKILLS_DIR = Path(__file__).parent.parent / "skills"


def build_skill_meta(
    skill_dir: Path,
    source: str,
    *,
    always_enabled: bool = True,
    transient: list[bool] | None = None,
) -> SkillMeta | None:
    """Read ``<skill_dir>/SKILL.md`` into a :class:`SkillMeta`.

    Returns ``None`` when the file is missing or unreadable (including a
    non-UTF-8 body), so one broken skill never hides its siblings. ``transient``
    receives ``True`` when the failure was an ``OSError`` (a sharing lock may clear).
    """
    skill_file = skill_dir / "SKILL.md"
    try:
        body = skill_file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    except OSError as exc:
        # A denied (EACCES / winerror 5) or non-file SKILL.md will not clear: skip it now, cached by
        # its stamp, so it never makes a scan incomplete. Sharing violations stay transient.
        if _persistent_denial(exc):
            log.warning("Skipping unreadable skill %s: %s", skill_file, exc)
        elif transient is not None:
            transient.append(True)
        return None

    frontmatter, content = parse_frontmatter(body, line_fallback=True, preserve_body_whitespace=True)
    nested = _parse_nested_metadata(frontmatter.get("metadata", ""))
    requires = nested.get("requires", {}) if isinstance(nested.get("requires"), dict) else {}
    always = _resolve_always(frontmatter, nested)
    always_apply = _coerce_bool(
        nested.get("always_apply") if "always_apply" in nested else frontmatter.get("always_apply"),
        default=False,
    )
    if always_apply:
        always = True
    if not always_enabled:
        always = False
        always_apply = False
    inject = _resolve_inject(frontmatter, nested)

    triggers = _coerce_str_tuple(nested.get("triggers") if "triggers" in nested else frontmatter.get("triggers"))
    keywords = _coerce_str_tuple(nested.get("keywords") if "keywords" in nested else frontmatter.get("keywords"))
    try:
        paths = _resolve_paths_aliases(frontmatter, nested)
    except ValueError as exc:
        log.warning("Skipping skill at %s: %s", skill_file, exc)
        return None
    specialists = _coerce_str_tuple(
        nested.get("specialists") if "specialists" in nested else frontmatter.get("specialists")
    )
    priority = _coerce_int(
        nested.get("priority") if "priority" in nested else frontmatter.get("priority"),
        default=0,
    )
    raw_dmi = nested.get("disable_model_invocation")
    if raw_dmi is None:
        raw_dmi = nested.get("disable-model-invocation")
    if raw_dmi is None:
        raw_dmi = frontmatter.get("disable_model_invocation")
    if raw_dmi is None:
        raw_dmi = frontmatter.get("disable-model-invocation")
    disable_model_invocation = _coerce_bool(raw_dmi, default=False)
    headings = extract_markdown_headings(content)
    content_digest = compute_skill_digest(body)

    # ``stable_key`` is the directory name. For everos it is
    # the sqlite ``skills.id`` string (the pipeline materializes
    # ``<workspace>/skills/everos/<sqlite_id>/SKILL.md``); for
    # everything else it equals the display name.
    stable_key = skill_dir.name
    # Display name prefers frontmatter ``name`` so everos skills
    # whose directory is a numeric id still surface a human-readable
    # label. Falls back to dir name for hand-authored skills lacking
    # that field.
    display_name = (frontmatter.get("name") or "").strip() or skill_dir.name
    description = " ".join(frontmatter.get("description", "").split()) or display_name

    return SkillMeta(
        id=f"{source}/{stable_key}",
        name=display_name,
        description=description,
        path=skill_file,
        content=content,
        source=source,  # type: ignore[arg-type]
        always=always,
        inject=inject,
        requires=requires,
        raw_frontmatter=frontmatter,
        triggers=triggers,
        keywords=keywords,
        paths=paths,
        specialists=specialists,
        priority=priority,
        always_apply=always_apply,
        disable_model_invocation=disable_model_invocation,
        headings=headings,
        content_digest=content_digest,
    )


_VANISHED = (FileNotFoundError, NotADirectoryError)  # a path that is gone is a complete answer


_UNREAD_RETRY_LIMIT = 8  # backed-off retries after which a failing SKILL.md stops holding the scan incomplete


def _persistent_denial(exc: OSError) -> bool:
    """Access denied / not a file will not clear by itself; a Windows sharing or lock violation (32/33) will."""
    if isinstance(exc, IsADirectoryError):
        return True
    winerror = getattr(exc, "winerror", None)
    return isinstance(exc, PermissionError) and winerror not in (32, 33) and (exc.errno == 13 or winerror == 5)


class _ChangeWatch:
    _RETRY_SECONDS = 60.0
    _RECONCILE_SECONDS = 30.0  # notifications can be missed (remote shares): stat-check this often
    """Kernel directory-change notification per root (Windows); inert elsewhere.

    ``poll`` is a zero-timeout wait per root: no thread, no stat walk, and an
    edit anywhere under a root is seen on the very next call.
    """

    def __init__(self) -> None:
        self._handles: dict[str, int] = {}
        self._failed: dict[str, float] = {}
        self._ids: dict[str, tuple[int, int] | None] = {}
        self._clock = lambda: time.monotonic()
        self._reconcile_at = self._id_check_at = self._clock() + self._RECONCILE_SECONDS
        self._missing_check_at = self._clock() + 5.0
        self._guard = threading.RLock()  # poll runs outside _refresh_lock: serialize against arm/close
        self._k32 = None
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.FindFirstChangeNotificationW.restype = ctypes.c_void_p
                k32.FindFirstChangeNotificationW.argtypes = [wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD]
                k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, wintypes.DWORD]
                k32.WaitForSingleObject.restype = wintypes.DWORD
                k32.FindCloseChangeNotification.argtypes = [ctypes.c_void_p]
                self._k32 = k32
            except (OSError, AttributeError):
                self._k32 = None

    @property
    def active(self) -> bool:
        return self._k32 is not None

    @property
    def failed(self) -> bool:
        """True while an existing root could not be registered (polled by stat instead)."""
        return bool(self._failed)

    @staticmethod
    def _norm(root: str) -> str:
        return os.path.normcase(os.path.normpath(root))

    @staticmethod
    def _identity(root: str) -> tuple[int, int] | None:
        try:
            st = os.stat(root)
        except OSError:
            return None
        return st.st_dev, st.st_ino

    def reconcile_due(self) -> bool:
        """True once per interval: the caller stat-compares roots in case a notification was missed."""
        now = self._clock()
        if now < self._reconcile_at:
            return False
        self._reconcile_at = now + self._RECONCILE_SECONDS
        return True

    def _detach(self) -> dict[str, int]:
        with self._guard:
            old, self._handles = self._handles, {}
        return old

    def _close_handles(self, handles) -> None:
        for handle in handles.values():
            if handle:
                self._k32.FindCloseChangeNotification(handle)

    def close(self) -> None:
        if not self.active:
            return
        self._close_handles(self._detach())

    def arm(self, roots: list[str]) -> None:
        if not self.active:
            return
        fresh: dict[str, int] = {}
        failed: dict[str, float] = {}
        ids: dict[str, tuple[int, int] | None] = {}
        roots = list(dict.fromkeys(self._norm(r) for r in roots))  # one handle per root: none overwritten unclosed
        # file name | dir name | size | last write, whole subtree; slow registration stays outside _guard
        for root in roots:
            ids[root] = self._identity(root)  # before registering: a swap in between shows on the next poll
            handle = (
                self._k32.FindFirstChangeNotificationW(root, True, 0x1 | 0x2 | 0x8 | 0x10)
                if os.path.isdir(root)
                else None
            )
            ok = handle not in (None, 0, 2**64 - 1, 2**32 - 1)
            fresh[root] = handle if ok else 0
            if not ok and os.path.isdir(root):
                failed[root] = time.monotonic() + self._RETRY_SECONDS  # existing root that refused a watch
        with self._guard:
            old, self._handles = self._handles, fresh
            self._failed = failed
            self._ids = ids
        self._close_handles(old)

    def poll(self, roots: list[str]) -> bool:
        with self._guard:
            if {self._norm(r) for r in roots} != set(self._handles):
                return True
            now = self._clock()
            check_ids = now >= self._id_check_at
            if check_ids:
                self._id_check_at = now + self._RECONCILE_SECONDS
            check_missing = now >= self._missing_check_at
            if check_missing:
                self._missing_check_at = now + 5.0
            for root, handle in self._handles.items():
                if root in self._failed:
                    if now >= self._failed[root]:  # bounded retry, then back off again in arm()
                        return True
                elif not handle:
                    if check_missing and os.path.isdir(root):  # root appeared since arm
                        return True
                elif check_ids and self._identity(root) != self._ids.get(
                    root
                ):  # replaced at the same path: handle watches the old dir
                    return True
                elif self._k32.WaitForSingleObject(handle, 0) in (
                    0,
                    0xFFFFFFFF,
                ):  # signalled, or WAIT_FAILED: rescan + rearm
                    return True
            return False


class SkillRegistry:
    """Read-only view of the on-disk skill pool.

    Two-layer discovery: ``workspace/skills/`` takes precedence over the
    packaged ``builtin`` directory when names collide.
    """

    _BACKOFF_CAP = 30.0

    def _backoff(self, fails: int) -> float:
        return min(2.0 ** min(max(fails - 1, 0), 16), self._BACKOFF_CAP)

    def __init__(
        self,
        workspace: Path,
        builtin_skills_dir: Path | None = None,
        external_skills_dir: Path | None = None,
        extra_dirs: "list[tuple[Path, str, bool]] | None" = None,
        scan_max_depth: int = 5,
    ):
        """
        Args:
            extra_dirs: R1 multi-directory support. Each tuple is
                ``(path, name, always_enabled)``. Later entries override
                earlier on name collision. ``external_skills_dir`` is a
                legacy parameter — prepended to ``extra_dirs``.
            scan_max_depth: R2 max recursion depth for SKILL.md scanning.
        """
        self.workspace = workspace
        self.workspace_skills = workspace / "skills"
        self._scan_max_depth = scan_max_depth
        try:
            self.workspace_skills.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self._extra_dirs: list[tuple[Path, str, bool]] = []
        if external_skills_dir is not None:
            self._extra_dirs.append((external_skills_dir, "external", False))
        if extra_dirs:
            self._extra_dirs.extend(extra_dirs)
        self.builtin_skills = builtin_skills_dir or _DEFAULT_BUILTIN_SKILLS_DIR
        # Sources that need a partial rescan on the next ``list_all``.
        # Empty set + ``_metas_cache`` not None ⇒ cache is fresh.
        # Populated by :meth:`invalidate_source` so that small mutations
        # (e.g. an everos add) don't drop the whole cache.
        self._dirty_sources: dict[str, int] = {}
        # Serializes cache reads/writes against the background
        # SkillFileWatcher thread. Without it, a watcher-driven
        # ``invalidate_source`` landing mid-rebuild would set a flag
        # that ``list_all``'s tail then clears, losing the update.
        # RLock so a future caller can compose ``invalidate_*`` inside
        # a locked section without deadlocking.
        self._lock = threading.RLock()
        # Held (never with ``_lock``) while a rebuild does disk I/O, so readers
        # of the published snapshot never wait on the disk.
        self._refresh_lock = threading.Lock()
        self._clock = lambda: time.monotonic()
        # path -> (failed reads, next retry time); every access holds _lock
        self._unread: dict[str, tuple[int, float]] = {}
        self._next_unread_due: float | None = None
        self._scan_fails = 0
        self._scan_retry_at: float | None = None  # transient directory error: retry then
        self._force_bump = False
        # Immutable (metas, by_full_key, by_name) triple, swapped atomically.
        self._snapshot: tuple[list[SkillMeta], dict, dict] | None = None
        self._disk_signature: dict[str, tuple[int, ...] | None] | None = None
        self._directory_stamps: dict[str, tuple[int, ...] | None] = {}
        self._linked_stamps: dict[str, tuple[int, ...] | None] = {}
        self._disk_metas: dict[tuple[str, str, bool], tuple[tuple[int, ...], SkillMeta | None]] = {}
        self._disk_revision = 0
        self._disk_dirty = True
        self._last_complete = None  # last fully scanned catalog; served when a rescan is capped
        self._watch = _ChangeWatch()

    def __del__(self) -> None:
        try:
            self._watch.close()
        except Exception:
            pass

    @property
    def _metas_cache(self) -> list[SkillMeta] | None:
        snap = self._snapshot
        return snap[0] if snap is not None else None

    @property
    def _by_full_key(self) -> dict[tuple[str, str], SkillMeta] | None:
        snap = self._snapshot
        return snap[1] if snap is not None else None

    @property
    def _by_name(self) -> dict[str, SkillMeta] | None:
        snap = self._snapshot
        return snap[2] if snap is not None else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def revision(self) -> int:
        """Disk revision; bumps as soon as a skill is added, edited or removed.

        Warm checks use root change notifications on Windows, or a stat
        pass elsewhere. Linked paths are checked during bounded reconciliation.
        """
        return self.refresh()

    def _poll_dirty(self) -> bool:
        if self._disk_dirty:
            return True
        now = self._clock()
        with self._lock:
            if self._scan_retry_at is not None and now < self._scan_retry_at:
                return False
            if self._disk_signature is None:
                return True
            # a read/scan failed on unchanged stamps: rescan once its backoff window has elapsed
            if (self._next_unread_due is not None and now >= self._next_unread_due) or (
                self._scan_retry_at is not None and self._scan_retry_at <= now
            ):
                self._force_bump = True
                self._disk_dirty = True
                return True
        roots = [str(root) for root, _, _ in self._layers()]
        watch_active = self._watch.active
        if watch_active and self._watch.poll(roots):
            self._disk_dirty = True
        else:
            reconcile = self._watch.reconcile_due()
            if (
                (not watch_active or reconcile)
                and any(self._file_stamp(path) != stamp for path, stamp in self._linked_stamps.items())
            ) or (
                (not watch_active or self._watch.failed or reconcile)
                and any(
                    self._file_stamp(path) != stamp
                    for path, stamp in (*self._disk_signature.items(), *self._directory_stamps.items())
                )
            ):
                self._disk_dirty = True
        return self._disk_dirty

    def refresh(self, force: bool = False) -> int:
        """Rescan skill roots when a change is signalled (or ``force``).

        Disk I/O runs under ``_refresh_lock`` only. A caller that finds a
        rescan already running returns the last published revision instead of
        waiting, unless nothing has been published yet.
        """
        if force:
            self._disk_dirty = True
        if not self._poll_dirty():
            return self._disk_revision
        if not self._refresh_lock.acquire(blocking=self._disk_signature is None):
            return self._disk_revision
        try:
            if not self._disk_dirty and self._disk_signature is not None:
                return self._disk_revision
            self._disk_dirty = False
            with self._lock:
                generation = self._disk_revision
            roots = [str(root) for root, _, _ in self._layers()]
            self._watch.arm(roots)  # armed before the scan so a concurrent edit is not lost
            signature: dict[str, tuple[int, ...] | None] = {}
            directories: dict[str, tuple[int, ...] | None] = {}
            linked: dict[str, tuple[int, ...] | None] = {}
            trunc: list[bool] = []
            errs: list[bool] = []
            for root, _, _ in self._layers():
                for directory, _ in self._iter_skill_dirs(
                    root,
                    max_depth=self._scan_max_depth,
                    directory_stamps=directories,
                    linked_stamps=linked,
                    truncated=trunc,
                    errors=errs,
                ):
                    path = str(directory / "SKILL.md")
                    stamp = self._file_stamp(path, errors=errs)
                    if stamp is not None:
                        signature[path] = stamp
            with self._lock:
                if trunc or generation != self._disk_revision:
                    if trunc:
                        log.warning("Skill revision scan hit the entry cap; keeping the previous revision")
                    self._disk_dirty = True
                    return self._disk_revision
                now = self._clock()
                if errs:
                    self._scan_fails += 1
                    self._scan_retry_at = now + self._backoff(self._scan_fails)
                    log.warning("Skill scan hit a transient directory error; keeping the previous catalog")
                    return self._disk_revision
                else:
                    self._scan_retry_at = None
                    for path in [p for p in self._unread if p not in signature]:
                        del self._unread[path]  # deleted skills stop forcing rescans
                retry, self._force_bump = self._force_bump or bool(self._scan_fails), False
                for path, (n, due) in list(self._unread.items()):
                    if due <= now:
                        self._unread[path] = (n, now + self._backoff(n))
                self._next_unread_due = min((due for _, due in self._unread.values()), default=None)
                if signature != self._disk_signature or retry:
                    self._snapshot = None
                    self._disk_metas = {
                        key: cached for key, cached in self._disk_metas.items() if signature.get(key[0]) == cached[0]
                    }
                    self._disk_revision += 1
                self._disk_signature = signature
                self._directory_stamps = directories
                self._linked_stamps = linked
                return self._disk_revision
        finally:
            self._refresh_lock.release()

    def invalidate_cache(self) -> None:
        """Drop the entire cache so the next ``list_all`` re-scans disk.

        Hard reset: all sources rebuild. Prefer :meth:`invalidate_source`
        when only one logical source changed (typical: everos skill
        add / update / retire) — it skips re-tokenizing the much larger
        builtin / workspace / external sets.
        """
        with self._lock:
            self._snapshot = None
            self._dirty_sources.clear()
            self._disk_metas.clear()
            self._disk_revision += 1

    def invalidate_source(self, source: str) -> None:
        """Mark a single source dirty; next ``list_all`` rebuilds only
        that source's slice and merges it back into the existing cache.

        Triggered by :meth:`SkillService.invalidate_skill_cache(source)`
        on every EverOSEvolver write so newly materialized
        ``everos`` SKILL.md files surface to the in-process
        selector without restart, while builtin / workspace / external
        scans are spared.

        """
        with self._lock:
            self._disk_revision += 1
            self._dirty_sources[source] = self._disk_revision
            self._disk_metas = {key: value for key, value in self._disk_metas.items() if key[1] != source}

    def resolve_source_for_path(self, path: Path) -> str | None:
        """Map a SKILL.md path back to its source label.

        Mirrors :meth:`_iter_skill_dirs` rules so a filesystem-watcher
        event can be routed to the right :meth:`invalidate_source`
        without re-walking the tree:

          - ``<workspace_skills>/<skill>/SKILL.md`` → ``"workspace"``
          - ``<workspace_skills>/<src>/.../SKILL.md`` → ``<src>``
          - same for ``external_skills`` / ``builtin_skills`` with the
            corresponding layer-label default

        Returns ``None`` when the path lives outside every known layer
        root, or directly at a layer root (the iterator skips those).

        Both ``path`` and the layer roots are passed through
        ``Path.resolve(strict=False)`` before comparison. This matters
        on macOS where ``/var/...`` and ``/tmp/...`` are symlinks to
        ``/private/var/...`` and ``/private/tmp/...`` — watchfiles
        reports the realpath form, while a caller's root may still be
        the symlinked form (or vice versa). Without normalisation
        ``relative_to`` would silently miss every event.

        ``strict=False`` makes resolve a no-op for the missing tail of
        a path, so this also works for delete events whose target file
        is already gone.
        """
        try:
            resolved_path = path.resolve(strict=False)
        except OSError:
            resolved_path = path
        for root, default in self.layer_roots():
            if root is None:
                continue
            try:
                resolved_root = root.resolve(strict=False)
            except OSError:
                resolved_root = root
            try:
                rel = resolved_path.parent.relative_to(resolved_root)
            except ValueError:
                continue
            parts = rel.parts
            if not parts:
                return None  # SKILL.md directly at root — iterator skips it
            return default if len(parts) == 1 else parts[0]
        return None

    def layer_roots(self) -> list[tuple[Path, str]]:
        """Each root the scan walks, with its layer label, in scan order:
        ``workspace``, then each ``skillForge.localDirs`` entry under its own
        label, then ``builtin``."""
        return [(root, label) for root, label, _ in self._layers()]

    def _layers(self) -> list[tuple[Path, str, bool]]:
        return [
            (self.workspace_skills, "workspace", True),
            *self._extra_dirs,
            (self.builtin_skills, "builtin", True),
        ]

    def list_all(self) -> list[SkillMeta]:
        """All visible skills (compound (source, name) identity). Cached.

        Cross-source name collisions are preserved — both metas appear in
        the list. Within a single (source, name), the first physical path
        wins (later disk-redundant copies are skipped).

        Layer priority (workspace > builtin) only affects the secondary
        ``_by_name`` lookup when callers omit ``source``; the full list
        always contains every entry.

        When ``_dirty_sources`` is non-empty (typically a single source
        flagged by ``invalidate_source``), only those sources are
        rescanned and merged into the existing cache — saves the cost
        of re-tokenizing the unchanged builtin / workspace / external
        slices.

        Readers of the published snapshot do not take the disk lock; a rebuild runs under
        :attr:`_refresh_lock` and publishes by swapping :attr:`_snapshot`.
        """
        self.refresh()
        with self._lock:
            snap = self._snapshot
            if snap is not None and not self._dirty_sources:
                return snap[0]
        return self._rebuild()[0]

    def _rebuild(self) -> tuple[list[SkillMeta], dict, dict]:
        with self._refresh_lock:
            for _ in range(4):  # bounded: independent invalidators must not starve readers
                with self._lock:
                    snap = self._snapshot
                    if snap is not None and not self._dirty_sources:
                        return snap
                    if self._scan_retry_at is not None and self._clock() < self._scan_retry_at:
                        return self._last_complete or ([], {}, {})
                    dirty = self._dirty_sources.copy()
                    generation = self._disk_revision
                built = self._build_snapshot(snap, dirty, generation)
                if built is not None:
                    return built
            with self._lock:
                fallback = self._snapshot or self._last_complete
            if fallback is None:
                raise RuntimeError("skill catalog unavailable: rebuild kept racing invalidation")
            log.warning("Skill rebuild kept racing invalidation; serving the last complete catalog")
            return fallback

    def _build_snapshot(self, snap, dirty_sources: dict[str, int], generation: int):
        """Return a complete catalog (if available), or ``None`` to retry after invalidation."""
        truncated: list[bool] = []
        scan_errors: list[bool] = []
        _metas_cache = snap[0] if snap is not None else None
        _dirty_sources = dirty_sources
        # Carry over still-valid cached entries (i.e. sources NOT in
        # ``_dirty_sources``). Full rebuild path treats every source as
        # dirty, which ``filter_in`` below rejects → starts empty.
        if _metas_cache is not None:
            kept = [m for m in _metas_cache if m.source not in _dirty_sources]
            wanted_dirty = _dirty_sources
        else:
            kept = []
            wanted_dirty = None  # full scan: keep every source we find

        metas: list[SkillMeta] = list(kept)
        full_key: dict[tuple[str, str], SkillMeta] = {(m.source, m.name): m for m in kept}
        # Physical-directory dedupe runs on the directory name (a stable
        # key, possibly numeric for everos); ``full_key`` is keyed
        # by (source, display name) so by-name lookups still work when
        # display name diverges from dir name (everos writes
        # frontmatter name independently of the autoincrement-id dir).
        seen_dirs: set[tuple[str, str]] = {(m.source, m.path.parent.name) for m in kept}

        # Walk layers: workspace → extra_dirs (list order) → builtin.
        # R1: later extra_dirs override earlier on name collision.
        for root, layer_label, layer_always_enabled in self._layers():
            if root is None:
                continue
            for skill_dir, source in self._iter_skill_dirs(
                root,
                default_source=layer_label,
                max_depth=self._scan_max_depth,
                truncated=truncated,
                errors=scan_errors,
            ):
                if wanted_dirty is not None and source not in wanted_dirty:
                    continue
                dir_key = (source, skill_dir.name)
                if dir_key in seen_dirs:
                    continue
                seen_dirs.add(dir_key)
                meta = self._build_meta(
                    skill_dir,
                    source,
                    always_enabled=layer_always_enabled,
                    errors=scan_errors,
                )
                if meta is None:
                    continue
                full_key.setdefault((source, meta.name), meta)
                metas.append(meta)

        # Build _by_name: later-mounted layers override earlier (R1).
        # Iterate in layer order (workspace → extra → builtin); within
        # metas the iteration already follows this order. Last-write-wins
        # among extra_dirs, but workspace always wins (comes first in
        # layers so it's overwritten by extra? No — workspace is the
        # user's own skills and must have highest priority).
        #
        # Strategy: iterate low-to-high priority so last write wins.
        # Priority: builtin < extra_dirs[0] < ... < extra_dirs[-1] < workspace.
        n_extra = len(self._extra_dirs)
        prio: dict[str, int] = {"builtin": 0}
        for i, (_, label, _) in enumerate(self._extra_dirs):
            prio[label] = i + 1
        prio["workspace"] = n_extra + 1

        by_name: dict[str, SkillMeta] = {}
        for m in sorted(metas, key=lambda x: (prio.get(x.source, 0), x.source)):
            prev = by_name.get(m.name)
            if prev is not None and prev.source != m.source:
                log.warning(
                    "Skill '%s' from '%s' shadowed by '%s'",
                    m.name,
                    prev.source,
                    m.source,
                )
            by_name[m.name] = m  # last write wins

        # R2: startup log
        source_counts: dict[str, int] = {}
        for m in metas:
            source_counts[m.source] = source_counts.get(m.source, 0) + 1
        parts_str = " ".join(f"{s}={c}" for s, c in sorted(source_counts.items()))
        log.info(
            "LocalPool loaded: %s (total=%d)",
            parts_str,
            len(metas),
        )

        published = (metas, full_key, by_name)
        with self._lock:
            if self._disk_revision != generation:
                return None
            if scan_errors:
                self._scan_fails += 1
                self._scan_retry_at = self._clock() + self._backoff(self._scan_fails)
                log.warning("Skill scan hit a transient directory error; serving the last complete catalog")
                return self._last_complete or ([], {}, {})
            if truncated:
                if self._last_complete is not None:
                    log.warning("Skill scan hit the entry cap; serving the last complete catalog")
                    return self._last_complete
                raise RuntimeError(
                    "skill catalog unavailable: scan hit the entry cap before a complete catalog existed"
                )
            self._scan_fails, self._scan_retry_at = 0, None
            self._snapshot = self._last_complete = published
            for source, generation in dirty_sources.items():
                if self._dirty_sources.get(source) == generation:
                    del self._dirty_sources[source]
        return published

    def get(self, name: str, source: str | None = None) -> SkillMeta | None:
        """Single skill's metadata (O(1) after first list_all).

        ``source=None`` returns the priority winner (workspace > builtin >
        first mirror source alphabetical). Pass ``source=`` for an exact
        compound-key lookup.
        """
        self.refresh()
        snap = self._snapshot
        if snap is None:  # a source marked dirty since is served stale until list_all(), as before
            snap = self._rebuild()
        if source is not None:
            return snap[1].get((source, name))
        return snap[2].get(name)

    def names(self) -> list[str]:
        """Every name a source-less :meth:`get` resolves, as of the last scan."""
        snap = self._snapshot
        if snap is None:
            try:
                self.list_all()
            except RuntimeError:
                pass
            snap = self._snapshot or self._last_complete  # same last-complete fallback as list_all()/get()
        return list(snap[2]) if snap else []

    def get_body(self, name: str, source: str | None = None) -> str | None:
        """Full SKILL.md content. Resolves through ``list_all`` to handle
        nested layouts; layer priority used when ``source`` is omitted."""
        meta = self.get(name, source=source)
        if meta is None:
            return None
        try:
            return meta.path.read_text(encoding="utf-8")
        except OSError:
            return None

    def get_raw_metadata(
        self,
        name: str,
        source: str | None = None,
    ) -> dict | None:
        """Top-level frontmatter dict, as :func:`_parse_frontmatter` reads it."""
        body = self.get_body(name, source=source)
        if not body:
            return None
        return _parse_frontmatter(body)

    def check_available(
        self,
        name: str,
        source: str | None = None,
    ) -> bool:
        """True if all declared ``requires`` (bins, env) are satisfied."""
        meta = self.get(name, source=source)
        if meta is None:
            return False
        return _check_requirements(meta.requires)

    def get_missing_requirements(
        self,
        name: str,
        source: str | None = None,
    ) -> str:
        """Human-readable list of unmet requirements; empty when satisfied."""
        meta = self.get(name, source=source)
        if meta is None:
            return ""
        return _missing_requirements(meta.requires)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    _MAX_SCAN_ENTRIES = 50_000

    @staticmethod
    def _iter_skill_dirs(
        root: Path,
        default_source: str = "workspace",
        max_depth: int = 5,
        directory_stamps: dict[str, tuple[int, ...] | None] | None = None,
        linked_stamps: dict[str, tuple[int, ...] | None] | None = None,
        truncated: list[bool] | None = None,
        errors: list[bool] | None = None,
    ):
        """Yield ``(skill_dir, source)`` pairs from a bounded walk for ``SKILL.md``.

        Skip noisy subtrees, stop at skill directories and the depth limit,
        and sort only traversable children to preserve discovery precedence.
        """
        root_linked = linked_stamps is not None and (root.is_symlink() or root.is_junction())
        max_entries = SkillRegistry._MAX_SCAN_ENTRIES
        scanned = 0
        level = [(str(root), "", root_linked)]
        for depth in range(max_depth + 1):
            nxt = []
            for directory, top, linked in level:
                manual = os.path.join(directory, "SKILL.md")
                if linked:
                    linked_stamps[directory] = SkillRegistry._file_stamp(directory, errors=errors)
                    linked_stamps[manual] = SkillRegistry._file_stamp(manual, errors=errors)
                is_manual = False
                if depth:
                    try:
                        is_manual = stat.S_ISREG(os.stat(manual).st_mode)
                    except OSError as exc:
                        if errors is not None and not isinstance(exc, _VANISHED) and not _persistent_denial(exc):
                            errors.append(True)
                if is_manual:
                    if linked_stamps is not None and os.path.islink(manual):
                        # os.stat follows the link, so this stamps the target file
                        linked_stamps[manual] = SkillRegistry._file_stamp(manual, errors=errors)
                        real = os.path.realpath(manual)
                        linked_stamps[real] = SkillRegistry._file_stamp(real, errors=errors)
                    yield Path(directory), (default_source if depth == 1 else top)
                    continue
                if linked_stamps is not None and depth and os.path.islink(manual):
                    # dangling link: stamp None so recreating the target flips revision()
                    linked_stamps[manual] = None
                    linked_stamps[os.path.realpath(manual)] = None
                if directory_stamps is not None:
                    directory_stamps[directory] = SkillRegistry._file_stamp(directory, errors=errors)
                if depth == max_depth:
                    continue
                children = []
                try:
                    with os.scandir(directory) as it:
                        for entry in it:
                            scanned += 1
                            if (
                                scanned > max_entries
                            ):  # shortcut: hard cap on adversarial trees, raise if a real catalog hits it
                                if truncated is not None:
                                    truncated.append(True)
                                return
                            if (
                                entry.name == "workspaces" and os.sep == "/"
                            ):  # the old loader's "/workspaces/" test only ever matched POSIX paths
                                continue
                            try:
                                if entry.is_dir(follow_symlinks=True):
                                    child_linked = linked or (
                                        linked_stamps is not None and (entry.is_symlink() or entry.is_junction())
                                    )
                                    children.append((entry.name, entry.path, child_linked))
                                elif linked_stamps is not None and (entry.is_symlink() or entry.is_junction()):
                                    linked_stamps[entry.path] = None  # dangling dir link
                                    linked_stamps[os.path.realpath(entry.path)] = None
                            except OSError as exc:
                                if (
                                    errors is not None
                                    and not isinstance(exc, _VANISHED)
                                    and not _persistent_denial(exc)
                                ):
                                    errors.append(True)
                                continue
                except OSError as exc:
                    if _persistent_denial(exc):
                        log.warning("Skipping inaccessible skill directory %s: %s", directory, exc)
                    elif errors is not None and not isinstance(exc, _VANISHED):
                        errors.append(True)  # access error, not a vanished path: the walk is incomplete
                    continue
                nxt.extend((path, top or name, linked) for name, path, linked in sorted(children))
            level = nxt
            if not level:
                break

    @staticmethod
    def _file_stamp(path: str, *, errors: list[bool] | None = None) -> tuple[int, ...] | None:
        try:
            stat = os.stat(path)
        except OSError as exc:
            if errors is not None and not isinstance(exc, _VANISHED) and not _persistent_denial(exc):
                errors.append(True)
            return None
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino

    def _build_meta(
        self,
        skill_dir: Path,
        source: str,
        *,
        always_enabled: bool = True,
        errors: list[bool] | None = None,
    ) -> SkillMeta | None:
        path = str(skill_dir / "SKILL.md")
        stamp_errors: list[bool] = []
        stamp = self._file_stamp(path, errors=stamp_errors)
        if stamp is None:
            if stamp_errors:
                if errors is not None:
                    errors.extend(stamp_errors)
                return None
            with self._lock:
                self._unread.pop(path, None)
                self._next_unread_due = min((due for _, due in self._unread.values()), default=None)
            return None
        key = (path, source, always_enabled)
        with self._lock:
            generation = self._disk_revision
            cached = self._disk_metas.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        transient: list[bool] = []
        meta = build_skill_meta(skill_dir, source, always_enabled=always_enabled, transient=transient)
        with self._lock:
            n = self._unread.get(path, (0, 0.0))[0] + 1
            # Still failing after many backed-off retries: this file is persistently unreadable, so
            # skip it (warn) rather than keep every other skill stale or hidden.
            if meta is None and transient:
                # Past the limit it stops holding the catalog incomplete, but is never stamp-cached
                # absent: the capped backoff keeps re-reading it, so it recovers when the fault clears.
                if errors is not None and n <= _UNREAD_RETRY_LIMIT:
                    errors.extend(transient)
                # Sharing lock or similar: not cached against the stamp, retried on a capped backoff.
                self._unread[path] = (n, self._clock() + self._backoff(n))
            elif meta is None:
                self._unread.pop(path, None)  # permanent (decode) failure: the stamp caches it
                if self._disk_revision == generation:
                    self._disk_metas[key] = (stamp, None)
            else:
                self._unread.pop(path, None)
                if self._disk_revision == generation:
                    self._disk_metas[key] = (stamp, meta)
            self._next_unread_due = min((due for _, due in self._unread.values()), default=None)
        return meta


# ----------------------------------------------------------------------
# Module-level helpers (pure functions, testable in isolation)
# ----------------------------------------------------------------------


def _parse_frontmatter(content: str) -> dict | None:
    """Read SKILL.md with the importers' shared YAML and legacy-fallback rules."""
    metadata, body = parse_frontmatter(content, line_fallback=True)
    return metadata if body != content else None


def _strip_frontmatter(content: str) -> str:
    """Return the markdown body with the leading ``---...---`` frontmatter removed."""
    return parse_frontmatter(content, line_fallback=True, preserve_body_whitespace=True)[1]


# ``_parse_nested_metadata`` and ``_resolve_always`` are imported above from
# ``raven.utils.skill_meta``: the importer asks the same parser, so the two
# cannot drift into different answers about the same file.


_INJECT_MODES = {"full", "description"}


def _resolve_inject(frontmatter: dict, nested: dict) -> str:
    """Resolve the always-injection mode, nested metadata taking priority.

    Anything unrecognized falls back to ``full`` — the pre-existing
    behavior — so a typo degrades to "too much context", never to a
    silently missing skill.
    """
    raw = nested.get("inject")
    if raw is None:
        raw = frontmatter.get("inject")
    if raw is None:
        return "full"
    value = str(raw).strip().lower()
    if value not in _INJECT_MODES:
        log.warning(
            "Unrecognized 'inject' value '%s' — treated as full. Expected one of %s.",
            raw,
            "/".join(sorted(_INJECT_MODES)),
        )
        return "full"
    return value


def requires_list(requires: object, key: str) -> list[str]:
    """Normalize ``requires[<key>]`` to a list of names. Never raises.

    Every ``requires`` sub-key is optional and hand-authored, so all shapes
    turn up. Two must not be taken literally: a bare string
    (``requires: {bins: curl}``) would otherwise iterate character by
    character into a check for ``c``, ``u``, ``r``, ``l``, and a non-iterable
    (``{tools: 3}``) would raise — out of prompt assembly, which fails the
    whole turn. Both degrade to "no requirement declared" instead, so a
    malformed declaration can never silently withhold a skill or kill a turn.
    """
    if not isinstance(requires, dict):
        return []
    raw = requires.get(key)
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, (list, tuple, set)):
        return [x.strip() for x in raw if isinstance(x, str) and x.strip()]
    log.warning(
        "Ignoring 'requires.%s' of unsupported type %s — expected a string or a list of strings.",
        key,
        type(raw).__name__,
    )
    return []


def filter_by_required_tools(
    skills: "list[SkillMeta]",
    available: "Collection[str] | None",
    *,
    denied: "Collection[str] | None" = None,
) -> "list[SkillMeta]":
    """Drop skills whose ``requires.tools`` are not in ``available``.

    The one implementation of the tool gate, shared by every surface that
    renders skills into a prompt — the main agent's ``# Active Skills`` segment
    and the sub-agent prompt. A per-surface copy is how a rule like "the DAG
    guide must never reach a sub-agent" ends up enforced by a hardcoded list of
    skill names on one side and by the declaration on the other, so the next
    tool-gated skill is only remembered on one of them.

    ``available=None`` means *unknowable* (a caller built without tool
    awareness, or its lookup raised) and gates nothing: showing too much beats
    blanking the section over a wiring gap. An empty collection is a different
    statement — "this surface has no tools" — and does gate.

    ``denied`` is the other half of the same question, for a surface that cannot
    say what a reader *has* but can say what it certainly has not: a sub-agent
    is never given ``run_subagent_dag``, whatever backend runs it, so that much
    is decidable without the reader's tool list. It gates on its own, including
    when ``available`` is None, which is what lets an unknowable surface still
    keep the one rule this gate was written for.
    """
    refused = set(denied or ())
    have = None if available is None else set(available)
    if have is None and not refused:
        return list(skills)
    kept: list[SkillMeta] = []
    for m in skills:
        wants = requires_list(getattr(m, "requires", None), "tools")
        missing = [t for t in wants if t in refused or (have is not None and t not in have)]
        if missing:
            log.debug("skill %r withheld — tools not registered: %s", m.name, ", ".join(missing))
            continue
        kept.append(m)
    return kept


def _check_requirements(requires: dict) -> bool:
    """Process-static requirements only: ``bins`` and ``env``.

    ``requires.tools`` is deliberately not checked here. Tool availability is
    live runtime state owned by the agent's ToolRegistry, which this module
    cannot see, and it changes within a process (config hot-apply registers
    ``run_subagent_dag`` mid-session). The callers that hold a tool list
    enforce it instead, through :func:`filter_by_required_tools`.
    """
    for b in requires_list(requires, "bins"):
        if not shutil.which(b):
            return False
    for env in requires_list(requires, "env"):
        if not os.environ.get(env):
            return False
    return True


def _missing_requirements(requires: dict) -> str:
    missing: list[str] = []
    for b in requires_list(requires, "bins"):
        if not shutil.which(b):
            missing.append(f"CLI: {b}")
    for env in requires_list(requires, "env"):
        if not os.environ.get(env):
            missing.append(f"ENV: {env}")
    return ", ".join(missing)
