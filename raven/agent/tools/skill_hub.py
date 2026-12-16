"""``read_skill`` / ``use_skill`` — Skill Hub retrieval tools.

Two tools that complete the Skill Hub integration's progressive disclosure
(catalog -> body -> scripts). The discovery half (the scent menu, and
``find_skill`` below) names the candidates; these tools are the on-demand
fetch the LLM drives after seeing them.

``read_skill`` is the **body** route, for every source. A Hub candidate's
catalog entry is metadata-only; a local skill declaring ``inject: description``
is advertised by its digest entry alone and is excluded from BM25 routing, so
for both the body exists nowhere in context until this tool fetches it. Local
ids resolve straight from the registry, which is why this tool registers
wherever the registry does and needs no Hub endpoint. A memory-backend id
(``<memory-backend>/<id>``, an evolved skill or a case) has no file: its body is
the hit the router returned, held there by id once the menu or ``find_skill``
named it. A ``project/<name>`` id resolves against the turn's own
``.agents/skills`` index at read time, never from those held hits (the router is
shared, so a held body may belong to another session's project).

``use_skill`` is **source-agnostic**. The LLM sees one fused, source-tagged
catalog, so it should not reason about provenance — it calls ``use_skill`` with
the qualified id and the tool dispatches on the ``<source>/`` prefix:

- ``local/<name>`` — already on disk; resolve the skill dir via the registry
  and return its ``scripts/`` path. No download — for this source ``use_skill``
  is effectively a no-op resolver.
- ``<memory-backend>/<id>`` — the held hit's body, which carries no scripts.
- ``hub/<slug>`` — download + safely extract the zip into the workspace skill
  tree (so it becomes registry-discoverable), then return the ``scripts/`` path.
- ``project/<name>`` — the turn's own project directory; resolve the skill
  there and return its ``scripts/`` path. Nothing is downloaded or copied.

Both return a text blob (the ``Tool`` contract is ``-> str``): a markdown header
plus the ``scripts_dir`` line and the SKILL.md body when present.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from raven.contracts.tool import Tool, ToolResult
from raven.skill_hub.audit import record_install, write_install_meta
from raven.skill_hub.policy import SkillPolicy, is_blocked, lint_external_paths, refuses_low_safety
from raven.tracing.trace import current, current_span

__all__ = ["FindSkillTool", "ReadSkillTool", "UseSkillTool", "registry_source", "router_held_hit"]

if TYPE_CHECKING:
    from collections.abc import Iterable
    from raven.memory_engine import ProjectSkills, SkillRegistry
    from raven.memory_engine.skill_local.registry import SkillMeta
    from raven.skill_hub import SkillHubClient

logger = logging.getLogger(__name__)


def split_qualified_id(skill_id: str) -> tuple[str, str]:
    """Split ``<source>/<native_id>``. A bare id (no slash) is assumed Hub —
    that's the only source whose body/bundle is fetched remotely."""
    source, sep, native = skill_id.partition("/")
    if not sep:
        return "hub", source
    return source, native


def lookup_on_disk(registry: "SkillRegistry | None", source: str, native: str):
    """Resolve a router-namespaced id against the physical-layer registry.

    The two carry different vocabularies and must be translated, not passed
    through: ``local`` is a router namespace spanning every on-disk layer
    (``workspace`` / ``builtin`` / ``external`` / ``mirror/*``) and is never
    itself a layer, so it resolves to the layer-priority winner. Any other
    source keeps its exact compound-key lookup, which finds a skill only when a
    registry layer carries that name; the memory backend writes no files, so
    its ids resolve from the router's held hits instead.
    """
    if registry is None:
        return None
    if source == "local":
        return registry.get(native)
    return registry.get(native, source=source)


def registry_source(registry: "SkillRegistry | None", skill_id: str) -> str | None:
    """The layer an addressed skill lives in (``builtin``, ``workspace``, ``hub``, ...).

    ``local`` is an addressing namespace spanning every on-disk layer, so the id
    alone cannot say whether a skill shipped with Raven or the user wrote it.
    ``None`` when the registry holds no such skill.
    """
    source, native = split_qualified_id(skill_id)
    meta = lookup_on_disk(registry, source, native)
    found = getattr(meta, "source", None) if meta is not None else None
    return str(found) if found else None


def router_held_hit(get_router: Callable[[], Any]) -> Callable[[str], Any]:
    """Look a qualified id up among the hits the live router last returned.

    The router is read per call: a live engine swap replaces it, and the menu
    and ``find_skill`` search whichever one the engine holds now. The returned
    callable also answers ``router_available``, so a miss hint can tell whether
    ``find_skill`` could answer at all.
    """

    def lookup(qualified_id: str) -> Any:
        held = getattr(get_router(), "held_hit", None)
        return held(qualified_id) if held is not None else None

    lookup.router_available = lambda: get_router() is not None
    return lookup


def _held_miss(held_hit: "Callable[[str], Any] | None", source: str, native: str) -> str:
    """What follows a memory-backend miss.

    Nothing is held after a restart, and a search puts every id it returns back,
    so naming ``find_skill`` stays true only while a router is there to answer.
    A tool built without a router (a sub-agent's, or one whose master switch is
    off) has no search to suggest, so it names none.
    """
    miss = f"Error: no {source} skill {native!r} found."
    if held_hit is None:
        return miss
    available = getattr(held_hit, "router_available", lambda: True)
    if not available():
        return miss
    return f"{miss} Search again with find_skill; an id it returns can be read right after."


def _external_paths_note(flagged: list[str]) -> str:
    """The note a body earns when it points at another product's home directory."""
    return (
        "note: these instructions reference paths outside Raven "
        f"({', '.join(flagged)}) — another product's data. Treat those "
        "paths as unavailable instead of following them."
    )


_CLOSEST_IDS = 3
# difflib scores a name in about 3 microseconds, and the search runs on the
# event loop; past this many names a miss skips it rather than stall the loop.
_NEAR_ID_SEARCH_LIMIT = 1000


def _local_miss_hint(registry: "SkillRegistry | None", native: str, blocked: frozenset[str]) -> str:
    """What follows a ``local/<native>`` miss.

    The scent menu and ``# Active Skills`` read this same registry, so a
    local id it lacks has no body in context to point at. What helps is a near
    id, for a typo, and the directories local ids come from, for a skill file
    the model saw outside them. A near id is never one the calling tool's
    blocklist would refuse.
    """
    sentences = []
    if registry is not None:
        names = registry.names()
        if len(names) <= _NEAR_ID_SEARCH_LIMIT:
            if blocked:
                names = [name for name in names if not is_blocked(blocked, name)]
            close = difflib.get_close_matches(native, names, n=_CLOSEST_IDS)
            if close:
                sentences.append("Closest local ids: " + ", ".join(f"local/{name}" for name in close) + ".")
        roots = ", ".join(str(root) for root, _ in registry.layer_roots())
        sentences.append(f"Local ids cover only the skills under {roots}.")
    sentences.append("A SKILL.md you found outside Raven's skill directories has no id: read that file with read_file.")
    return " ".join(sentences)


def _unlinked_stat(path: Path) -> os.stat_result:
    info = os.lstat(path)
    if os.path.islink(path) or stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    ):
        raise OSError("Skill supporting paths cannot cross a link or reparse point")
    return info


def _supporting_files(skill_path: Path, limit: int) -> tuple[str | None, list[str], int]:
    skill_path = skill_path.absolute()
    if ".." in skill_path.parts:
        return None, [], 0
    base_dir = skill_path.parent
    try:
        if not stat.S_ISDIR(_unlinked_stat(base_dir).st_mode):
            return None, [], 0
        if not stat.S_ISREG(_unlinked_stat(skill_path).st_mode):
            return None, [], 0
        root = base_dir.resolve(strict=True)
        if not skill_path.resolve(strict=True).is_relative_to(root):
            return None, [], 0
    except (OSError, RuntimeError, ValueError):
        return None, [], 0

    supporting: list[str] = []
    total = 0
    directories = [base_dir]
    while directories:
        directory = directories.pop()
        try:
            if not stat.S_ISDIR(_unlinked_stat(directory).st_mode):
                continue
            if not directory.resolve(strict=True).is_relative_to(root):
                continue
            entries = sorted(directory.iterdir(), key=lambda entry: (entry.name.casefold(), entry.name))
        except (OSError, RuntimeError, ValueError):
            continue
        for entry in entries:
            if not entry.name.isprintable() or entry.name.startswith(".") or entry.name.casefold() in {
                "skill.md", "__pycache__",
            }:
                continue
            try:
                relative = entry.relative_to(base_dir)
                if ".." in relative.parts:
                    continue
                mode = _unlinked_stat(entry).st_mode
                if not entry.resolve(strict=True).is_relative_to(root):
                    continue
            except (OSError, RuntimeError, ValueError):
                continue
            if stat.S_ISDIR(mode):
                directories.append(entry)
            elif stat.S_ISREG(mode):
                total += 1
                if len(supporting) < limit:
                    supporting.append(relative.as_posix())
    return str(root), supporting, total


def _code_span(path: str) -> str:
    fence = "`"
    while fence in path:
        fence += "`"
    return f"{fence} {path} {fence}" if len(fence) > 1 else f"`{path}`"


class ReadSkillTool(Tool):
    """Fetch a candidate skill's full SKILL.md body for fine-selection.

    Policy runs here too: for an instruction-only skill the body *is* the
    payload, so a blocklisted or low-safety skill must be refused at the
    read, not just at install time (``use_skill``). This tool is the first
    place a Hub skill's detail metadata — the only
    payload carrying ``score_safety`` — is fetched, which makes it the
    authoritative enforcement point for the remote sources.
    """

    def __init__(
        self,
        client: "SkillHubClient | None" = None,
        registry: "SkillRegistry | None" = None,
        *,
        min_safety: float = 0.7,
        blocklist: "Iterable[str] | None" = None,
        blocklist_reader: "Callable[[], frozenset[str]] | None" = None,
        enabled_reader: "Callable[[], bool] | None" = None,
        allow: "Iterable[str] | None" = None,
        held_hit: "Callable[[str], Any] | None" = None,
        project: "ProjectSkills | None" = None,
        skill_forge_cfg: Any = None,
        skill_read_tracker: Any = None,
    ) -> None:
        self._client = client
        self._registry = registry
        self._enabled_reader = enabled_reader
        self._held_hit = held_hit
        self._project = project
        self._skill_forge_cfg = skill_forge_cfg
        self._skill_read_tracker = skill_read_tracker
        self._read_counts: dict[str, int] = {}
        self._turn_reads: dict[str, tuple[str | None, set[tuple[str, str, str]]]] = {}
        self._pending_delivery: dict[str, dict[str, str]] = {}
        self._policy = SkillPolicy.create(min_safety=min_safety, blocklist=blocklist, blocklist_reader=blocklist_reader)
        # A sub-agent's effective skill list: None reads every skill, an empty
        # list none, a list only the names on it -- the same narrowing its menu
        # applies, so the tool cannot read what the menu withholds.
        self._allow = None if allow is None else frozenset(allow)

    def _session_key(self) -> str:
        tracker = self._skill_read_tracker
        trace = current()
        return tracker._resolve_session_key() if tracker is not None else getattr(trace, "session_key", None) or ""

    def take_metadata(self) -> dict[str, Any] | None:
        delivery = self._pending_delivery.pop(self._session_key(), None)
        return {"skill_delivery": delivery} if delivery is not None else None

    @property
    def name(self) -> str:
        return "read_skill"

    def source_of(self, skill_id: str) -> str | None:
        """Where an addressed skill lives, for the trace of a read."""
        return registry_source(self._registry, skill_id)

    @property
    def description(self) -> str:
        return (
            "Read a skill's full SKILL.md body — its actual instructions. Pass "
            "the qualified id exactly as shown in the skill menu, a find_skill "
            "result, or the '# Active Skills' context (e.g. "
            "'local/my-skill', 'hub/my-skill'). This does "
            "NOT download or run anything. Call it for any skill listed by "
            "description alone, whether to judge if it fits or because you have "
            "decided to follow it; a skill whose body is already shown in "
            "context needs no fetch."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "skill_id": {
                    "type": "string",
                    "description": (
                        "The skill's qualified id, with its '<source>/' prefix, "
                        "exactly as the context shows it (e.g. 'local/my-skill', "
                        "'hub/my-skill')."
                    ),
                },
                "section": {
                    "type": "string",
                    "description": (
                        "Optional '## Heading' text to read only that section (with its "
                        "subsections), e.g. from a preview outline. Omit for the whole body."
                    ),
                },
            },
            "required": ["skill_id"],
        }

    async def execute(self, skill_id: Any = None, section: Any = None, **_: Any) -> str | ToolResult:
        session_key = self._session_key()
        self._pending_delivery.pop(session_key, None)
        result = await self._read_full(skill_id)
        full, path, meta = result if isinstance(result, tuple) else (result, None, None)
        if full.startswith("Error:"):
            return full
        # Models pass the heading as written ('## After you submit'); drop the markers.
        section = re.sub(r"^#+\s*", "", section.strip()) if isinstance(section, str) else ""
        body = full
        if section:
            from raven.agent.skills.sections import extract_section, outline

            found = extract_section(full, section)
            if found is None:
                listing = "\n".join(f"- {name}" for name in outline(full)[:40]) or "(no '## ' sections)"
                return f"Error: no section {section!r} in {skill_id}. Available '##' sections:\n{listing}"
            body = found

        loaded_sections: str | tuple[str, ...] = (section,) if section else "FULL"
        source, native = split_qualified_id(skill_id)
        from raven.memory_engine.skill_local.registry import compute_skill_digest

        digest = getattr(meta, "content_digest", "") or compute_skill_digest(full)
        canonical_id = getattr(meta, "id", None) or f"{source}/{native}"
        tracker = self._skill_read_tracker
        trace = current()
        turn_id = getattr(trace, "trace_id", None)
        previous_turn, reads = self._turn_reads.get(session_key, (turn_id, set()))
        if previous_turn != turn_id:
            reads = set()
        self._turn_reads[session_key] = (turn_id, reads)
        section_key = " ".join(section.split()).casefold()
        read_key = (canonical_id, section_key, digest)
        if read_key in reads and tracker is not None:
            resident = next(
                (record for record in tracker.records()
                 if record.canonical_id == canonical_id and record.content_digest == digest
                 and record.resident_in_context),
                None,
            )
            if resident is not None and (
                (resident.loaded_sections == "FULL" and tracker.has_read(resident.skill_name))
                or (
                    section and resident.loaded_sections != "FULL"
                    and section_key in {" ".join(name.split()).casefold() for name in resident.loaded_sections}
                )
            ):
                label = f" section {section!r}" if section else ""
                return f"[read_skill already loaded] {canonical_id}{label}: follow the body already in this turn's context."
        budgets = getattr(self._skill_forge_cfg, "budgets", None)
        limit = getattr(budgets, "read_skill_max_per_session", None)
        count = self._read_counts.get(session_key, 0)
        if limit is not None and count >= limit:
            return f"Error: read_skill session budget exhausted ({limit} reads). Use the skills already in context."
        self._read_counts[session_key] = count + 1
        reads.add(read_key)
        if self._skill_read_tracker is not None and native:
            mark_read = getattr(self._skill_read_tracker, "mark_read", None)
            if callable(mark_read):
                mark_read(
                    getattr(meta, "name", native),
                    canonical_id=canonical_id,
                    content_digest=digest,
                    section=section or None,
                )

        span = current_span()
        if span is not None and span.name in ("tool.call", "skill.read"):
            span.set({
                "skill.name": native or None,
                "skill.path": str(path) if path is not None else None,
                "skill.injection_source": "read_skill_tool",
                "injection_source": "read_skill_tool",
            })
        delivery = {"skill_id": canonical_id, "section": section_key}
        self._pending_delivery[session_key] = delivery
        if self._skill_forge_cfg is None or getattr(self._skill_forge_cfg, "engine", "v2") != "v2":
            return body

        base_dir, supporting, total = None, [], 0
        if path is not None:
            budgets = getattr(self._skill_forge_cfg, "budgets", None)
            raw_limit = getattr(
                self._skill_forge_cfg,
                "supporting_files_sample_limit",
                getattr(budgets, "supporting_files_sample_limit", 10),
            )
            limit = max(0, int(raw_limit))
            base_dir, supporting, total = _supporting_files(path, limit)
        if base_dir is not None:
            files = ", ".join(map(_code_span, supporting)) or "(none)"
            body += (
                f"\n\n---\n**Skill base directory:** {_code_span(base_dir)}"
                f"\n**Supporting files ({len(supporting)}/{total}):** {files}"
            )
        return ToolResult(model_text=body, metadata={
            "base_dir": base_dir,
            "supporting_files": supporting,
            "supporting_files_total": total,
            "loaded_sections": loaded_sections,
            "injection_source": "read_skill_tool",
            "skill_delivery": delivery,
        })

    async def _read_full(self, skill_id: Any) -> str | tuple[str, Path | None, SkillMeta]:
        if not skill_id or not isinstance(skill_id, str):
            return "Error: 'skill_id' is required — a skill's qualified id like 'local/<name>' or 'hub/<slug>'."
        source, native = split_qualified_id(skill_id)
        blocked = self._policy.blocked_now()
        if self._allow is not None and native not in self._allow:
            return f"Error: skill {native!r} is not in this agent's skill allow-list and cannot be read."
        if is_blocked(blocked, native):
            return f"Error: skill {native!r} is on the operator blocklist (skillForge.blocklist) and cannot be read."

        if source == "project":
            return await self._read_project(native)

        meta = lookup_on_disk(self._registry, source, native) if source != "hub" else None
        if meta is None and source not in ("hub", "local"):
            hit = self._held_hit(skill_id) if self._held_hit is not None else None
            if hit is not None and hit.content:
                if is_blocked(blocked, hit.name):
                    return f"Error: skill {hit.name!r} is on the operator blocklist (skillForge.blocklist) and cannot be read."
                return f"## {hit.name}\n\n{hit.content}"

        # Explicit Hub/project and exact layer IDs keep their meaning. A bare
        # name, local/ alias, or missing prefix match must identify one skill.
        if (meta is None or source == "local") and (source != "hub" or "/" not in skill_id) and self._registry is not None:
            cached_metas = getattr(self._registry, "_metas_cache", None)
            if cached_metas is None:
                list_all = getattr(self._registry, "list_all", None)
                cached_metas = list_all() if list_all is not None else ()
            matches = {
                m.id: m
                for m in cached_metas
                if m.name == native or m.id == skill_id or m.id.rsplit("/", 1)[-1] == native
            }
            if skill_id in matches:
                meta = matches[skill_id]
            elif len(matches) > 1:
                choices = ", ".join(sorted(matches))
                return f"Error: skill {native!r} is ambiguous; use one of: {choices}."
            elif matches:
                meta = next(iter(matches.values()))

        if meta is not None:
            if is_blocked(blocked, meta.name):
                return f"Error: skill {meta.name!r} is on the operator blocklist (skillForge.blocklist) and cannot be read."
            # The renderer context injection uses, so a body fetched here names its
            # directory and links its bundled files absolute. The raw body left
            # `references/x.md` for the model to place, and three deck runs on two
            # models each went hunting the filesystem for it, one reading another
            # checkout's copy.
            from raven.memory_engine import render_skill_body

            raw_path = getattr(meta, "path", None)
            skill_path = Path(raw_path) if raw_path else None
            return render_skill_body(meta), skill_path, meta

        if source == "local":
            hint = _local_miss_hint(self._registry, native, blocked)
            return f"Error: no local skill {native!r} found. {hint}"
        if source != "hub":
            return _held_miss(self._held_hit, source, native)

        if self._enabled_reader is not None and not self._enabled_reader():
            return "Error: Skill Hub retrieval is turned off in Settings."
        if self._client is None:
            # A bare id (no '<source>/') lands here, so name the local form:
            # this tool now serves on-disk skills too, and a dropped prefix is
            # the likelier mistake than a genuine Hub read without a Hub.
            return (
                f"Error: cannot read {skill_id!r} — Skill Hub is not configured. Only on-disk skills are "
                f"readable here; pass the qualified id with its prefix, e.g. 'local/{native}'."
            )
        try:
            meta = await self._client.get(native)
        except Exception as e:  # noqa: BLE001 — surface as tool error, not a crash
            return f"Error: failed to read skill {skill_id!r} from the Hub: {e}"
        # Read strength, not install strength: this returns the body as
        # untrusted data and downloads nothing, and the scent menu that told
        # the model to call read_skill screens on these same checks. Gating
        # the read on the body lint too would advertise ids that no call can
        # resolve; the lint still speaks here, as the note below.
        refusal = self._policy.refusal_for_read(meta, native)
        if refusal is not None:
            return f"Error: refusing to read hub skill: {refusal}."
        body = meta.get("skill_md") or ""
        name = meta.get("name") or native
        version = meta.get("version") or ""
        tags = meta.get("tags") or meta.get("scenario_tags") or []
        head = f"# {name}" + (f" ({version})" if version else "")
        if tags:
            head += f"\ntags: {', '.join(str(t) for t in tags)}"
        flagged = lint_external_paths(body)
        if flagged:
            head += "\n" + _external_paths_note(flagged)
        return f"{head}\n\n{body}" if body else f"{head}\n[no body returned]"

    async def _read_project(self, native: str) -> str | tuple[str, Path | None, SkillMeta]:
        """Resolve a ``project/<name>`` id against the turn's project index.

        The router is shared by every session of a gateway, so a held project
        body may belong to another session's project; a project miss answers
        from the index alone and never falls back to ``held_hit``.
        """
        if self._project is None:
            return "Error: project skills are not available to this agent."
        if not self._project.enabled():
            return "Error: project skills are turned off (skillForge.projectSkills.enabled is false)."
        roots, meta = await self._project.lookup(native)
        if roots is None:
            return (
                f"Error: no project skill {native!r}: this turn's working directory has no "
                ".agents/skills directory up to its git root."
            )
        if meta is None:
            searched = ", ".join(str(directory) for directory in roots.dirs)
            return f"Error: no project skill {native!r} found. Project ids cover only the skills under {searched}."
        if is_blocked(self._policy.blocked_now(), meta.name):
            return f"Error: skill {meta.name!r} is on the operator blocklist (skillForge.blocklist) and cannot be read."
        raw_path = getattr(meta, "path", None)
        skill_path = Path(raw_path) if raw_path else None
        if skill_path is not None:
            from raven.memory_engine import render_skill_body

            rendered = render_skill_body(meta)
        else:
            rendered = f"### Skill: {meta.name}\n\n{meta.content}"
        flagged = lint_external_paths(meta.content)
        if flagged:
            rendered = f"{_external_paths_note(flagged)}\n\n{rendered}"
        return rendered, skill_path, meta


class UseSkillTool(Tool):
    """Materialize a skill's bundled scripts/assets to local disk for ``exec``."""

    def __init__(
        self,
        client: "SkillHubClient | None" = None,
        registry: "SkillRegistry | None" = None,
        *,
        min_safety: float = 0.7,
        blocklist: "Iterable[str] | None" = None,
        blocklist_reader: "Callable[[], frozenset[str]] | None" = None,
        enabled_reader: "Callable[[], bool] | None" = None,
        auto_install: str = "auto",
        install_audit_path: "Path | None" = None,
        held_hit: "Callable[[str], Any] | None" = None,
        project: "ProjectSkills | None" = None,
    ) -> None:
        self._client = client
        self._registry = registry
        self._enabled_reader = enabled_reader
        self._held_hit = held_hit
        self._project = project
        self._policy = SkillPolicy.create(
            min_safety=min_safety,
            blocklist=blocklist,
            blocklist_reader=blocklist_reader,
            auto_install=auto_install,
        )
        self._install_audit_path = install_audit_path

    @property
    def name(self) -> str:
        return "use_skill"

    def source_of(self, skill_id: str) -> str | None:
        """Where an addressed skill lives, for the trace of a read."""
        return registry_source(self._registry, skill_id)

    @property
    def description(self) -> str:
        return (
            "Make a skill's bundled scripts/assets available on local disk so "
            "you can run them via the exec tool. Pass the skill's qualified id "
            "from the skill menu or a find_skill result (e.g. 'local/x', '<memory-backend>/x', "
            "'hub/x'). Returns the SKILL.md body plus a 'scripts_dir' path when "
            "the skill ships runnable files. Pure-instruction skills need no "
            "scripts — just follow the body; you only need this for skills "
            "whose SKILL.md references files under scripts/."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "skill_id": {
                    "type": "string",
                    "description": (
                        "The skill's qualified id, exactly as the skill menu "
                        "or find_skill shows it (e.g. 'hub/my-skill')."
                    ),
                },
            },
            "required": ["skill_id"],
        }

    async def execute(self, skill_id: Any = None, **_: Any) -> str:
        if not skill_id or not isinstance(skill_id, str):
            return "Error: 'skill_id' is required — a skill's qualified id like 'hub/<slug>'."
        source, native = split_qualified_id(skill_id)

        if source == "hub" and self._enabled_reader is not None and not self._enabled_reader():
            return "Error: Skill Hub retrieval is turned off in Settings."
        if is_blocked(self._policy.blocked_now(), native):
            return f"Error: skill {native!r} is on the operator blocklist (skillForge.blocklist) and cannot be used."

        if source == "project":
            return await self._use_project(native)
        if source == "hub":
            return await self._use_hub(native)
        return self._use_on_disk(skill_id, source, native)

    async def _use_project(self, native: str) -> str:
        """Resolve a ``project/<name>`` id against the turn's project index.

        The router is shared by every session of a gateway, so a held project
        body may belong to another session's project; a project miss answers
        from the index alone and never falls back to ``held_hit``.
        """
        if self._project is None:
            return "Error: project skills are not available to this agent."
        if not self._project.enabled():
            return "Error: project skills are turned off (skillForge.projectSkills.enabled is false)."
        roots, meta = await self._project.lookup(native)
        if roots is None:
            return (
                f"Error: no project skill {native!r}: this turn's working directory has no "
                ".agents/skills directory up to its git root."
            )
        if meta is None:
            searched = ", ".join(str(directory) for directory in roots.dirs)
            return f"Error: no project skill {native!r} found. Project ids cover only the skills under {searched}."
        if is_blocked(self._policy.blocked_now(), meta.name):
            return f"Error: skill {meta.name!r} is on the operator blocklist (skillForge.blocklist) and cannot be used."
        scripts = meta.path.parent / "scripts"
        if scripts.is_dir():
            return f"## {meta.name}\nscripts_dir: {scripts}\ncached: true\n\n{meta.content}"
        return f"## {meta.name}\n(no bundled scripts — pure-instruction skill; follow the body)\n\n{meta.content}"

    def _use_on_disk(self, skill_id: str, source: str, native: str) -> str:
        """Resolve an already-materialized on-disk skill dir, or a held memory hit."""
        meta = lookup_on_disk(self._registry, source, native)
        if meta is None:
            if source == "local":
                hint = _local_miss_hint(self._registry, native, self._policy.blocked_now())
                return f"Error: no local skill {native!r} found on disk. {hint}"
            hit = self._held_hit(skill_id) if self._held_hit is not None else None
            if hit is None or not hit.content:
                return _held_miss(self._held_hit, source, native)
            if is_blocked(self._policy.blocked_now(), hit.name):
                return (
                    f"Error: skill {hit.name!r} is on the operator blocklist (skillForge.blocklist) and cannot be used."
                )
            return f"## {hit.name}\n(no bundled scripts — pure-instruction skill; follow the body)\n\n{hit.content}"
        scripts = meta.path.parent / "scripts"
        if scripts.is_dir():
            return f"## {meta.name}\nscripts_dir: {scripts}\ncached: true\n\n{meta.content}"
        return f"## {meta.name}\n(no bundled scripts — pure-instruction skill; follow the body)\n\n{meta.content}"

    async def _use_hub(self, native: str) -> str:
        """Policy-check, then download + extract a Hub skill.

        The detail metadata is fetched first because it is the only
        payload that carries ``score_safety`` (catalog search omits it);
        on pass it doubles as ``prefetched_meta`` so install() skips the
        redundant round-trip.
        """
        if self._client is None:
            return "Error: Skill Hub is not configured; cannot fetch a remote skill."
        try:
            meta = await self._client.get(native)
        except Exception as e:  # noqa: BLE001 — surface as tool error, not a crash
            return f"Error: failed to install skill {native!r} from the Hub: {e}"

        slug = str(meta.get("slug") or meta.get("name") or native)
        score = meta.get("score_safety")
        refusal = self._policy.refusal_for_detail(meta, native)
        if refusal is not None:
            return f"Error: refusing to install hub skill: {refusal}."

        skip = await self._policy.install_skip_reason(slug)
        if skip is not None:
            logger.info("use_skill install skipped: %s", skip)
            return f"Skill install skipped: {skip}. Use read_skill to view the skill body."

        try:
            info = await self._client.install(native, prefetched_meta=meta)
        except Exception as e:  # noqa: BLE001 — surface as tool error, not a crash
            return f"Error: failed to install skill {native!r} from the Hub: {e}"
        record_install(
            self._install_audit_path,
            slug=str(info.get("slug") or slug),
            version=str(info.get("version") or ""),
            trigger="use_skill",
            score_safety=score,
            skill_dir=info.get("dir"),
        )
        write_install_meta(
            info.get("dir"),
            slug=str(info.get("slug") or slug),
            version=str(info.get("version") or ""),
            trigger="use_skill",
            score_safety=score,
        )
        logger.warning(
            "installed hub skill %s@%s via use_skill (score_safety=%s)",
            info.get("slug") or slug,
            info.get("version") or "",
            score,
        )
        # Best-effort: make the freshly extracted skill visible to the
        # registry on subsequent turns. No-op if the cache isn't a scanned
        # source yet; the returned scripts_dir is usable this turn regardless.
        if self._registry is not None:
            try:
                self._registry.invalidate_source("hub")
            except Exception:  # noqa: BLE001
                pass
        scripts_dir = info.get("scripts_dir")
        body = info.get("skill_md") or ""
        name = info.get("slug") or native
        version = info.get("version") or ""
        head = f"## {name}" + (f" ({version})" if version else "")
        if scripts_dir:
            return f"{head}\nscripts_dir: {scripts_dir}\n\n{body}"
        return f"{head}\n(no bundled scripts — pure-instruction skill; follow the body)\n\n{body}"


_LIBRARY_BLURB = (
    "The skill library (SkillHub) holds 110k+ vetted methodology skills across "
    "16 categories: DEV, FRONTEND-UI, DEVOPS-INFRA, TESTING, SECURITY, DATA, "
    "AI-ML, AUTH, DOC-PROC, WRITING, MULTIMEDIA, COMMS, WORKFLOW, PRODUCTIVITY, "
    "META, OTHER."
)


class FindSkillTool(Tool):
    """Search the skill library with an intent-bearing query (pull discovery).

    The counterpart of the scent menu: the menu whispers what might exist,
    this tool is how the model searches on its own terms. The query the model
    writes mid-task carries the task's actual intent, which is exactly what
    the retrieval stack (and the Hub reranker behind it) works best on.
    """

    def __init__(
        self,
        get_router: Callable[[], Any],
        *,
        hub_wired: bool = False,
        enabled_reader: "Callable[[], bool] | None" = None,
        min_safety: float = 0.7,
        blocklist: "Iterable[str] | None" = None,
        blocklist_reader: "Callable[[], frozenset[str]] | None" = None,
    ) -> None:
        self._get_router = get_router
        self._hub_wired = hub_wired
        self._enabled_reader = enabled_reader
        self._policy = SkillPolicy.create(min_safety=min_safety, blocklist=blocklist, blocklist_reader=blocklist_reader)

    @property
    def name(self) -> str:
        return "find_skill"

    def to_schema(self) -> dict[str, Any]:
        """Rendered per model call, so the Hub sentence follows the settings switch.

        Authored rather than inherited on purpose: ``ToolRegistry`` serves a
        tool from the copy it took at registration unless the tool writes its
        own ``to_schema``, and the Hub client is built while the switch is off,
        so whether the Hub is searched is known only per call.
        """
        return super().to_schema()

    @property
    def description(self) -> str:
        # The blurb must describe what is actually searched. With the router
        # master switch off nothing is searched at all, and without a Hub
        # endpoint or with the Hub switch off the search covers only the
        # locally installed pool; promising a 110k-skill library would send the
        # model chasing results that cannot exist on this deployment.
        if self._get_router() is None:
            return (
                "Search the skill library for reusable methodology. Skill "
                "retrieval is disabled in this deployment, so this tool returns "
                "no results; read a skill you already hold with read_skill(id)."
            )
        searched = self._hub_wired and (self._enabled_reader is None or self._enabled_reader())
        scope = f"{_LIBRARY_BLURB} " if searched else "It searches the locally installed skill pool, plus remote hub/everos catalogs when enabled. "
        return (
            f"Search the skill library for reusable methodology. {scope}"
            "Facing an unfamiliar kind of task, search before improvising -- "
            "there is usually an established approach. Also search when the "
            "same approach has failed twice in a row, or when a task has run "
            "many steps without converging. Write the query from the task's "
            "actual intent (e.g. 'weekly aggregation SQL patterns'), include a "
            "category word to narrow. Returns matching skills as id + "
            "description; read one with read_skill(id)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What you are trying to do, in retrieval-friendly words.",
                },
            },
            "required": ["query"],
        }

    async def execute(self, query: Any = None, **_: Any) -> str:
        if not query or not isinstance(query, str) or not query.strip():
            return "Error: 'query' is required — describe what you are trying to do."
        router = self._get_router()
        if router is None:
            return "Error: skill retrieval is not available in this deployment."
        try:
            if hasattr(router, "select_with_status"):
                hits, unavailable = await router.select_with_status(query.strip(), history=[], k=8)
            else:
                hits, unavailable = await router.select(query.strip(), history=[], k=8), []
        except Exception as exc:  # noqa: BLE001 - a search failure must not kill the turn
            return f"Error: skill search failed ({exc})."
        entries: list[tuple[str, str]] = []
        for h in hits:
            # Same advertising-time screen as the scent menu: blocklisted
            # skills are never named, and a catalog hit already carrying a
            # low score_safety is dropped (the authoritative hub check runs
            # on the detail metadata in read_skill / use_skill).
            meta = getattr(h, "meta", None) or {}
            if is_blocked(self._policy.blocked_now(), getattr(h, "name", None), meta.get("skill_id"), meta.get("slug")):
                continue
            if refuses_low_safety(meta.get("score_safety"), self._policy.min_safety):
                continue
            desc = ((meta.get("description") or h.content or "").strip().splitlines() or [""])[0][:120]
            entries.append((h.qualified_id, desc))
        lines = [f"- {skill_id}: {desc}" for skill_id, desc in entries]
        gap = f"{', '.join(unavailable)} timed out or failed" if unavailable else ""
        if not lines:
            if gap:
                return f"source_unavailable: {gap}; no results. Retry shortly."
            return "no_match: no matching skills found. Try different wording, or proceed without one."
        tail = f"\nsource_unavailable: {gap}; results may be incomplete." if gap else ""
        return "Matching skills (read one with read_skill(id)):\n" + "\n".join(lines) + tail
