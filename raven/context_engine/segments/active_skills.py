"""Segment 3 — ``# Active Skills`` (always-on skills). Host-owned."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Callable

from raven.context_engine.segments import render
from raven.contracts.context import AssemblyContext, Segment
from raven.memory_engine import filter_by_required_tools
from raven.observability import semconv
from raven.tracing import trace

if TYPE_CHECKING:
    from raven.memory_engine import LocalSkillCatalog, SkillMeta


class ActiveSkillsSegmentBuilder:
    name = "active_skills"
    order = 3
    needs_prefix = False
    # Ahead of `memory`, not behind it: the always-on skills do not depend on
    # the message, and a stable segment only extends the cacheable head while
    # no volatile one stands in front of it.
    stable = True

    def __init__(
        self,
        skill_catalog: "LocalSkillCatalog",
        get_tool_definitions: Callable[[], list[Any]] | None = None,
    ) -> None:
        self._skills = skill_catalog
        self._get_tool_definitions = get_tool_definitions
        self._session_cache: dict[str, tuple[tuple, Segment | None]] = {}

    def invalidate_session(self, session_key: str | None = None) -> None:
        if session_key is None:
            self._session_cache.clear()
        else:
            self._session_cache.pop(session_key, None)

    @trace.instrument("skill.inject", kind="skill", detached=True, extract=semconv.skill_inject_active)
    async def build(self, ctx: AssemblyContext) -> Segment | None:
        return await asyncio.to_thread(self._build, ctx)

    def _build(self, ctx: AssemblyContext) -> Segment | None:
        session_key = getattr(ctx, "session_key", None) or ""
        rev = getattr(ctx, "session_revision", None)
        log_id = getattr(rev, "log_id", None) if rev is not None else None
        revision = getattr(getattr(self._skills, "registry", None), "revision", None)
        cache_key = (log_id, revision() if callable(revision) else None, getattr(self._skills, "blocklist", ()))
        if session_key and session_key in self._session_cache:
            cached_key, cached_seg = self._session_cache[session_key]
            if cached_key == cache_key:
                return cached_seg
        always_skills = self._require_tools(self._skills.get_always_skills())
        if not always_skills:
            seg = None
        else:
            cfg = getattr(self._skills, "_config", None)
            always_max = getattr(cfg, "always_max", 5) or 5
            if hasattr(self._skills, "load_always_block_with_ids"):
                content, rendered_full_ids = self._skills.load_always_block_with_ids(
                    always_skills, max_inject=always_max
                )
            else:
                content = self._skills.load_always_block(always_skills, max_inject=always_max)
                rendered_full_ids = frozenset(
                    m.id for m in always_skills if getattr(m, "inject", "full") != "description"
                )
            seg = (
                Segment(
                    text=f"# Active Skills\n\n{content}",
                    meta={"active_full_skill_ids": sorted(rendered_full_ids)},
                )
                if content
                else None
            )
        if session_key:
            self._session_cache[session_key] = (cache_key, seg)
        return seg

    def _require_tools(self, skills: "list[SkillMeta]") -> "list[SkillMeta]":
        """Drop always-skills whose ``requires.tools`` are not registered.

        An always-skill is resident unconditionally, so without this it can
        advertise a tool the agent does not hold: a tool registers only when
        its subsystem is configured, MCP tools come and go with their servers,
        and any tool can be withheld for one turn through
        ``tools.disabled_tools``.

        Unlike ``requires.bins`` / ``requires.env`` (process-static, resolved
        in the registry) the tool set is checked here, per turn, against the
        definitions actually being sent. Inside a turn those are the session's
        frozen array: a tool a live switch has turned off stays in it and is
        reported as unavailable in the runtime context, so its skill stays
        injected. The filter still drops a skill for a tool the session never
        registered.
        """
        return filter_by_required_tools(skills, render.collect_tool_names(self._get_tool_definitions))
