"""Dynamic slash-command provider for Skill Kernel V2."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from raven.skills.protocol import SlashCommandSpec

_SCOPE_MAP: dict[str, str] = {
    "project": "project",
    "workspace": "project",
    "user": "user",
    "home": "user",
    "universal": "universal",
    "local": "universal",
    "localdir": "universal",
    "builtin": "builtin",
    "bundled": "builtin",
    "external_mcp": "external_mcp",
    "mcp": "external_mcp",
    "skillpack": "skillpack",
    "pack": "skillpack",
    "hub": "external_mcp",
}


def _normalize_scope(meta: Any) -> str:
    raw = str(getattr(meta, "scope", "") or getattr(meta, "source", "") or "local").strip().lower()
    if raw in _SCOPE_MAP:
        return _SCOPE_MAP[raw]
    cid = str(getattr(meta, "canonical_id", "") or getattr(meta, "id", "") or "")
    if "/" in cid:
        prefix = cid.split("/", 1)[0].strip().lower()
        if prefix in _SCOPE_MAP:
            return _SCOPE_MAP[prefix]
    return "universal"


def _iter_metas(ctx: Any) -> Iterable[Any]:
    if ctx is None:
        return ()
    if isinstance(ctx, (list, tuple)):
        return ctx
    for attr in ("metas", "skills"):
        val = getattr(ctx, attr, None)
        if val is not None:
            return val
    if isinstance(ctx, dict):
        for key in ("metas", "skills"):
            if key in ctx and ctx[key] is not None:
                return ctx[key]
    services = getattr(ctx, "services", None)
    if services is not None:
        for attr in ("metas", "skills"):
            val = getattr(services, attr, None)
            if val is not None:
                return val
    return ()


def list_skill_commands(ctx: Any = None, *, metas: Iterable[Any] | None = None) -> tuple[SlashCommandSpec, ...]:
    """Return SlashCommandSpec entries for active skills, marking duplicate bare slugs ambiguous."""
    items = list(metas) if metas is not None else list(_iter_metas(ctx))
    by_slug: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_scoped: set[tuple[str, str]] = set()
    for meta in items:
        slug = str(getattr(meta, "slug", "") or getattr(meta, "name", "") or "").strip().lower()
        if not slug:
            continue
        scope = _normalize_scope(meta)
        key = (scope, slug)
        if key in seen_scoped:
            continue
        seen_scoped.add(key)
        desc = str(getattr(meta, "description", "") or slug).strip()
        by_slug[slug].append((scope, desc))

    specs: list[SlashCommandSpec] = []
    for slug in sorted(by_slug):
        owners = sorted(by_slug[slug], key=lambda item: item[0])
        if len(owners) == 1:
            scope, desc = owners[0]
            specs.append(
                SlashCommandSpec(
                    name=slug,
                    kind="skill",
                    description=desc,
                    scope=scope,  # type: ignore[arg-type]
                    ambiguous=False,
                    disambiguated_names=(),
                )
            )
        else:
            disambiguated = tuple(f"{scope}/{slug}" for scope, _ in owners)
            specs.append(
                SlashCommandSpec(
                    name=slug,
                    kind="skill",
                    description=f"Ambiguous skill ({', '.join(disambiguated)})",
                    scope=None,
                    ambiguous=True,
                    disambiguated_names=disambiguated,
                )
            )
            for scope, desc in owners:
                specs.append(
                    SlashCommandSpec(
                        name=f"{scope}/{slug}",
                        kind="skill",
                        description=desc,
                        scope=scope,  # type: ignore[arg-type]
                        ambiguous=False,
                        disambiguated_names=(),
                    )
                )
    return tuple(specs)
