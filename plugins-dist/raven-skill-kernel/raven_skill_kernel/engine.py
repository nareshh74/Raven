"""Skill Kernel V2 engine (Phase 1: shadow only, no surface cutover).

Scoring uses the plugin's own pure-Python BM25F index (``bm25.py``), cached by catalog
fingerprint. It never calls core ``SkillRouter``, so shadow parity compares two independent plans.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from raven_skill_kernel import bm25
from raven_skill_kernel.shadow import INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW
from raven.skills.protocol import (
    SKILL_ENGINE_API_VERSION,
    ActivationLedgerEntry,
    InputResolution,
    SkillActivationPlan,
    SkillRef,
    SpawnSkillRequest,
    SubagentPreloadSpec,
)


_REF_RE = re.compile(r"(?:^|(?<=[\s(\[{,:;]))[/$]((?:[a-z_]+/)?[A-Za-z0-9][A-Za-z0-9._-]{0,80})\b")
MIN_SCORE, MAX_AUTO, MAX_SHORTLIST = 1.25, 2, 3
SINGLE_BODY_MAX, TURN_BODY_MAX = 8192, 16_384
_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z0-9_./\\-]*[/\\][A-Za-z0-9_.*?-]+|[A-Za-z0-9_-]+\.[A-Za-z0-9_+-]{1,12})(?![A-Za-z0-9_])")
norm_phrase_name = bm25.norm_phrase
_SCOPES = {"project", "user", "universal", "builtin", "external_mcp", "skillpack"}
_SCOPE_PRIORITY = {"project": 0, "user": 1, "universal": 2, "builtin": 3, "local": 2}
_UNTRUSTED_SOURCES = ("external", "skillpack", "pack", "hub", "mcp")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_TAG_RE = re.compile(r"</?[A-Za-z!?][^<>]*>")
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_BIDI_RE = re.compile("[\u202a-\u202e\u2066-\u2069]")
_VERSION_RE = re.compile(r"\d+(?:\.\d+)+")


def _sanitize(text: str) -> str:
    return _TAG_RE.sub("", _CTRL_RE.sub("", _BIDI_RE.sub("", _ANSI_RE.sub("", text)))).strip()


@dataclass(frozen=True)
class CatalogEntry:
    skill_id: str
    slug: str
    scope: str
    scope_priority: int
    description: str
    always_enabled: bool
    trusted: bool


@dataclass(frozen=True)
class StartupCatalogSnapshot:
    """Session-start catalog; frozen, never refreshed mid-session (DD-1)."""

    entries: tuple[CatalogEntry, ...]


class V2SkillEngine:
    api_version = SKILL_ENGINE_API_VERSION

    def resolve_input(self, raw_text: str, surface: Any, ctx: Any = None) -> InputResolution:
        refs: list[SkillRef] = []
        for m in _REF_RE.finditer(bm25.strip_quoted(raw_text)):
            scope, _, slug = m.group(1).rpartition("/")
            if scope and scope not in _SCOPES:
                continue
            ref = SkillRef(slug=slug.lower(), scope=scope or None)  # type: ignore[arg-type]
            if ref not in refs:
                refs.append(ref)
        return InputResolution(
            action="continue", surface=surface, original_text=raw_text,
            remainder_text=raw_text, explicit_skills=tuple(refs),
        )

    def build_startup_catalog(self, ctx: Any) -> StartupCatalogSnapshot:
        """``ctx.metas``: SkillMeta-like objects (the skillForge.localDirs + workspace union)."""
        entries: list[CatalogEntry] = []
        seen: set[str] = set()
        for meta in getattr(ctx, "metas", ()) or ():
            slug = str(getattr(meta, "name", "") or "").strip().lower()
            source = str(getattr(meta, "source", "local") or "local")
            sid = str(getattr(meta, "id", "") or f"{source}/{slug}")
            if not slug or sid in seen:
                continue
            seen.add(sid)
            trusted = not source.lower().startswith(_UNTRUSTED_SOURCES)
            desc = str(getattr(meta, "description", "") or "")
            entries.append(CatalogEntry(
                skill_id=sid, slug=_sanitize(slug) if not trusted else slug, scope=source,
                scope_priority=_SCOPE_PRIORITY.get(source, 9),
                description=desc if trusted else _sanitize(desc),
                always_enabled=bool(getattr(meta, "always", False) or getattr(meta, "always_apply", False)), trusted=trusted,
            ))
        entries.sort(key=lambda e: (e.scope_priority, e.slug, e.skill_id))
        return StartupCatalogSnapshot(tuple(entries))

    def ledger_entries(self, ctx: Any) -> tuple[ActivationLedgerEntry, ...]:
        """Read-only view over tracker records; a non-FULL residency never reads as FULL (SG-P3/5/6)."""
        out = []
        for rec in getattr(ctx, "records", ()) or ():
            raw = getattr(rec, "loaded_sections", "FULL")
            sections = "FULL" if rec.resident_in_context and raw == "FULL" else (() if raw == "FULL" else tuple(raw))
            out.append(ActivationLedgerEntry(
                skill_id=rec.canonical_id, content_hash=rec.content_digest,
                activated_turn=0, last_anchored_turn=int(getattr(ctx, "turn_index", 0)),
                activation_class="auto", token_cost=0,
                loaded_sections=sections,
                resident_in_context=rec.resident_in_context,
                delivered_in_session=rec.delivered_in_session,
            ))
        return tuple(sorted(out, key=lambda e: e.skill_id))

    def plan_turn_fast(self, resolution: InputResolution, ctx: Any, *, read_only: bool = False) -> SkillActivationPlan:
        """Independent BM25F plan. Reads ``ctx`` only; there is no write path, so ``read_only`` is always honoured.

        ``ctx`` supplies ``skills`` (catalog entries), ``catalog_fingerprint`` (optional), ``system_full_ids``,
        ``resident_keys``/``resident_names``/``touched_paths``/``records``/``current_message``.
        """
        skills = ctx.skills
        idx = bm25.get_index(getattr(ctx, "catalog_fingerprint", None) or bm25.fingerprint(skills), skills)
        resident_keys = ctx.resident_keys
        resident_names = {n.strip().lower() for n in ctx.resident_names}
        system_full = frozenset(getattr(ctx, "system_full_ids", ()))
        empty_digest_names = {c.rsplit("/", 1)[-1].lower() for c, d in resident_keys if not d and c}

        def resident(d: bm25.Doc) -> bool:
            if d.cid in system_full or (d.cid, d.digest) in resident_keys:
                return True
            n = d.name.lower()
            return n in resident_names and (not d.digest or n in empty_digest_names)

        msg = resolution.original_text or ctx.current_message
        explicit: list[str] = []
        skipped: list[str] = []
        shortlist: list[str] = []
        ambiguous: list[str] = []
        chosen: set[str] = set()
        for ref in resolution.explicit_skills:
            owners = idx.by_name.get(ref.slug, [])
            if ref.scope:
                owners = [d for d in owners if d.cid.startswith(f"{ref.scope}/")] or owners
            if not owners:
                continue
            if len(owners) > 1:  # duplicate slug: nominate every owner, load none (P1 disambiguation)
                for d in owners:
                    chosen.add(d.cid)
                    ambiguous.append(d.cid)
                continue
            d = owners[0]
            if d.cid in chosen:
                continue
            chosen.add(d.cid)
            # P3: a body already resident is anchored, not re-injected. P1: never truncated by a body cap.
            (skipped if resident(d) else explicit).append(d.cid)

        paths: list[str] = []
        ws = ctx.workspace
        for m in _PATH_RE.finditer(msg):
            raw = m.group(1)
            if raw.startswith("/") and "/" not in raw[1:] and "." not in raw:
                continue  # a bare /cmd is a skill ref, not a path
            if _VERSION_RE.fullmatch(raw):
                continue
            p = bm25.norm_path(raw, ws)
            if p and p not in paths:
                paths.append(p)
        all_touched = [p for p in dict.fromkeys(bm25.norm_path(t, ws) or "" for t in ctx.touched_paths) if p]
        touched = [p for p in dict.fromkeys(bm25.norm_path(t, ws) or "" for t in ctx.touched_paths) if p and p not in paths]
        norm_q = bm25.norm_phrase(bm25.strip_quoted(msg))
        padded = f" {norm_q} "
        terms = bm25.tokenize(msg, drop_stop=True)

        rows = []
        for d in (idx.docs if msg.strip() else ()):  # an empty turn nominates nothing (touched paths only nominate)
            if d.cid in chosen or d.disable_model_invocation or resident(d):
                continue
            mp = [p for p in paths if any(g.match(p) for g in d.globs)]
            tp = [p for p in touched if any(g.match(p) for g in d.globs)] if not mp else []
            if d.has_paths and paths and not mp and not tp:
                continue
            trig = next((t for t, n in zip(d.triggers, d.norm_triggers) if f" {n} " in padded), "")
            if not trig:
                nn = norm_phrase_name(d.name)
                trig = d.name if len(nn) >= 3 and f" {nn} " in padded else ""
            raw, hits = idx.score(d, terms)
            score = raw + (4.0 if trig else 0.0) + (2.0 if mp else 1.0 if tp else 0.0)
            rows.append((d, score, hits, mp or tp, trig, bool(mp)))
        trig_count: dict[str, int] = {}
        for r in rows:
            if r[4]:
                trig_count[r[4].lower()] = trig_count.get(r[4].lower(), 0) + 1
        auto_c, short_c = [], []
        for d, score, hits, mpaths, trig, in_turn in rows:
            blocked = d.has_paths and not in_turn
            tier = 0
            if not blocked:
                if trig and trig_count[trig.lower()] == 1 and len(bm25.norm_phrase(trig).split()) >= 2:
                    tier = 5
                elif mpaths and in_turn:
                    tier = 4
            key = (-tier, -score, -d.priority, d.cid)
            if tier >= 4:
                auto_c.append((key, d))
            elif mpaths:
                short_c.append(((-2, -score, -d.priority, d.cid), d))
            elif score >= MIN_SCORE and (hits >= 1 or trig):
                short_c.append(((-1, -score, -d.priority, d.cid), d))
        auto_c.sort(key=lambda x: x[0])
        short_c.sort(key=lambda x: x[0])
        picked = [d for _, d in auto_c[:MAX_AUTO]]
        overflow = [d.cid for _, d in auto_c[MAX_AUTO:]]
        auto: list[str] = []
        used = 0
        for d in picked:
            if d.body_tokens > SINGLE_BODY_MAX or used + d.body_tokens > TURN_BODY_MAX:
                skipped.append(d.cid)
                continue
            auto.append(d.cid)
            used += d.body_tokens
        taken = set(explicit) | set(auto) | set(skipped)
        for cid in (*ambiguous, *overflow, *(d.cid for _, d in short_c)):
            if cid in taken or cid in shortlist:
                continue
            if len(shortlist) >= MAX_SHORTLIST and cid not in ambiguous:
                break
            shortlist.append(cid)

        advisory: list[str] = []
        for d in idx.docs:
            if len(advisory) >= 2:
                break
            if not d.globs or d.disable_model_invocation or d.name.lower() in resident_names or d.cid in system_full:
                continue
            if any(g.match(p) for p in all_touched for g in d.globs):
                advisory.append(d.cid)
        return SkillActivationPlan(
            engine="v2", turn_index=int(getattr(ctx, "turn_index", 0)),
            explicit_ids=tuple(explicit), auto_ids=tuple(auto), semantic_candidate_ids=tuple(shortlist),
            path_advisory_ids=tuple(advisory), skipped_ids=tuple(skipped), ledger_updates=self.ledger_entries(ctx),
        )

    async def plan_turn_semantic(
        self, base_plan: SkillActivationPlan, resolution: InputResolution, ctx: Any, *, read_only: bool = False,
    ) -> SkillActivationPlan:
        if read_only:
            from dataclasses import replace

            return replace(base_plan, warnings=(*base_plan.warnings, INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW))
        return base_plan  # Phase 2 owns the live decision rerank

    def record_shadow(
        self, *, prompt: str, legacy_plan: Any, legacy_source: str, path_advisory_ids: tuple[str, ...],
        v2_plan: SkillActivationPlan | None, legacy_ms: float, v2_ms: float, timed_out: bool,
        error_class: str | None, log_path: str | None,
    ) -> Any:
        from raven_skill_kernel import shadow

        rec = shadow.build_record(
            prompt=prompt,
            legacy=shadow.normalize_legacy_plan(legacy_plan, source=legacy_source, path_advisory_ids=path_advisory_ids),
            legacy_source=legacy_source,
            v2=shadow.normalize_v2_plan(v2_plan) if v2_plan is not None else None,
            legacy_ms=legacy_ms, v2_ms=v2_ms, timed_out=timed_out, error_class=error_class,
        )
        if log_path:
            shadow.write_shadow_diff_record(rec, log_path)
        return rec

    def write_record(self, rec: Any, log_path: str | None) -> bool:
        from raven_skill_kernel import shadow

        return shadow.write_shadow_diff_record(rec, log_path)

    def plan_spawn(self, request: SpawnSkillRequest, ctx: Any) -> SubagentPreloadSpec:
        # Phase 4 wires spawn/DAG; until then every request is reported unsupported, no side effects.
        return SubagentPreloadSpec(
            request.spawn_id, request.target_runtime, request.requested_skills, (), (), "unsupported",
        )


def build_skill_engine(ctx: Any) -> V2SkillEngine:
    return V2SkillEngine()
