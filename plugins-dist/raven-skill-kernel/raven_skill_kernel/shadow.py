"""Shadow parity: normalize legacy vs V2 plans, classify diffs, write hash-only JSONL.

The record never carries prompt text: only sha256 digests, ids, latencies and categories.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

logger = logging.getLogger(__name__)

INTENDED_P1_ONE_WORD_SLUG = "INTENDED_P1_ONE_WORD_SLUG"
INTENDED_P1_STACKED_SLASH = "INTENDED_P1_STACKED_SLASH"
INTENDED_P1_NO_EXPLICIT_TRUNCATION = "INTENDED_P1_NO_EXPLICIT_TRUNCATION"
INTENDED_P1_DUPLICATE_DISAMBIGUATION = "INTENDED_P1_DUPLICATE_DISAMBIGUATION"
INTENDED_P3_LEDGER_DEDUP = "INTENDED_P3_LEDGER_DEDUP"
INTENDED_P3_BUDGET_COMPACTION = "INTENDED_P3_BUDGET_COMPACTION"
INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW = "INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW"
UNCLASSIFIED = "UNCLASSIFIED"
INTENDED_DIFF_CATEGORIES = frozenset({
    INTENDED_P1_ONE_WORD_SLUG, INTENDED_P1_STACKED_SLASH, INTENDED_P1_NO_EXPLICIT_TRUNCATION,
    INTENDED_P1_DUPLICATE_DISAMBIGUATION, INTENDED_P3_LEDGER_DEDUP, INTENDED_P3_BUDGET_COMPACTION,
    INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW,
})

_FIELDS = ("explicit", "auto", "semantic", "path_advisory", "skipped")
_write_lock = threading.Lock()


@dataclass(frozen=True)
class NormalizedSkillPlan:
    explicit: tuple[str, ...] = ()
    auto: tuple[str, ...] = ()
    semantic: tuple[str, ...] = ()
    path_advisory: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def normalize_legacy_plan(
    plan: Any, *, source: str, path_advisory_ids: tuple[str, ...] = (),
) -> NormalizedSkillPlan:
    """``source``: "router" (``RoutingPlan``) or "scent" (iterable of injected skill ids)."""
    if source == "scent":
        return NormalizedSkillPlan(semantic=tuple(plan or ()), path_advisory=tuple(path_advisory_ids))
    explicit = tuple(h.skill.canonical_id for h in plan.auto_loaded if h.tier.name == "EXPLICIT")
    return NormalizedSkillPlan(
        explicit=explicit,
        auto=tuple(h.skill.canonical_id for h in plan.auto_loaded if h.skill.canonical_id not in explicit),
        semantic=tuple(h.skill.canonical_id for h in plan.shortlisted),
        path_advisory=tuple(path_advisory_ids),
        skipped=tuple(plan.budget_deferred),
    )


def normalize_v2_plan(plan: Any) -> NormalizedSkillPlan:
    return NormalizedSkillPlan(
        explicit=tuple(plan.explicit_ids), auto=tuple(plan.auto_ids), semantic=tuple(plan.semantic_candidate_ids),
        path_advisory=tuple(plan.path_advisory_ids), skipped=tuple(plan.skipped_ids),
    )


def _slug(skill_id: str) -> str:
    return skill_id.rsplit("/", 1)[-1].lower()


_REF_COUNT_RE = re.compile(r"(?:^|(?<=[\s(\[{,:;]))[/$][A-Za-z0-9]")


def count_explicit_syntax(prompt: str) -> int:
    """Number of ``/x`` or ``$x`` tokens typed in the prompt (quoted and fenced text excluded)."""
    from raven_skill_kernel.bm25 import strip_quoted

    return len(_REF_COUNT_RE.findall(strip_quoted(prompt or "")))


def _classify(
    f: str, changed: set[str], legacy: NormalizedSkillPlan, v2: NormalizedSkillPlan, *, ref_syntax: int,
) -> str | None:
    """One allowlist label for the ids that differ in field ``f``, or ``None`` (-> UNCLASSIFIED)."""
    if not changed:
        return None
    slugs = [_slug(s) for s in changed]
    lx, vs, vx = set(legacy.explicit), set(v2.semantic), set(v2.explicit)
    # Duplicate slug owners: legacy loaded one, V2 nominates every owner and loads none.
    if f in ("explicit", "semantic") and len(set(slugs)) < len(slugs) and changed <= lx and changed <= vs and not changed & vx:
        return INTENDED_P1_DUPLICATE_DISAMBIGUATION
    if f == "explicit" and changed <= set(legacy.skipped):
        return INTENDED_P1_NO_EXPLICIT_TRUNCATION
    if f == "skipped" and changed <= vx:
        return INTENDED_P1_NO_EXPLICIT_TRUNCATION
    if f in ("explicit", "skipped") and changed <= lx and changed <= set(v2.skipped):
        return INTENDED_P3_LEDGER_DEDUP
    if f == "skipped" and changed <= set(legacy.skipped) and changed <= (set(v2.auto) | vs):
        return INTENDED_P3_BUDGET_COMPACTION
    if f == "auto" and changed <= set(legacy.skipped):
        return INTENDED_P3_BUDGET_COMPACTION
    if f == "explicit" and not changed & lx and changed <= vx:
        # V2 resolved refs legacy did not: needs the matching syntax typed in the prompt.
        if ref_syntax >= 2 and len(vx) >= 2:
            return INTENDED_P1_STACKED_SLASH
        if ref_syntax >= len(changed) and all(not re.search(r"[-._]", s) for s in slugs):
            return INTENDED_P1_ONE_WORD_SLUG
    return None


def compare_plans(
    legacy: NormalizedSkillPlan, v2: NormalizedSkillPlan, *, legacy_source: str, ref_syntax: int = 0,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(diff_categories, unclassified_diffs)``; every differing field gets one label or UNCLASSIFIED.

    Fields compare as id sets (order is not a diff). ScentMenu (``legacy_source="scent"``) only nominates ids, so
    its ``semantic`` is compared against everything V2 nominated or loaded; it never loads or defers anything, so V2
    explicit/auto ids must be justified by the prompt or by a scent nomination.
    """
    cats: list[str] = []
    unclassified: list[str] = []

    def bad(f: str) -> None:
        unclassified.append(f"{UNCLASSIFIED}:{f}")

    if legacy_source == "scent":
        # ScentMenu qualifies ids by source ("local/x"), V2 by scope ("workspace/x"): compare by slug.
        lsem = {_slug(i) for i in legacy.semantic}
        vall = {_slug(i) for i in (*v2.semantic, *v2.explicit, *v2.auto, *v2.skipped)}
        if {_slug(i) for i in v2.auto} - lsem:
            bad("auto")
        if v2.explicit and ref_syntax == 0:
            bad("explicit")
        if lsem != vall:
            if lsem and not vall:  # V2 dropped every candidate scent nominated
                bad("semantic")
            else:
                cats.append(INTENDED_DECISION_RERANK_SKIPPED_IN_SHADOW)
        fields: tuple[str, ...] = ("path_advisory",)
    else:
        fields = _FIELDS
    for f in fields:
        a, b = set(getattr(legacy, f)), set(getattr(v2, f))
        if a == b:
            continue
        label = _classify(f, a ^ b, legacy, v2, ref_syntax=ref_syntax)
        if label is None:
            bad(f)
        else:
            cats.append(label)
    return tuple(dict.fromkeys(cats)), tuple(unclassified)


@dataclass(frozen=True)
class ShadowDiffRecord:
    prompt_sha256: str
    legacy_plan_sha256: str
    v2_plan_sha256: str | None
    legacy_ms: float
    v2_ms: float
    v2_timed_out: bool
    v2_error_class: str | None
    legacy_source: str
    legacy_ids: tuple[str, ...]
    v2_ids: tuple[str, ...]
    diff_categories: tuple[str, ...]
    unclassified_diffs: tuple[str, ...]
    ts: float = 0.0


def _ids(p: NormalizedSkillPlan) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*p.explicit, *p.auto, *p.semantic, *p.path_advisory)))


def build_record(
    *, prompt: str, legacy: NormalizedSkillPlan, legacy_source: str, v2: NormalizedSkillPlan | None,
    legacy_ms: float, v2_ms: float, timed_out: bool, error_class: str | None,
) -> ShadowDiffRecord:
    cats: tuple[str, ...] = ()
    unclassified: tuple[str, ...] = ()
    if v2 is not None:
        cats, unclassified = compare_plans(
            legacy, v2, legacy_source=legacy_source, ref_syntax=count_explicit_syntax(prompt),
        )
    return ShadowDiffRecord(
        prompt_sha256=hashlib.sha256((prompt or "").encode()).hexdigest(),
        legacy_plan_sha256=legacy.digest(),
        v2_plan_sha256=v2.digest() if v2 is not None else None,
        legacy_ms=round(legacy_ms, 3), v2_ms=round(v2_ms, 3), v2_timed_out=timed_out, v2_error_class=error_class,
        legacy_source=legacy_source, legacy_ids=_ids(legacy), v2_ids=_ids(v2) if v2 is not None else (),
        diff_categories=cats, unclassified_diffs=unclassified, ts=round(time.time(), 3),
    )


def write_shadow_diff_record(record: ShadowDiffRecord, path: str | None) -> bool:
    """Append one JSON line. Never raises: a broken log must not touch the turn."""
    if not path:
        return False
    try:
        target = os.path.expanduser(path)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        line = json.dumps(asdict(record), sort_keys=True)
        with _write_lock, open(target, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return True
    except Exception:  # noqa: BLE001 - fail-safe by contract
        logger.debug("shadow diff write failed", exc_info=True)
        return False
