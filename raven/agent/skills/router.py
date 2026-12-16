"""Zero-dependency local hybrid BM25F skill router and per-session snapshot.

Builds an immutable per-session skill snapshot and an in-memory BM25F index
using Python 3.12 standard library only (Windows 11 ARM64 safe). Routes user
turns into deterministic auto-loaded skill bodies and compact shortlists
appended to the tail of the current user message so ``tools``, ``system``, and
earlier ``messages[0..k]`` remain byte-identical for KV-cache prefix reuse.
"""

from __future__ import annotations

import math
import os
import posixpath
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

from loguru import logger

from raven.agent.skills.sections import outline
from raven.config.raven import DEFAULT_BOOTSTRAP_FULL_BODY_MAX_TOKENS

_FORGED_TAG_RE = re.compile(
    r"</\s*(skill|raven-skill-context|raven-restored-skills)\b",
    re.IGNORECASE,
)


def _escape_attr(value: str) -> str:
    return _xml_escape(value, {'"': "&quot;", "'": "&apos;"})


def _sanitize_skill_body(body: str) -> str:
    """Neutralize closing harness tags inside untrusted SKILL.md bodies."""
    return _FORGED_TAG_RE.sub(lambda m: f"&lt;/{m.group(1)}", body)

DEFAULT_SINGLE_BODY_MAX_TOKENS = DEFAULT_BOOTSTRAP_FULL_BODY_MAX_TOKENS
DEFAULT_TURN_BODY_MAX_TOKENS = 16_384
_PREVIEW_MAX_HEADINGS = 40
DEFAULT_SHORTLIST_MAX_TOKENS = 256
DEFAULT_MAX_AUTO_LOAD = 2
DEFAULT_MAX_SHORTLIST = 3
DEFAULT_MIN_SCORE = 1.25
DEFAULT_BM25_K1 = 1.2
DEFAULT_BM25_B = 0.75

FIELD_WEIGHTS: dict[str, float] = {
    "name": 3.0,
    "triggers_keywords": 4.0,
    "description": 2.0,
    "headings": 1.0,
}

SKILL_CONTEXT_OPEN_TAG = '<raven-skill-context source="harness">'
SKILL_CONTEXT_CLOSE_TAG = "</raven-skill-context>"
SKILL_RESTORED_OPEN_TAG = '<raven-restored-skills source="harness">'
SKILL_RESTORED_CLOSE_TAG = "</raven-restored-skills>"

_CODE_FENCE_RE = re.compile(
    r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[`~]*[ \t]*$|\Z)", re.DOTALL | re.MULTILINE
)
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_QUOTED_RE = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|“[^”\n]*”|(?<![A-Za-z0-9])'[^'\n]*'(?![A-Za-z0-9])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EXPLICIT_REF_RE = re.compile(r"(?:^|(?<=[\s(\[{,:;]))([/$])([a-zA-Z0-9][a-zA-Z0-9._-]{0,80})\b")
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")
_PATH_CANDIDATE_RE = re.compile(
    r"""(?<![A-Za-z0-9_])([A-Za-z0-9_./\\-]*[/\\][A-Za-z0-9_.*?-]+(?:\.[A-Za-z0-9_+-]+)?|[A-Za-z0-9_-]+\.[A-Za-z0-9_+-]{1,12})(?![A-Za-z0-9_])"""
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
        "down", "during", "each", "few", "for", "from", "further", "get", "got", "had",
        "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
        "let", "make", "me", "more", "most", "my", "myself", "need", "no", "nor", "not",
        "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "please", "same", "she", "should", "so",
        "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
        "then", "there", "these", "they", "this", "those", "through", "to", "too",
        "under", "until", "up", "use", "using", "very", "want", "was", "we", "were",
        "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
        "would", "you", "your", "yours", "yourself", "yourselves",
    }
)


class MatchTier(IntEnum):
    """Evidence strength tier; higher values sort first."""

    NONE = 0
    LEXICAL_SHORTLIST = 1
    PATH_SHORTLIST = 2
    PATH_AND_LEXICAL_AUTO = 4
    TRIGGER_OR_NAME_AUTO = 5
    EXPLICIT = 6


def estimate_tokens(text: str) -> int:
    """Fast stdlib token approximation (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    """Lowercase ASCII alphanumeric tokenizer with optional stopword filtering."""
    if not text:
        return []
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    return tokens


def _normalize_phrase(text: str) -> str:
    return " ".join(tokenize(text, drop_stopwords=False))


def normalize_rel_path(
    raw_path: str,
    *,
    workspace: Path | None = None,
    case_insensitive: bool | None = None,
) -> str | None:
    """Normalize a workspace-relative path to POSIX form; reject outside-root traversal.

    Returns ``None`` if the path escapes ``workspace`` or is empty/invalid.
    """
    if not raw_path or not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip().strip("\"'`()[]{}<>,;:")
    if not cleaned or "://" in cleaned or cleaned.startswith(("//", "\\\\", "/\\", "\\/")):
        return None
    ci = (os.name == "nt") if case_insensitive is None else case_insensitive

    # Reject Windows drive-relative forms like "C:foo/bar" outright; only treat
    # "C:/..." or "C:\..." as absolute paths to relativize against workspace.
    has_drive_prefix = len(cleaned) >= 2 and cleaned[1] == ":" and cleaned[0].isalpha()
    if has_drive_prefix and (len(cleaned) < 3 or cleaned[2] not in ("/", "\\")):
        return None
    is_drive_abs = has_drive_prefix and len(cleaned) >= 3 and cleaned[2] in ("/", "\\")
    if cleaned.startswith("/") or cleaned.startswith("\\") or is_drive_abs:
        if workspace is None:
            return None
        try:
            ws_norm = workspace.resolve(strict=False)
            p_norm = Path(cleaned).resolve(strict=False)
            rel = p_norm.relative_to(ws_norm)
            cleaned = rel.as_posix()
        except (OSError, ValueError):
            return None

    posix = cleaned.replace("\\", "/")
    while posix.startswith("./"):
        posix = posix[2:]
    posix = posixpath.normpath(posix)
    if posix in {"", "."} or posix == ".." or posix.startswith("../") or posix.startswith("/"):
        return None
    return posix.lower() if ci else posix


def _compile_glob_regex(pattern: str, *, case_insensitive: bool) -> re.Pattern[str]:
    """Compile a POSIX glob pattern with recursive ``**`` support to a regex."""
    pat = pattern.strip().replace("\\", "/")
    while pat.startswith("./"):
        pat = pat[2:]
    if pat.startswith("/"):
        pat = pat[1:]
    if case_insensitive:
        pat = pat.lower()

    out: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(ch))
                i += 1
            else:
                stuff = pat[i + 1 : j].replace("\\", "\\\\")
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                out.append(f"[{stuff}]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    flags = re.IGNORECASE if case_insensitive else 0
    return re.compile("".join(out), flags)


def match_path_globs(
    rel_paths: Sequence[str],
    globs: Sequence[str],
    *,
    case_insensitive: bool | None = None,
) -> tuple[str, ...]:
    """Return normalized ``rel_paths`` that match any pattern in ``globs``."""
    if not rel_paths or not globs:
        return ()
    ci = (os.name == "nt") if case_insensitive is None else case_insensitive
    compiled = [_compile_glob_regex(g, case_insensitive=ci) for g in globs if g and g.strip()]
    if not compiled:
        return ()
    matched: list[str] = []
    seen: set[str] = set()
    for raw in rel_paths:
        norm = normalize_rel_path(raw, case_insensitive=ci)
        if not norm or norm in seen:
            continue
        if any(rx.match(norm) for rx in compiled):
            seen.add(norm)
            matched.append(norm)
    return tuple(matched)


def extract_workspace_paths(
    text: str,
    *,
    workspace: Path | None = None,
    case_insensitive: bool | None = None,
) -> tuple[str, ...]:
    """Extract normalized workspace-relative file paths mentioned in user text."""
    if not text:
        return ()
    ci = (os.name == "nt") if case_insensitive is None else case_insensitive
    found: list[str] = []
    seen: set[str] = set()
    for match in _PATH_CANDIDATE_RE.finditer(_URL_RE.sub(" ", text)):
        raw = match.group(1)
        # Skip explicit /skill-name commands at start of token (single leading slash, no dot/subpath).
        if raw.startswith("/") and "/" not in raw[1:] and "." not in raw:
            continue
        # Skip obvious version numbers like 3.12 or 1.0.
        if re.fullmatch(r"\d+(?:\.\d+)+", raw):
            continue
        norm = normalize_rel_path(raw, workspace=workspace, case_insensitive=ci)
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)
    return tuple(found)


def strip_quoted_regions(text: str) -> str:
    """``text`` with fenced code, inline code and quoted spans blanked out."""
    text = _CODE_FENCE_RE.sub(" ", text)
    text = _INLINE_CODE_RE.sub(" ", text)
    return _QUOTED_RE.sub(" ", text)


def extract_explicit_skill_refs(text: str) -> tuple[str, ...]:
    """Extract explicit ``/skill-name`` or ``$skill-name`` selections in order."""
    if not text:
        return ()
    text = strip_quoted_regions(text)
    refs: list[str] = []
    seen: set[str] = set()
    for match in _EXPLICIT_REF_RE.finditer(text):
        name = match.group(2).strip().lower()
        if name and name not in seen:
            seen.add(name)
            refs.append(name)
    return tuple(refs)


@dataclass(frozen=True)
class IndexedSkill:
    """Immutable session-scoped skill entry inside :class:`SessionSkillSnapshot`."""

    canonical_id: str
    name: str
    description: str
    body: str
    source: str
    content_digest: str
    triggers: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    specialists: tuple[str, ...] = ()
    priority: int = 0
    always: bool = False
    always_apply: bool = False
    inject: str = "full"
    disable_model_invocation: bool = False
    headings: tuple[str, ...] = ()
    requires_toolsets: tuple[str, ...] = ()
    path_str: str = ""
    normalized_triggers: tuple[str, ...] = ()
    compiled_globs: tuple[re.Pattern[str], ...] = ()
    field_tokens: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionSkillSnapshot:
    """Immutable per-session snapshot of visible skills for one agent session."""

    session_key: str
    specialist_id: str | None
    skills: tuple[IndexedSkill, ...]
    by_canonical_id: Mapping[str, IndexedSkill]
    by_name: Mapping[str, IndexedSkill]
    system_full_ids: frozenset[str] = frozenset()


def build_session_snapshot(
    metas: Iterable[Any],
    *,
    session_key: str = "",
    specialist_id: str | None = None,
    system_full_ids: Collection[str] = (),
    blocked_names: Collection[str] = (),
    case_insensitive: bool | None = None,
) -> SessionSkillSnapshot:
    """Build an immutable per-session snapshot honoring ``specialists`` allowlists."""
    ci = (os.name == "nt") if case_insensitive is None else case_insensitive
    blocked_lower = {b.strip().lower() for b in blocked_names if b}
    spec_lower = specialist_id.strip().lower() if specialist_id else None

    entries: list[IndexedSkill] = []
    by_cid: dict[str, IndexedSkill] = {}
    by_name: dict[str, IndexedSkill] = {}

    for meta in metas:
        name = str(getattr(meta, "name", "") or "").strip()
        if not name or name.lower() in blocked_lower:
            continue
        specialists = tuple(str(s).strip() for s in (getattr(meta, "specialists", ()) or ()) if str(s).strip())
        if specialists and spec_lower is not None:
            allowed_specs = {s.lower() for s in specialists}
            if spec_lower not in allowed_specs:
                continue

        source = str(getattr(meta, "source", "local") or "local")
        cid = str(getattr(meta, "id", "") or f"{source}/{name}")
        if cid in by_cid:
            continue
        description = str(getattr(meta, "description", "") or name)
        body = str(getattr(meta, "content", "") or "")
        digest = str(getattr(meta, "content_digest", "") or "")
        triggers = tuple(str(t).strip() for t in (getattr(meta, "triggers", ()) or ()) if str(t).strip())
        keywords = tuple(str(k).strip() for k in (getattr(meta, "keywords", ()) or ()) if str(k).strip())
        paths = tuple(str(p).strip() for p in (getattr(meta, "paths", ()) or ()) if str(p).strip())
        headings = tuple(str(h).strip() for h in (getattr(meta, "headings", ()) or ()) if str(h).strip())
        requires_toolsets = tuple(str(t).strip() for t in (getattr(meta, "requires_toolsets", ()) or ()) if str(t).strip())
        priority = int(getattr(meta, "priority", 0) or 0)
        always = bool(getattr(meta, "always", False))
        always_apply = bool(getattr(meta, "always_apply", False))
        inject = str(getattr(meta, "inject", "full") or "full")
        disable_model_invocation = bool(getattr(meta, "disable_model_invocation", False))
        path_obj = getattr(meta, "path", "")
        path_str = str(path_obj) if path_obj else ""

        norm_triggers = tuple(p for p in (_normalize_phrase(t) for t in triggers) if p)
        compiled_globs = tuple(_compile_glob_regex(g, case_insensitive=ci) for g in paths)

        tk_text = " ".join((*triggers, *keywords))
        ftokens = {
            "name": tuple(tokenize(name, drop_stopwords=False)),
            "triggers_keywords": tuple(tokenize(tk_text, drop_stopwords=True)),
            "description": tuple(tokenize(description, drop_stopwords=True)),
            "headings": tuple(tokenize(" ".join(headings), drop_stopwords=True)),
        }

        entry = IndexedSkill(
            canonical_id=cid,
            name=name,
            description=description,
            body=body,
            source=source,
            content_digest=digest,
            triggers=triggers,
            keywords=keywords,
            paths=paths,
            specialists=specialists,
            priority=priority,
            always=always,
            always_apply=always_apply,
            inject=inject,
            disable_model_invocation=disable_model_invocation,
            headings=headings,
            requires_toolsets=requires_toolsets,
            path_str=path_str,
            normalized_triggers=norm_triggers,
            compiled_globs=compiled_globs,
            field_tokens=ftokens,
        )
        entries.append(entry)
        by_cid[cid] = entry
        by_name.setdefault(name.lower(), entry)

    entries.sort(key=lambda e: (-e.priority, e.canonical_id))
    return SessionSkillSnapshot(
        session_key=session_key,
        specialist_id=specialist_id,
        skills=tuple(entries),
        by_canonical_id=by_cid,
        by_name=by_name,
        system_full_ids=frozenset(system_full_ids),
    )


@dataclass(frozen=True)
class RoutedSkillHit:
    """Single routed skill decision with provenance and evidence."""

    skill: IndexedSkill
    tier: MatchTier
    score: float
    matched_paths: tuple[str, ...] = ()
    matched_trigger: str = ""
    budget_deferred: bool = False
    ambiguous_with: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoutingPlan:
    """Deterministic per-turn routing plan produced by :class:`SkillRouter`."""

    auto_loaded: tuple[RoutedSkillHit, ...] = ()
    shortlisted: tuple[RoutedSkillHit, ...] = ()
    budget_deferred: tuple[str, ...] = ()
    previews: tuple[RoutedSkillHit, ...] = ()
    extracted_paths: tuple[str, ...] = ()
    explicit_refs: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.auto_loaded and not self.shortlisted and not self.previews

    def telemetry_dict(self) -> dict[str, Any]:
        return {
            "routed_ids": [h.skill.canonical_id for h in (*self.auto_loaded, *self.previews, *self.shortlisted)],
            "auto_loaded": [h.skill.canonical_id for h in self.auto_loaded],
            "previews": [h.skill.canonical_id for h in self.previews],
            "shortlisted": [h.skill.canonical_id for h in self.shortlisted],
            "budget_deferred": list(self.budget_deferred),
            "extracted_paths": list(self.extracted_paths),
            "explicit_refs": list(self.explicit_refs),
        }


class SkillRouter:
    """In-memory BM25F hybrid router built once per session snapshot."""

    def __init__(
        self,
        snapshot: SessionSkillSnapshot,
        *,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        min_score: float = DEFAULT_MIN_SCORE,
        max_auto_load: int = DEFAULT_MAX_AUTO_LOAD,
        max_shortlist: int = DEFAULT_MAX_SHORTLIST,
        single_body_max_tokens: int = DEFAULT_SINGLE_BODY_MAX_TOKENS,
        turn_body_max_tokens: int = DEFAULT_TURN_BODY_MAX_TOKENS,
        shortlist_max_tokens: int = DEFAULT_SHORTLIST_MAX_TOKENS,
        case_insensitive: bool | None = None,
    ) -> None:
        self.snapshot = snapshot
        self._k1 = k1
        self._b = b
        self._min_score = min_score
        self._max_auto_load = max_auto_load
        self._max_shortlist = max_shortlist
        self._single_body_max_tokens = single_body_max_tokens
        self._turn_body_max_tokens = turn_body_max_tokens
        self._shortlist_max_tokens = shortlist_max_tokens
        self._ci = (os.name == "nt") if case_insensitive is None else case_insensitive

        # Precompute BM25F field term frequencies, average field lengths, and corpus IDF.
        self._doc_count = len(snapshot.skills)
        field_tfs: list[dict[str, dict[str, int]]] = []
        field_lens: list[dict[str, int]] = []
        self._term_scores: list[dict[str, float]] = []
        self._doc_token_sets: list[frozenset[str]] = []
        self._normalized_names = tuple(_normalize_phrase(skill.name) for skill in snapshot.skills)
        self._idf: dict[str, float] = {}

        field_len_totals: dict[str, int] = {f: 0 for f in FIELD_WEIGHTS}
        df: dict[str, int] = {}

        for skill in snapshot.skills:
            tf_by_field: dict[str, dict[str, int]] = {}
            len_by_field: dict[str, int] = {}
            doc_terms: set[str] = set()
            for fname in FIELD_WEIGHTS:
                toks = skill.field_tokens.get(fname, ())
                len_by_field[fname] = len(toks)
                field_len_totals[fname] += len(toks)
                counts: dict[str, int] = {}
                for t in toks:
                    counts[t] = counts.get(t, 0) + 1
                    doc_terms.add(t)
                tf_by_field[fname] = counts
            for t in doc_terms:
                df[t] = df.get(t, 0) + 1
            field_tfs.append(tf_by_field)
            field_lens.append(len_by_field)
            self._doc_token_sets.append(frozenset(doc_terms))

        n = max(1, self._doc_count)
        avg_field_len = {fname: total / n if total else 1.0 for fname, total in field_len_totals.items()}

        for term, freq in df.items():
            # Standard Robertson-Sparck Jones IDF with +1 smoothing so rare terms stay positive.
            self._idf[term] = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))

        for tf_by_field, len_by_field in zip(field_tfs, field_lens):
            weighted_tfs: dict[str, float] = {}
            for fname, weight in FIELD_WEIGHTS.items():
                counts = tf_by_field[fname]
                if not counts:
                    continue
                norm = 1.0 - self._b + self._b * (len_by_field[fname] / avg_field_len[fname])
                for term, tf in counts.items():
                    weighted_tfs[term] = weighted_tfs.get(term, 0.0) + weight * (tf / norm)
            self._term_scores.append({
                term: self._idf[term] * (tf / (self._k1 + tf))
                for term, tf in weighted_tfs.items() if tf > 0.0
            })

    def _bm25f_score(self, doc_idx: int, query_terms: Sequence[str]) -> tuple[float, int, float]:
        """Return ``(score, distinct_hits, covered_idf_ratio)`` for ``doc_idx``."""
        if not query_terms:
            return 0.0, 0, 0.0
        term_scores = self._term_scores[doc_idx]
        score = 0.0
        distinct_hits = 0
        covered_idf = 0.0
        total_idf = 0.0
        seen_terms: set[str] = set()

        for term in query_terms:
            if term in seen_terms:
                continue
            seen_terms.add(term)
            idf = self._idf.get(term, 0.0)
            total_idf += idf if idf > 0.0 else 0.5
            if (term_score := term_scores.get(term)) is not None:
                distinct_hits += 1
                covered_idf += idf if idf > 0.0 else 0.5
                score += term_score

        ratio = (covered_idf / total_idf) if total_idf > 0.0 else 0.0
        return score, distinct_hits, ratio

    def _match_skill_paths(self, skill: IndexedSkill, rel_paths: Sequence[str]) -> tuple[str, ...]:
        if not skill.compiled_globs or not rel_paths:
            return ()
        matched: list[str] = []
        for p in rel_paths:
            if any(rx.match(p) for rx in skill.compiled_globs):
                matched.append(p)
        return tuple(matched)

    def _match_exact_trigger_or_name(self, skill: IndexedSkill, norm_name: str, norm_query: str) -> str:
        """Return matched literal trigger phrase or exact skill name, or ``""``."""
        if not norm_query:
            return ""
        padded = f" {norm_query} "
        for raw, norm_trig in zip(skill.triggers, skill.normalized_triggers):
            if norm_trig and f" {norm_trig} " in padded:
                return raw
        if norm_name and len(norm_name) >= 3 and f" {norm_name} " in padded:
            return skill.name
        return ""

    def route(
        self,
        user_message: str,
        *,
        workspace: Path | None = None,
        explicit_paths: Sequence[str] = (),
        resident_keys: Collection[tuple[str, str]] = (),
        resident_names: Collection[str] = (),
        session_touched_paths: Sequence[str] = (),
    ) -> RoutingPlan:
        """Produce a deterministic :class:`RoutingPlan` for one user turn.

        Auto-load needs evidence in the current turn: an explicit ``/skill``, a
        concrete ``paths:`` match, or an exact multi-word trigger. Past file
        touches and lexical scores only nominate.
        """
        if not user_message or not self.snapshot.skills:
            return RoutingPlan()

        resident_key_set = set(resident_keys)
        resident_name_set = {n.strip().lower() for n in resident_names if n}
        resident_empty_digest_names = {
            cid.rsplit("/", 1)[-1].strip().lower()
            for cid, dig in resident_key_set
            if not dig and cid
        }

        def _is_resident(skill: IndexedSkill) -> bool:
            if skill.canonical_id in self.snapshot.system_full_ids:
                return True
            if (skill.canonical_id, skill.content_digest) in resident_key_set:
                return True
            name_l = skill.name.lower()
            if name_l in resident_name_set and (
                not skill.content_digest or name_l in resident_empty_digest_names
            ):
                return True
            return False

        explicit_refs = extract_explicit_skill_refs(user_message)
        extracted = list(extract_workspace_paths(user_message, workspace=workspace, case_insensitive=self._ci))
        for p in explicit_paths:
            norm = normalize_rel_path(p, workspace=workspace, case_insensitive=self._ci)
            if norm and norm not in extracted:
                extracted.append(norm)
        rel_paths = tuple(extracted)

        touched: list[str] = []
        for tp in session_touched_paths:
            norm = normalize_rel_path(tp, workspace=workspace, case_insensitive=self._ci)
            if norm and norm not in touched and norm not in rel_paths:
                touched.append(norm)
        norm_query = _normalize_phrase(strip_quoted_regions(user_message))
        query_terms = tokenize(user_message, drop_stopwords=True)
        query_term_set = set(query_terms)

        # 1. Explicit selections (/skill-name or $skill-name) bypass path scope & disable_model_invocation.
        explicit_hits: list[RoutedSkillHit] = []
        chosen_cids: set[str] = set()
        ambiguous: list[RoutedSkillHit] = []
        for ref in explicit_refs:
            skill = self.snapshot.by_name.get(ref)
            if skill is None:
                continue
            same_name = [x for x in self.snapshot.skills if x.name.lower() == ref]
            if len(same_name) > 1:
                # Ambiguous bare id: nominate every owner, auto-load none.
                for dup in same_name:
                    ambiguous.append(
                        RoutedSkillHit(skill=dup, tier=MatchTier.LEXICAL_SHORTLIST, score=50.0, matched_trigger=ref,
                                       ambiguous_with=tuple(sorted(x.canonical_id for x in same_name)))
                    )
                    chosen_cids.add(dup.canonical_id)
                continue
            if skill.canonical_id in chosen_cids:
                continue
            chosen_cids.add(skill.canonical_id)
            explicit_hits.append(
                RoutedSkillHit(
                    skill=skill,
                    tier=MatchTier.EXPLICIT,
                    score=100.0,
                    matched_trigger=ref,
                )
            )

        # 2. Score implicit candidates.
        scored_rows: list[tuple[int, IndexedSkill, float, float, int, float, tuple[str, ...], str, bool]] = []
        for idx, skill in enumerate(self.snapshot.skills):
            if skill.canonical_id in chosen_cids:
                continue
            if skill.disable_model_invocation:
                continue
            if _is_resident(skill):
                continue

            matched_paths = self._match_skill_paths(skill, rel_paths)
            touched_paths = self._match_skill_paths(skill, touched) if not matched_paths else ()
            # If a skill declares paths and concrete paths are present, require path match.
            if skill.paths and rel_paths and not matched_paths and not touched_paths:
                continue

            matched_trigger = self._match_exact_trigger_or_name(skill, self._normalized_names[idx], norm_query)
            raw_bm25, distinct_hits, idf_ratio = (
                (0.0, 0, 0.0) if self._doc_token_sets[idx].isdisjoint(query_term_set)
                else self._bm25f_score(idx, query_terms)
            )
            score = raw_bm25
            if matched_trigger:
                score += 4.0
            if matched_paths:
                score += 2.0
            elif touched_paths:
                score += 1.0

            scored_rows.append(
                (idx, skill, raw_bm25, score, distinct_hits, idf_ratio, matched_paths or touched_paths,
                 matched_trigger, bool(matched_paths))
            )

        # Check trigger/name uniqueness across implicit candidates.
        trigger_counts: dict[str, int] = {}
        for row in scored_rows:
            trig = row[7]
            if trig:
                key = trig.lower()
                trigger_counts[key] = trigger_counts.get(key, 0) + 1

        auto_candidates: list[RoutedSkillHit] = []
        shortlist_candidates: list[RoutedSkillHit] = []

        for _, skill, raw_bm25, score, distinct_hits, idf_ratio, matched_paths, matched_trigger, path_in_turn in scored_rows:
            # Path-scoped skill with no concrete paths in prompt: shortlist only, never auto-load.
            path_blocks_autoload = bool(skill.paths) and not path_in_turn
            trigger_auto = (
                bool(matched_trigger)
                and trigger_counts.get(matched_trigger.lower(), 0) == 1
                and len(_normalize_phrase(matched_trigger).split()) >= 2
            )

            tier = MatchTier.NONE
            if not path_blocks_autoload:
                if trigger_auto:
                    tier = MatchTier.TRIGGER_OR_NAME_AUTO
                elif matched_paths and path_in_turn:
                    tier = MatchTier.PATH_AND_LEXICAL_AUTO

            if tier >= MatchTier.PATH_AND_LEXICAL_AUTO:
                candidates = auto_candidates
            elif matched_paths:
                tier, candidates = MatchTier.PATH_SHORTLIST, shortlist_candidates
            elif score >= self._min_score and (distinct_hits >= 1 or matched_trigger):
                tier, candidates = MatchTier.LEXICAL_SHORTLIST, shortlist_candidates
            else:
                continue
            candidates.append(RoutedSkillHit(
                skill=skill, tier=tier, score=score, matched_paths=matched_paths, matched_trigger=matched_trigger
            ))

        auto_candidates.sort(key=lambda h: (-int(h.tier), -h.score, -h.skill.priority, h.skill.canonical_id))
        shortlist_candidates.sort(key=lambda h: (-int(h.tier), -h.score, -h.skill.priority, h.skill.canonical_id))

        # Apply implicit auto-load cap (max 2 implicit skills/turn; explicit refs always attempted first).
        selected_auto: list[RoutedSkillHit] = list(explicit_hits)
        selected_auto.extend(auto_candidates[: self._max_auto_load])
        overflow_auto = auto_candidates[self._max_auto_load :]

        # Enforce whole-body token budgets; never silently truncate — demote over-budget to shortlist.
        final_auto: list[RoutedSkillHit] = []
        previews: list[RoutedSkillHit] = []
        budget_deferred_ids: list[str] = []
        used_body_tokens = 0

        for hit in selected_auto:
            body_tokens = estimate_tokens(hit.skill.body)
            single_over = body_tokens > self._single_body_max_tokens
            turn_over = (used_body_tokens + body_tokens) > self._turn_body_max_tokens
            if single_over or turn_over:
                budget_deferred_ids.append(hit.skill.canonical_id)
                previews.append(
                    RoutedSkillHit(
                        skill=hit.skill,
                        tier=hit.tier,
                        score=hit.score,
                        matched_paths=hit.matched_paths,
                        matched_trigger=hit.matched_trigger,
                        budget_deferred=True,
                    )
                )
                continue
            final_auto.append(hit)
            used_body_tokens += body_tokens

        # Combine shortlist: budget-deferred + overflow auto + shortlist candidates, capped at max_shortlist & token cap.
        combined_shortlist = [*ambiguous, *overflow_auto, *shortlist_candidates]
        final_shortlist: list[RoutedSkillHit] = []
        seen_shortlist: set[str] = {h.skill.canonical_id for h in (*final_auto, *previews)}
        used_shortlist_tokens = 0

        for hit in combined_shortlist:
            if len(final_shortlist) >= self._max_shortlist and not hit.ambiguous_with:
                break
            if hit.skill.canonical_id in seen_shortlist:
                continue
            row_cost = estimate_tokens(f"- {hit.skill.name}: {hit.skill.description[:120]}")
            if final_shortlist and not hit.ambiguous_with and (used_shortlist_tokens + row_cost) > self._shortlist_max_tokens:
                break
            seen_shortlist.add(hit.skill.canonical_id)
            final_shortlist.append(hit)
            used_shortlist_tokens += row_cost

        plan = RoutingPlan(
            auto_loaded=tuple(final_auto),
            shortlisted=tuple(final_shortlist),
            budget_deferred=tuple(budget_deferred_ids),
            previews=tuple(previews),
            extracted_paths=rel_paths,
            explicit_refs=explicit_refs,
        )
        if not plan.empty:
            logger.info("skill_router.plan {}", plan.telemetry_dict())
        return plan

    def match_advisory_paths(
        self,
        paths: Sequence[str],
        *,
        workspace: Path | None = None,
        read_skill_names: Collection[str] = (),
        max_skills: int = 2,
    ) -> tuple[IndexedSkill, ...]:
        """Return up to ``max_skills`` unread ``paths:``-scoped skills matching ``paths``."""
        if not paths or not self.snapshot.skills:
            return ()
        norm_paths: list[str] = []
        for raw in paths:
            norm = normalize_rel_path(raw, workspace=workspace, case_insensitive=self._ci)
            if norm and norm not in norm_paths:
                norm_paths.append(norm)
        if not norm_paths:
            return ()
        read_lower = {r.strip().lower() for r in read_skill_names if r}
        hits: list[IndexedSkill] = []
        for skill in self.snapshot.skills:
            if not skill.compiled_globs:
                continue
            if skill.disable_model_invocation:
                continue
            if skill.name.lower() in read_lower or skill.canonical_id in self.snapshot.system_full_ids:
                continue
            if self._match_skill_paths(skill, norm_paths):
                hits.append(skill)
                if len(hits) >= max_skills:
                    break
        return tuple(hits)


def render_skill_context_block(plan: RoutingPlan) -> str:
    """Serialize a deterministic ``<raven-skill-context source="harness">`` block."""
    if plan.empty:
        return ""
    lines: list[str] = [SKILL_CONTEXT_OPEN_TAG]
    if plan.auto_loaded:
        lines.append("## Auto-Loaded Skills")
        for hit in plan.auto_loaded:
            skill = hit.skill
            lines.append(
                f'<skill id="{_escape_attr(skill.canonical_id)}" '
                f'name="{_escape_attr(skill.name)}" '
                f'digest="{_escape_attr(skill.content_digest[:12])}">'
            )
            lines.append(_sanitize_skill_body(skill.body.strip()))
            lines.append("</skill>")
    if plan.previews:
        lines.append("## Skill Previews (body_not_inlined)")
        for hit in plan.previews:
            skill = hit.skill
            desc = _sanitize_skill_body(skill.description.strip())
            if len(desc) > 200:
                desc = desc[:197].rstrip() + "..."
            lines.append(
                f'<skill id="{_escape_attr(skill.canonical_id)}" name="{_escape_attr(skill.name)}" '
                f'digest="{_escape_attr(skill.content_digest[:12])}" preview="true" body_not_inlined="true">'
            )
            lines.append(f"summary: {desc}")
            lines.append(f"[preview — call read_skill(id, section=...) with id local/{skill.name}]")
            heads = outline(skill.body)
            for heading in heads[:_PREVIEW_MAX_HEADINGS]:
                lines.append(f"- ## {_sanitize_skill_body(heading)}")
            if len(heads) > _PREVIEW_MAX_HEADINGS:
                lines.append(f"... (+{len(heads) - _PREVIEW_MAX_HEADINGS} more)")
            lines.append("</skill>")
    if plan.shortlisted:
        lines.append("## Candidate Skills (call read_skill to load)")
        for hit in plan.shortlisted:
            skill = hit.skill
            desc = _sanitize_skill_body(skill.description.strip())
            if len(desc) > 120:
                desc = desc[:117].rstrip() + "..."
            note = " [over turn body budget - call read_skill]" if hit.budget_deferred else ""
            if hit.ambiguous_with:
                note += f" [ambiguous /{hit.matched_trigger}: matches {', '.join(hit.ambiguous_with)}; pick one id]"
            lines.append(f'- `local/{skill.name}` ({skill.canonical_id}): {desc}{note}')
    lines.append(SKILL_CONTEXT_CLOSE_TAG)
    return "\n".join(lines)


def render_restored_skills_block(
    skills: Sequence[IndexedSkill],
    *,
    max_skills: int = 3,
    max_tokens: int = DEFAULT_TURN_BODY_MAX_TOKENS,
) -> tuple[str, tuple[IndexedSkill, ...]]:
    """Render up to ``max_skills`` exact skill bodies into ``<raven-restored-skills>``.

    Returns ``(rendered_block, restored_skills)`` so callers know which skills
    remain ``resident_in_context`` after compaction and which were evicted.
    """
    restored: list[IndexedSkill] = []
    used_tokens = 0
    for skill in skills:
        if len(restored) >= max_skills:
            break
        cost = estimate_tokens(skill.body)
        if restored and (used_tokens + cost) > max_tokens:
            break
        if not restored and cost > max_tokens:
            continue
        restored.append(skill)
        used_tokens += cost
    if not restored:
        return "", ()
    lines: list[str] = [SKILL_RESTORED_OPEN_TAG]
    for skill in restored:
        lines.append(
            f'<skill id="{_escape_attr(skill.canonical_id)}" '
            f'name="{_escape_attr(skill.name)}" '
            f'digest="{_escape_attr(skill.content_digest[:12])}">'
        )
        lines.append(_sanitize_skill_body(skill.body.strip()))
        lines.append("</skill>")
    lines.append(SKILL_RESTORED_CLOSE_TAG)
    return "\n".join(lines), tuple(restored)
