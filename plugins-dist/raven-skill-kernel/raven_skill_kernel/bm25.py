"""Standalone pure-Python BM25F index + path/glob helpers for the V2 fast path.

Independent of ``raven.agent.skills.router`` on purpose: shadow parity must compare
legacy against a separately computed plan. Indexes are cached by catalog fingerprint.
"""

from __future__ import annotations

import hashlib
import math
import os
import posixpath
import threading
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

K1 = 1.2
B = 0.75
FIELD_WEIGHTS = {"name": 3.0, "tk": 4.0, "description": 2.0, "headings": 1.0}
_TOK = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a about above after again against all am an and any are as at be because been before being below between both but by "
    "can could did do does doing down during each few for from further get got had has have having he her here hers him his "
    "how i if in into is it its just let make me more most my no nor not now of off on once only or other our out over own "
    "please same she should so some such than that the their them then there these they this those through to too under until "
    "up use using very want was we were what when where which while who whom why will with would you your".split(),
)


def tokenize(text: str, *, drop_stop: bool = False) -> list[str]:
    toks = _TOK.findall((text or "").lower())
    return [t for t in toks if len(t) > 1 and t not in _STOP] if drop_stop else toks


def norm_phrase(text: str) -> str:
    return " ".join(tokenize(text))


CI = os.name == "nt"  # case folding follows the platform, as core does
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[`~]*[ \t]*$|\Z)", re.DOTALL | re.MULTILINE)
_INLINE = re.compile(r"`[^`\n]*`")
_QUOTED = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|\u201c[^\u201d\n]*\u201d|(?<![A-Za-z0-9])'[^'\n]*'(?![A-Za-z0-9])")


def strip_quoted(text: str) -> str:
    """Blank out fenced code, inline code and quoted spans (explicit refs and triggers never live there)."""
    return _QUOTED.sub(" ", _INLINE.sub(" ", _FENCE.sub(" ", text or "")))


def norm_path(raw: str, workspace: Path | None = None) -> str | None:
    p = (raw or "").strip().strip("\"'`()[]{}<>,;:")
    if not p or "://" in p or p.startswith(("//", "\\\\", "/\\", "\\/")):
        return None
    drive = len(p) >= 2 and p[1] == ":" and p[0].isalpha()
    if drive and (len(p) < 3 or p[2] not in "/\\"):
        return None  # drive-relative ``C:foo``
    if p[0] in "/\\" or drive:
        if workspace is None:
            return None
        try:
            p = Path(p).resolve(strict=False).relative_to(Path(workspace).resolve(strict=False)).as_posix()
        except (OSError, ValueError):
            return None
    p = p.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    p = posixpath.normpath(p)
    if p in ("", ".", "..") or p.startswith("../") or p.startswith("/"):
        return None
    return p.lower() if CI else p


def glob_regex(pattern: str) -> re.Pattern[str]:
    pat = pattern.strip().replace("\\", "/")
    pat = pat.lower() if CI else pat
    while pat.startswith("./"):
        pat = pat[2:]
    pat = pat.lstrip("/")
    out, i, n = ["^"], 0, len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if pat[i : i + 2] == "**":
                if pat[i + 2 : i + 3] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _attr(obj: Any, *names: str, default: Any = "") -> Any:
    for n in names:
        v = getattr(obj, n, None)
        if v not in (None, ""):
            return v
    return default


def fingerprint(skills: Iterable[Any]) -> str:
    h = hashlib.sha256()
    for s in skills:
        h.update(repr((
            _attr(s, "canonical_id", "id"), _attr(s, "content_digest"), _attr(s, "name"), _attr(s, "description"),
            tuple(_attr(s, "triggers", default=())), tuple(_attr(s, "keywords", default=())),
            tuple(_attr(s, "paths", default=())), tuple(_attr(s, "headings", default=())),
            _attr(s, "body", "content"), _attr(s, "priority", default=0),
            _attr(s, "disable_model_invocation", default=False),
            tuple(_attr(s, "requires_toolsets", default=())),
        )).encode())
    return h.hexdigest()


@dataclass(frozen=True)
class Doc:
    cid: str
    name: str
    description: str
    body_tokens: int
    digest: str
    priority: int
    disable_model_invocation: bool
    triggers: tuple[str, ...]
    norm_triggers: tuple[str, ...]
    norm_name: str
    globs: tuple[re.Pattern[str], ...]
    has_paths: bool
    requires_toolsets: tuple[str, ...]
    tf: dict[str, dict[str, int]]
    lens: dict[str, int]


class Index:
    def __init__(self, skills: Sequence[Any]) -> None:
        self.docs: list[Doc] = []
        df: dict[str, int] = {}
        totals = {f: 0 for f in FIELD_WEIGHTS}
        for s in skills:
            name = str(_attr(s, "name")).strip()
            if not name:
                continue
            trig = tuple(str(t).strip() for t in _attr(s, "triggers", default=()) if str(t).strip())
            kws = tuple(str(k).strip() for k in _attr(s, "keywords", default=()) if str(k).strip())
            paths = tuple(str(p).strip() for p in _attr(s, "paths", default=()) if str(p).strip())
            desc = str(_attr(s, "description") or name)
            fields = {
                "name": tokenize(name),
                "tk": tokenize(" ".join((*trig, *kws)), drop_stop=True),
                "description": tokenize(desc, drop_stop=True),
                "headings": tokenize(" ".join(_attr(s, "headings", default=())), drop_stop=True),
            }
            tf = {}
            terms: set[str] = set()
            for f, toks in fields.items():
                totals[f] += len(toks)
                c: dict[str, int] = {}
                for t in toks:
                    c[t] = c.get(t, 0) + 1
                    terms.add(t)
                tf[f] = c
            for t in terms:
                df[t] = df.get(t, 0) + 1
            body = str(_attr(s, "body", "content"))
            self.docs.append(Doc(
                cid=str(_attr(s, "canonical_id", "id") or f"local/{name}"), name=name, description=desc,
                body_tokens=max(1, (len(body) + 3) // 4) if body else 0,
                digest=str(_attr(s, "content_digest")), priority=int(_attr(s, "priority", default=0) or 0),
                disable_model_invocation=bool(_attr(s, "disable_model_invocation", default=False)),
                triggers=trig, norm_triggers=tuple(map(norm_phrase, trig)), norm_name=norm_phrase(name),
                globs=tuple(glob_regex(p) for p in paths), has_paths=bool(paths),
                requires_toolsets=tuple(_attr(s, "requires_toolsets", default=())),
                tf=tf, lens={f: len(t) for f, t in fields.items()},
            ))
        n = max(1, len(self.docs))
        self.avg = {f: (t / n) if t else 1.0 for f, t in totals.items()}
        self.idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.path_docs = tuple(d for d in self.docs if d.globs)
        self.by_name: dict[str, list[Doc]] = {}
        for d in self.docs:
            self.by_name.setdefault(d.name.lower(), []).append(d)

    def score(self, d: Doc, terms: Sequence[str]) -> tuple[float, int]:
        score, hits = 0.0, 0
        for term in dict.fromkeys(terms):
            idf = self.idf.get(term, 0.0)
            wtf = 0.0
            for f, w in FIELD_WEIGHTS.items():
                tf = d.tf[f].get(term, 0)
                if tf:
                    wtf += w * tf / (1.0 - B + B * d.lens[f] / self.avg[f])
            if wtf > 0.0:
                hits += 1
                score += idf * (wtf / (K1 + wtf))
        return score, hits


_CACHE: dict[str, Index] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 8


def get_index(fp: str, skills: Sequence[Any]) -> Index:
    with _CACHE_LOCK:
        idx = _CACHE.pop(fp, None)  # re-insert: dict order is the LRU order
        if idx is not None:
            _CACHE[fp] = idx
            return idx
    built = Index(skills)  # built outside the lock; a racing duplicate build is harmless
    with _CACHE_LOCK:
        idx = _CACHE.setdefault(fp, built)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        return idx


_SNAPSHOT_CACHE: dict[int, tuple[Any, str, Index]] = {}


def get_snapshot_index(snapshot: Any) -> Index:
    key = id(snapshot)
    fp = fingerprint(snapshot.skills)
    with _CACHE_LOCK:
        cached = _SNAPSHOT_CACHE.pop(key, None)
        if cached is not None and cached[0] is snapshot and cached[1] == fp:
            _SNAPSHOT_CACHE[key] = cached
            return cached[2]
    built = Index(snapshot.skills)
    with _CACHE_LOCK:
        _SNAPSHOT_CACHE[key] = (snapshot, fp, built)
        while len(_SNAPSHOT_CACHE) > _CACHE_MAX:
            _SNAPSHOT_CACHE.pop(next(iter(_SNAPSHOT_CACHE)))
        return built
