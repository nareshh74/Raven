"""Markdown ``##`` section outline/extraction shared by router previews and ``read_skill``."""

from __future__ import annotations

import re

_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")


def _headings(body: str) -> list[tuple[int, int, str]]:
    """``(line_index, level, text)`` for each heading outside fenced code blocks."""
    out: list[tuple[int, int, str]] = []
    fence = ""
    for i, line in enumerate(body.splitlines()):
        m = _FENCE_RE.match(line)
        if m:
            token, rest = m.group(1), m.group(2)
            if not fence:
                fence = token
                continue
            if token[0] == fence[0] and len(token) >= len(fence) and not rest.strip():
                fence = ""
            continue
        if fence:
            continue
        h = _HEADING_RE.match(line)
        if h:
            out.append((i, len(h.group(1)), h.group(2).strip()))
    return out


def _labels(heads: list[tuple[int, int, str]]) -> list[str]:
    """Selector label per ``##`` heading; repeats get a stable ``[n]`` suffix."""
    seen: dict[str, int] = {}
    totals: dict[str, int] = {}
    for _, level, text in heads:
        if level == 2:
            totals[text.lower()] = totals.get(text.lower(), 0) + 1
    labels: list[str] = []
    for _, level, text in heads:
        if level != 2:
            continue
        key = text.lower()
        seen[key] = seen.get(key, 0) + 1
        labels.append(f"{text} [{seen[key]}]" if totals[key] > 1 else text)
    return labels


def outline(body: str) -> list[str]:
    """Selector labels of the top-level ``##`` headings, in document order."""
    return _labels(_headings(body))


def extract_section(body: str, selector: str) -> str | None:
    """The ``##`` section matching ``selector`` with nested subsections, or ``None``."""
    want = " ".join(selector.split()).lower()
    if not want:
        return None
    heads = _headings(body)
    labels = _labels(heads)
    lines = body.splitlines()
    twos = [h for h in heads if h[1] == 2]
    for idx, label in enumerate(labels):
        if label.lower() != want:
            continue
        start = twos[idx][0]
        end = len(lines)
        for line_idx, level, _ in heads:
            if line_idx > start and level <= 2:
                end = line_idx
                break
        return "\n".join(lines[start:end]).rstrip()
    return None
