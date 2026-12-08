"""Turn MCP tool results into ledger rows so the citation trail sees what MCP surfaced.

``build_trail`` only knows ``web_search``/``web_fetch`` rows; a URL returned by
consensus, lacuna, markitdown or firecrawl-mcp would be flagged as appearing nowhere.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

# Stops at whitespace, quotes, backticks, brackets and CJK punctuation / full-width forms.
_URL_RE = re.compile(r"https?://[^\s<>\"'`\])\u3000-\u303f\uff00-\uffef]+")
_TRAIL = ".,;:)"
# Tools that read one page: their ``url`` argument counts as opened.
# ``sanitary_form`` keeps the dash, so the server is ``lacuna-research`` in a tool name.
_READERS = re.compile(r"^mcp_(markitdown_|firecrawl_\w*scrape|scrapling_|lacuna-research_get_)")
# A real failure, not a page that merely starts with the word "Error".
_ERROR_PREFIX = re.compile(r"^(Error:|Tool\b.*\bexecution failed:)")


def _text(content: Any) -> str | None:
    """Text of a string or a list of content blocks; ``None`` when there is none."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b if isinstance(b, str) else b["text"]
            for b in content
            if isinstance(b, str) or (isinstance(b, dict) and isinstance(b.get("text"), str))
        )
    return None


def _is_error(text: str) -> bool:
    head = text.lstrip()
    if _ERROR_PREFIX.match(head.split("\n", 1)[0]):
        return True
    if head.startswith("{"):
        try:
            obj = json.loads(head)
        except ValueError:
            return False
        return isinstance(obj, dict) and bool(obj.get("error") or obj.get("isError"))
    return False


def _urls(text: str) -> list[str]:
    out: list[str] = []
    for u in _URL_RE.findall(text):
        u = u.rstrip(_TRAIL)
        if u not in out:
            out.append(u)
    return out


def _args(msgs: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for m in msgs:
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            except ValueError:
                args = {}
            by_id[str(call.get("id"))] = args if isinstance(args, dict) else {}
    return by_id


def harvest_mcp_rows(messages: Iterable[dict[str, Any]], done: set[str]) -> list[dict[str, Any]]:
    """Ledger rows for successful ``mcp_*`` results not yet in ``done`` (tool_call ids, mutated).

    Failed results are marked done too, so they are not re-scanned every iteration.
    """
    msgs = list(messages)
    args_by_id = _args(msgs)
    rows: list[dict[str, Any]] = []
    for m in msgs:
        name = str(m.get("name") or "")
        cid = str(m.get("tool_call_id") or "")
        if m.get("role") != "tool" or not name.startswith("mcp_"):
            continue
        content = _text(m.get("content"))
        if content is None:
            continue
        key = cid or f"{name}:{content}"
        if key in done:
            continue
        done.add(key)
        if _is_error(content):
            continue
        if urls := _urls(content):
            rows.append({"op": "search", "source": "mcp", "query": name, "urls": urls})
        target = args_by_id.get(cid, {}).get("url")
        if isinstance(target, str) and target.startswith("http") and _READERS.match(name):
            rows.append({"op": "fetch", "url": target, "ok": True, "chars": len(content), "source": "mcp"})
    return rows
