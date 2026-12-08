"""MCP tool results feed the research ledger, so cited MCP-surfaced URLs are not 'fabricated'."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "agents" / "raven-research" / "plugins" / "research-flow"))

from research_flow.support.mcp_ledger import harvest_mcp_rows  # noqa: E402
from research_flow.support.process_appendix import build_trail  # noqa: E402


def _call(cid, name, args):
    return {"role": "assistant", "tool_calls": [{"id": cid, "function": {"name": name, "arguments": args}}]}


def _res(cid, name, content):
    return {"role": "tool", "tool_call_id": cid, "name": name, "content": content}


def test_mcp_result_urls_become_search_rows():
    msgs = [
        _call("1", "mcp_consensus_search", '{"query":"x"}'),
        _res("1", "mcp_consensus_search", "see https://paper.example/a and https://paper.example/b."),
    ]
    rows = harvest_mcp_rows(msgs, set())
    assert rows == [
        {
            "op": "search",
            "source": "mcp",
            "query": "mcp_consensus_search",
            "urls": ["https://paper.example/a", "https://paper.example/b"],
        }
    ]


def test_page_reading_mcp_tool_records_fetch():
    msgs = [
        _call("1", "mcp_firecrawl_firecrawl_scrape", '{"url":"https://p.example/x"}'),
        _res("1", "mcp_firecrawl_firecrawl_scrape", "# page body"),
    ]
    rows = harvest_mcp_rows(msgs, set())
    assert {"op": "fetch", "url": "https://p.example/x", "ok": True, "chars": 11, "source": "mcp"} in rows


def test_errors_and_repeats_are_skipped():
    seen: set[str] = set()
    msgs = [_call("1", "mcp_x_y", "{}"), _res("1", "mcp_x_y", "Error: boom https://e.example/z")]
    assert harvest_mcp_rows(msgs, seen) == []
    ok = [_call("2", "mcp_x_y", "{}"), _res("2", "mcp_x_y", "https://e.example/z")]
    assert len(harvest_mcp_rows(ok, seen)) == 1
    assert harvest_mcp_rows(ok, seen) == []


def test_non_mcp_tools_ignored():
    msgs = [_call("1", "web_search", "{}"), _res("1", "web_search", "https://w.example/a")]
    assert harvest_mcp_rows(msgs, set()) == []


def test_cited_mcp_url_not_flagged_but_fabricated_still_is():
    msgs = [
        _call("1", "mcp_lacuna-research_get_paper", '{"id":"p"}'),
        _res("1", "mcp_lacuna-research_get_paper", "https://real.example/p"),
    ]
    rows = harvest_mcp_rows(msgs, set()) + [{"op": "search", "query": "q", "urls": []}]
    ok = build_trail(rows, "[a](https://real.example/p)")
    assert ok.cited_never_surfaced == []
    assert "appear nowhere in this run" not in ok.render()
    bad = build_trail(rows, "[a](https://real.example/p) [b](https://fake.example/q)")
    assert len(bad.cited_never_surfaced) == 1
    assert "appear nowhere in this run" in bad.render()


def test_backtick_and_fullwidth_punctuation_end_a_url():
    msgs = [
        _call("1", "mcp_x_y", "{}"),
        _res("1", "mcp_x_y", "`https://a.example/p` and https://b.example/q\uff0cnext"),
    ]
    assert harvest_mcp_rows(msgs, set())[0]["urls"] == ["https://a.example/p", "https://b.example/q"]


def test_error_handling_page_is_content_not_an_error():
    msgs = [_call("1", "mcp_x_y", "{}"), _res("1", "mcp_x_y", "Error handling in Go https://go.example/e")]
    assert len(harvest_mcp_rows(msgs, set())) == 1


def test_real_errors_skipped_and_marked_done():
    done: set[str] = set()
    msgs = [
        _call("1", "mcp_x_y", "{}"),
        _res("1", "mcp_x_y", "Tool mcp_x_y execution failed: https://e.example/1"),
        _call("2", "mcp_x_y", "{}"),
        _res("2", "mcp_x_y", '{"error": "x", "url": "https://e.example/2"}'),
        _call("3", "mcp_x_y", "{}"),
        _res("3", "mcp_x_y", "Error: nope https://e.example/3"),
    ]
    assert harvest_mcp_rows(msgs, done) == []
    assert done == {"1", "2", "3"}


def test_list_content_blocks_are_read():
    blocks = [{"type": "text", "text": "see https://l.example/a"}, {"type": "image"}]
    msgs = [_call("1", "mcp_x_y", "{}"), _res("1", "mcp_x_y", blocks)]
    assert harvest_mcp_rows(msgs, set())[0]["urls"] == ["https://l.example/a"]


@pytest.mark.asyncio
async def test_turn_end_to_end_ledger_to_appendix(tmp_path):
    from research_flow.config import FlowConfig
    from research_flow.flow import TurnFrame
    from research_flow.state import SessionStore
    from research_flow.support import ledger
    from research_flow.support.process_appendix import build_appendix, read_ledger

    from raven.contracts.loop_hooks import AgentHookContext

    ledger.set_ledger_dir(tmp_path / "ledger")
    path = ledger.open_product_ledger("t1")
    try:
        frame = TurnFrame(FlowConfig(enabled=True), SessionStore(tmp_path), None)
        msgs = [
            _call("1", "mcp_lacuna-research_get_paper", '{"url":"https://real.example/p"}'),
            _res("1", "mcp_lacuna-research_get_paper", "`https://real.example/p` Error handling in Go"),
        ]
        ctx = AgentHookContext(session_key="cli:t", messages=msgs, turn_base=0)
        await frame.after_iteration(ctx)
        await frame.after_iteration(ctx)
        assert "_mcp_ledger_done" in ctx.metadata
        text, counters = build_appendix(path, "[a](https://real.example/p)")
        assert counters["emitted"] and "appear nowhere" not in text
        rows = read_ledger(path)
        assert [(r["op"], r.get("url"), r.get("urls")) for r in rows] == [
            ("search", None, ["https://real.example/p"]),
            ("fetch", "https://real.example/p", None),
        ]
        await frame.after_send(ctx)
        assert "_mcp_ledger_done" not in ctx.metadata
    finally:
        ledger.close_product_ledger()
        ledger.set_ledger_dir(None)
