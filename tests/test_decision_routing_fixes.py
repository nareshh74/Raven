"""Regressions: specialist auto-routing advert, slow-source isolation, decision logging/spans."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from loguru import logger

from raven.agent import decision_model as dm
from raven.agent.subagent.spawn_tool import SpawnTool
from raven.memory_engine.skill_forge import router as router_mod
from raven.memory_engine.skill_forge.router import SkillForgeRouter
from raven.providers.binding import ModelBinding
from raven.memory_engine.skill_forge.types import RouterHit


@pytest.fixture(autouse=True)
def _clear():
    dm._CIRCUITS.clear()
    dm._WARNED.clear()


class _Src:
    def __init__(self, name, delay=0.0):
        self.name, self.weight, self.delay = name, 1.0, delay

    async def search(self, query, history, k):
        await asyncio.sleep(self.delay)
        return [RouterHit(qualified_id=f"{self.name}/a", name="a", content="a", score=0.5)]


@pytest.mark.asyncio
async def test_slow_source_does_not_block_fast_source(monkeypatch):
    monkeypatch.setattr(router_mod, "SOURCE_TIMEOUT_S", 0.05)
    r = SkillForgeRouter([_Src("local"), _Src("hub", delay=5)])
    hits = await asyncio.wait_for(r.select("q", [], k=3), timeout=1)
    assert [h.qualified_id for h in hits] == ["local/a"]


def _status_chat(status, body):
    async def chat(*a, **k):
        req = httpx.Request("POST", "http://x/v1/chat")
        raise httpx.HTTPStatusError("boom", request=req, response=httpx.Response(status, text=body, request=req))

    return chat


@pytest.mark.asyncio
async def test_http_failure_logs_status_and_scrubbed_truncated_body():
    events = []
    sink = logger.add(lambda m: events.append(m.record))
    body = "denied Bearer sk-abcdef123456 " + "x" * 500
    try:
        b = ModelBinding(SimpleNamespace(chat=_status_chat(403, body)), "m")
        assert await dm.select_skills_with_decision_model(b, "q", [("a", "d")]) is None
    finally:
        logger.remove(sink)
    ev = next(e for e in events if e["extra"].get("event") == "decision_model.fallback")
    assert "http_status=403" in ev["message"] and "http_4xx" in ev["message"]
    assert "sk-abcdef123456" not in ev["message"] and "[redacted]" in ev["message"]
    assert len(ev["message"]) < 450


@pytest.mark.asyncio
async def test_decision_span_attributes(monkeypatch):
    captured = []

    class _Span:
        def set(self, attrs=None, **kw):
            captured.append(attrs)

    class _Ctx:
        def __enter__(self):
            return _Span()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(dm.trace, "span", lambda *a, **k: _Ctx())
    b = ModelBinding(SimpleNamespace(chat=_status_chat(503, "down")), "m")
    await dm.select_skills_with_decision_model(b, "q", [("a", "d")])
    attrs = captured[0]
    assert attrs["decision.outcome"] == "fallback"
    assert attrs["decision.fallback_reason"] == "http_5xx"
    assert attrs["decision.http_status"] == 503
    assert attrs["decision.use_case"] == "skills" and attrs["decision.model"] == "m"
    assert "decision.latency_ms" in attrs


def _binding():
    return ModelBinding(SimpleNamespace(chat=None), "m")


def test_spawn_description_advertises_auto_routing_only_when_active():
    on = SpawnTool.description.fget(SimpleNamespace(
        _workers=lambda: ([], ""), _agents=lambda: [], _active_decision_binding=_binding))
    off = SpawnTool.description.fget(SimpleNamespace(
        _workers=lambda: ([], ""), _agents=lambda: [], _active_decision_binding=lambda: None))
    assert "auto-routing is on" in on and "Pass 'auto' by default for unnamed coding tasks" in on
    assert "Route domain tasks to their owning specialist" in on
    assert "Raven-CodeReviewer" in on and "Raven-CodeTester" in on
    assert "owning domain specialist is leveraged at least once" in on
    assert "auto-routing" not in off


# --- review follow-ups -------------------------------------------------------

import logging as _logging  # noqa: E402

from raven.agent.subagent import dag_tool as dag_mod  # noqa: E402
from raven.agent.subagent import backends as backends_mod  # noqa: E402
from raven.agent.subagent.dag_tool import SubAgentDagTool  # noqa: E402
from raven.context_engine import scent as scent_mod  # noqa: E402
from raven.providers.decision_protocols import DecisionTransportContext  # noqa: E402


def _spawn_desc(active):
    return SpawnTool.description.fget(SimpleNamespace(
        _workers=lambda: ([], ""), _agents=lambda: [SimpleNamespace(name="coder")],
        _active_decision_binding=(_binding if active else (lambda: None))))


def test_spawn_description_roster_has_no_contradiction(monkeypatch):
    monkeypatch.setattr(backends_mod, "format_agent_listing", lambda agents: "coder")
    on, off = _spawn_desc(True), _spawn_desc(False)
    assert "no default" not in on and "Pass 'auto' for unnamed coding tasks" in on
    assert "name the owning specialist for domain tasks" in on
    assert "no default" in off


def test_scrub_redacts_credentials_and_caps_length():
    raw = ("Authorization: Bearer secret-token-123 Cookie: session=abc123; Set-Cookie: sid=zzz9 "
           "x-api-key: k-777 password=hunter2 Bearer tok-456 " + "y" * 400)
    out = dm._scrub(raw)
    for secret in ("secret-token-123", "abc123", "zzz9", "k-777", "hunter2", "tok-456"):
        assert secret not in out
    assert len(out) <= 200


@pytest.mark.asyncio
async def test_litellm_style_exception_status_and_body_logged():
    class E(Exception):
        status_code = 429
        body = "rate limited token=abc999"

    async def chat(*a, **k):
        raise E("x")

    events = []
    sink = logger.add(lambda m: events.append(m.record))
    try:
        await dm.select_skills_with_decision_model(ModelBinding(SimpleNamespace(chat=chat), "m"), "q", [("a", "d")])
    finally:
        logger.remove(sink)
    msg = next(e for e in events if e["extra"].get("event") == "decision_model.fallback")["message"]
    assert "http_status=429" in msg and "http_4xx" in msg and "abc999" not in msg


@pytest.mark.asyncio
async def test_finish_reason_error_preserves_status(monkeypatch):
    async def chat(*a, **k):
        return SimpleNamespace(finish_reason="error", content="boom",
                               call_record=SimpleNamespace(http_status=502, body="bad gateway"), tool_calls=None)

    spans = _capture_spans(monkeypatch)
    await dm.select_skills_with_decision_model(ModelBinding(SimpleNamespace(chat=chat), "m"), "q", [("a", "d")])
    assert spans[0]["decision.http_status"] == 502 and spans[0]["decision.fallback_reason"] == "http_5xx"


def _capture_spans(monkeypatch):
    captured = []

    class _Span:
        def set(self, attrs=None, **kw):
            captured.append(attrs)

    class _Ctx:
        def __enter__(self):
            return _Span()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(dm.trace, "span", lambda *a, **k: _Ctx())
    return captured


class _Pool:
    def __init__(self, handler):
        self.handler = handler

    async def decision_transport(self, binding):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return DecisionTransportContext(client, "http://h", {}, "/v1/systemone", "wm")


def _native_binding(handler):
    cfg = SimpleNamespace(protocol="criteria_map", timeout_seconds=None)
    return ModelBinding(SimpleNamespace(chat=None), "m", pool=_Pool(handler), decision_config=cfg)


@pytest.mark.asyncio
@pytest.mark.parametrize("status,outcome", [(200, "routed"), (400, "fallback")])
async def test_native_systemone_span_http_status(status, outcome, monkeypatch):
    def handler(req):
        if status == 200:
            return httpx.Response(200, json={"answers": {"q1": {"choice": "0", "probabilities": {"0": 0.9}}}})
        return httpx.Response(status, text="bad Bearer abc")

    spans = _capture_spans(monkeypatch)
    got = await dm.select_skills_with_decision_model(_native_binding(handler), "q", [("a", "d")])
    assert spans[0]["decision.http_status"] == status and spans[0]["decision.outcome"] == outcome
    assert (got == ["a"]) == (status == 200)


def _dag(active, pinned=None, chosen="writer"):
    return SimpleNamespace(
        _active_decision_binding=(_binding if active else (lambda: None)),
        _registry=SimpleNamespace(names=lambda: ["coder", "writer", "general"], descriptions=lambda: {}),
        _pinned_node_agent=lambda conv, inst: pinned if inst else None,
    )


@pytest.mark.asyncio
async def test_dag_auto_routing_nodes(monkeypatch):
    calls = []

    async def pick(binding, task, candidates, **k):
        calls.append(task)
        return "writer"

    monkeypatch.setattr("raven.agent.subagent.assignment.select_specialist_with_decision_model", pick)
    resolve = SubAgentDagTool._resolve_auto_subagents
    nodes = [{"id": "a", "prompt_template": "p"}, {"id": "b", "subagent": "auto", "prompt_template": "p"},
             {"id": "c", "subagent": "coder", "prompt_template": "p"},
             {"id": "d", "instance": "h1", "prompt_template": "p"}]
    out = await resolve(_dag(True, pinned="coder"), nodes)
    assert [n["subagent"] for n in out] == ["writer", "writer", "coder", "coder"]
    assert len(calls) == 2  # explicit and instance-pinned nodes skip the decision model
    assert await resolve(_dag(False), nodes) == nodes


@pytest.mark.asyncio
async def test_scent_build_survives_hanging_remote_and_calls_decision(monkeypatch):
    monkeypatch.setattr(router_mod, "SOURCE_TIMEOUT_S", 0.1)
    seen = {}

    async def fake_select(binding, query, entries, **k):
        seen["entries"] = entries
        return [entries[0][0]]

    monkeypatch.setattr(scent_mod, "select_skills_with_decision_model", fake_select)
    r = SkillForgeRouter([_Src("local"), _Src("hub", delay=30)])
    menu = scent_mod.ScentMenu(r, decision_binding=_binding)
    res = await asyncio.wait_for(menu.build("please research competitor pricing and write a report", []), 1.9)
    assert seen["entries"] and all(i.startswith("local/") for i, _ in seen["entries"])
    assert res.skill_ids == ["local/a"]


def test_scrub_quoted_values_with_spaces_and_dict_bodies():
    out = dm._scrub('password="my secret pass" {\'api_key\': \'secret val\'} Cookie: session=abc; token=xyz')
    for s in ("my secret pass", "secret val", "session=abc", "xyz"):
        assert s not in out
    body = dm._body_text({"error": {"api_key": "dict-secret", "password": "p w", "msg": "bad"}})
    assert "dict-secret" not in dm._scrub(body) and "p w" not in body and "bad" in body


def test_exc_body_falls_back_when_response_text_raises():
    class R:
        status_code = 400

        @property
        def text(self):
            raise RuntimeError("unread")

    class E(Exception):
        response = R()
        body = {"token": "t0k"}

    status, body = dm._http_error_details(E())
    assert status == 400 and "t0k" not in body


@pytest.mark.asyncio
async def test_logged_snippet_capped_with_backslashes():
    events = []
    sink = logger.add(lambda m: events.append(m.record))
    try:
        b = ModelBinding(SimpleNamespace(chat=_status_chat(500, "\\" * 600)), "m")
        await dm.select_skills_with_decision_model(b, "q", [("a", "d")])
    finally:
        logger.remove(sink)
    msg = next(e for e in events if e["extra"].get("event") == "decision_model.fallback")["message"]
    assert len(msg.split("body=", 1)[1]) <= 200


@pytest.mark.asyncio
async def test_finish_reason_error_400_downgrades_response_format():
    from raven.providers.decision_protocols import ChatAdapter

    modes = []

    async def chat(messages, response_format=None, tools=None, **k):
        modes.append("schema" if response_format else "tools" if tools else "plain")
        return SimpleNamespace(finish_reason="error", content="x", tool_calls=None,
                               call_record=SimpleNamespace(http_status=400, body="bad"))

    adapter = ChatAdapter()
    req = SimpleNamespace(use_case="skills", query="q", instructions="i", max_choices=1,
                          candidates=(SimpleNamespace(opaque_id="0", description="d"),))
    b = ModelBinding(SimpleNamespace(chat=chat), "m")
    for _ in range(3):
        with pytest.raises(Exception):
            await adapter.decide(b, req, None)
    assert modes == ["schema", "tools", "plain"]


def test_scrub_json_string_bodies():
    for raw, secrets in (
        ('{"error": {"message": "bad password=\\"my secret pass\\""}}', ["my secret pass"]),
        ('{"token": ["secret-a", "secret-b"]}', ["secret-a", "secret-b"]),
        ('{"tokens": ["secret-c"]}', ["secret-c"]),
    ):
        out = dm._scrub(raw)
        assert len(out) <= 200 and not any(x in out for x in secrets), out


def test_scrub_top_level_json_string_and_embedded_json():
    for raw, secrets in (
        (json.dumps('bad password="my secret pass"'), ["my secret pass"]),
        ('upstream error: {"token": ["secret-a", "secret-b"]}', ["secret-a", "secret-b"]),
    ):
        out = dm._scrub(raw)
        assert len(out) <= 200 and not any(x in out for x in secrets), out


def test_scrub_fail_closed_and_clean_messages_intact():
    clean = ('{"error": {"type": "invalid_request_error", '
             '"message": "model ghe-copilot/microsoft-decision-1-1 not supported"}}')
    out = dm._scrub(clean)
    assert "invalid_request_error" in out and "not supported" in out and "[redacted]" not in out
    assert dm._scrub("Upstream denied Authorization: Bearer xyz") == "Upstream denied [redacted]"
    for raw, secret in (
        ('upstream error: {"token": ["a]b", "secret-z"]}', "secret-z"),
        ('upstream error: {"token": ["a]b", "secret-z"]}', "a]b"),
        ('password="foo\\"bar-leak"', "bar-leak"),
        (json.dumps({"error": {"message": 'password="foo\\"bar-leak"'}}), "bar-leak"),
    ):
        o = dm._scrub(raw)
        assert secret not in o and "[redacted]" in o and len(o) <= 200, o
