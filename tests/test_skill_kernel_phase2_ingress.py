"""Phase 2 (PR-2) Unified /skill Ingress Cutover test suite.

Covers the Phase 2 torture corpus across Web/Gateway, RPC, ACP, and TUI contracts:
1-word slugs, 5-token stacking + 6th EXPLICIT_STACK_LIMIT, /path/to/file preservation,
duplicate bare slug -> AMBIGUOUS_SKILL, /new & /help preservation, >8,192-token full body
+ CONTEXT_OVERFLOW against real model window, zero double parsing, ACP advertised == executable,
rollback to legacy zero-import, SkillReadTracker.mark_read, telemetry, SG-P13 prefix invariance,
and warm p95 <= 15 ms.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from raven.agent.tools.skill_gates import SkillReadTracker
from raven.config.schema import Config
from raven.context_engine.factory import build_context_engine
from raven.rpc.methods.command_dispatch import command_dispatch
from raven.rpc.methods.commands import commands_catalog
from raven.rpc.methods.slash_routing import complete_slash, slash_exec
from raven.skills.protocol import InputResolution, SlashCommandSpec
from raven.spine import ChatType, Origin, Source, TurnRequest
from raven_skill_kernel.engine import V2SkillEngine
from raven_skill_kernel.slash import list_skill_commands


@dataclass
class _FakeSkill:
    name: str
    canonical_id: str
    source: str
    description: str
    body: str
    path: Path
    always: bool = False
    trusted: bool = True

    @property
    def slug(self) -> str:
        return self.name

    @property
    def content(self) -> str:
        return self.body


def _make_skill(
    tmp_path: Path,
    name: str,
    *,
    scope: str = "project",
    body: str = "Follow these instructions carefully.",
    description: str = "Test skill",
) -> _FakeSkill:
    skill_dir = tmp_path / scope / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n", encoding="utf-8")
    return _FakeSkill(
        name=name,
        canonical_id=f"{scope}/{name}",
        source=scope,
        description=description,
        body=body,
        path=skill_file,
    )


def _make_registry(skills: list[_FakeSkill]) -> Any:
    by_name = {s.name: s for s in skills}
    by_cid = {s.canonical_id: s for s in skills}

    class _Registry:
        def list_all(self) -> list[_FakeSkill]:
            return list(skills)

        def get(self, key: str) -> _FakeSkill | None:
            return by_cid.get(key) or by_name.get(key)

        def get_body(self, name: str) -> str | None:
            s = self.get(name)
            return s.body if s is not None else None

    return _Registry()


def test_slash_command_spec_and_plugin_manifest():
    spec = SlashCommandSpec(name="caveman", kind="skill", description="terse", scope="local")
    assert spec.name == "caveman"
    assert spec.kind == "skill"
    assert spec.scope == "local"
    assert spec.ambiguous is False
    assert spec.disambiguated_names == ()

    manifest_path = (
        Path(__file__).resolve().parents[1]
        / "plugins-dist"
        / "raven-skill-kernel"
        / "raven_skill_kernel"
        / "raven-plugin.toml"
    )
    text = manifest_path.read_text(encoding="utf-8")
    assert "[[plugin.contributes.slash_commands]]" in text
    assert 'id = "dynamic-skills"' in text
    assert 'provider = "raven_skill_kernel.slash:list_skill_commands"' in text
    assert "priority = 50" in text


def test_torture_corpus_leading_token_stacking_and_errors(tmp_path: Path):
    eng = V2SkillEngine()
    s1 = _make_skill(tmp_path, "caveman", scope="local", description="Terse replies")
    s2 = _make_skill(tmp_path, "ponytail", scope="local", description="Lazy dev")
    s3 = _make_skill(tmp_path, "s3", scope="project")
    s4 = _make_skill(tmp_path, "s4", scope="project")
    s5 = _make_skill(tmp_path, "s5", scope="project")
    s6 = _make_skill(tmp_path, "s6", scope="project")
    dup_a = _make_skill(tmp_path, "deploy", scope="project", description="Project deploy")
    dup_b = _make_skill(tmp_path, "deploy", scope="user", description="User deploy")
    skills = [s1, s2, s3, s4, s5, s6, dup_a, dup_b]
    ctx = {"skills": skills, "explicit_stack_max": 5, "builtin_commands": ("new", "help")}

    # 1-word slug allowed
    r1 = eng.resolve_input("/caveman explain this", "web_gateway", ctx)
    assert r1.action == "transform"
    assert [(ref.scope, ref.slug) for ref in r1.explicit_skills] == [(None, "caveman")]
    assert r1.remainder_text == "explain this"

    # Scoped /local/caveman allowed
    r_local = eng.resolve_input("/local/caveman hello", "acp", ctx)
    assert r_local.action == "transform"
    assert [(ref.scope, ref.slug) for ref in r_local.explicit_skills] == [("local", "caveman")]
    assert r_local.remainder_text == "hello"

    # 5-token stack succeeds
    r5 = eng.resolve_input("/caveman /ponytail /s3 /s4 /s5 do work", "rpc", ctx)
    assert r5.action == "transform"
    assert [ref.slug for ref in r5.explicit_skills] == ["caveman", "ponytail", "s3", "s4", "s5"]
    assert r5.remainder_text == "do work"

    # 6th token triggers EXPLICIT_STACK_LIMIT
    r6 = eng.resolve_input("/caveman /ponytail /s3 /s4 /s5 /s6 do work", "tui", ctx)
    assert r6.action == "error"
    assert r6.error_code == "EXPLICIT_STACK_LIMIT"

    # /path/to/file stays untouched in remainder_text
    r_path = eng.resolve_input("/path/to/file check it", "web_gateway", ctx)
    assert r_path.action == "continue"
    assert r_path.explicit_skills == ()
    assert r_path.remainder_text == "/path/to/file check it"

    # Mid-sentence /caveman is NEVER scanned as explicit ingress
    r_mid = eng.resolve_input("please check /caveman and /etc/hosts", "web_gateway", ctx)
    assert r_mid.action == "continue"
    assert r_mid.explicit_skills == ()
    assert r_mid.remainder_text == "please check /caveman and /etc/hosts"

    # Duplicate bare slug -> AMBIGUOUS_SKILL with disambiguation_choices
    r_dup = eng.resolve_input("/deploy prod", "rpc", ctx)
    assert r_dup.action == "error"
    assert r_dup.error_code == "AMBIGUOUS_SKILL"
    assert set(r_dup.disambiguation_choices) == {"project/deploy", "user/deploy"}

    # Qualified duplicate succeeds
    r_qual = eng.resolve_input("/project/deploy prod", "rpc", ctx)
    assert r_qual.action == "transform"
    assert [(ref.scope, ref.slug) for ref in r_qual.explicit_skills] == [("project", "deploy")]
    assert r_qual.remainder_text == "prod"

    # Built-ins /new and /help never shadowed
    for builtin in ("/new", "/help", "/new something"):
        rb = eng.resolve_input(builtin, "web_gateway", ctx)
        assert rb.action == "continue"
        assert rb.explicit_skills == ()
        assert rb.remainder_text == builtin


def test_large_explicit_body_bypasses_8192_demotion_and_enforces_context_overflow(tmp_path: Path):
    eng = V2SkillEngine()
    # ~10,000 tokens (~40,000 chars) > 8,192
    huge_body = "word " * 10000
    huge = _make_skill(tmp_path, "bigskill", scope="project", body=huge_body)
    res = eng.resolve_input("/bigskill run", "web_gateway", {"skills": [huge]})
    assert res.action == "transform"

    # Fits real model window (128k - 4k = 124k) -> full_body, NOT demoted at 8192
    plan_ctx_ok = SimpleNamespace(
        session_key="s1",
        turn_index=0,
        current_message="run",
        workspace=tmp_path,
        router=None,
        skills=[huge],
        catalog_fingerprint=None,
        system_full_ids=frozenset(),
        resident_keys=frozenset(),
        resident_names=frozenset(),
        touched_paths=(),
        records=(),
        context_window_tokens=128000,
        reserved_output_tokens=4096,
    )
    plan = eng.plan_turn_fast(res, plan_ctx_ok, read_only=False)
    assert len(plan.deltas) == 1
    assert plan.deltas[0].mode == "full_body"
    assert plan.deltas[0].injection_source == "explicit_slash"
    assert huge_body[:200] in plan.deltas[0].rendered_text
    assert plan.deltas[0].token_cost > 8192

    # Exceeds real model window (4096 - 1024 = 3072) -> typed CONTEXT_OVERFLOW
    plan_ctx_small = SimpleNamespace(**{**plan_ctx_ok.__dict__, "context_window_tokens": 4096, "reserved_output_tokens": 1024})
    plan_small = eng.plan_turn_fast(res, plan_ctx_small, read_only=False)
    assert any(w.startswith("CONTEXT_OVERFLOW:") for w in plan_small.warnings)
    assert len(plan_small.deltas) == 1
    assert plan_small.deltas[0].mode == "overflow_warning"
    assert "CONTEXT_OVERFLOW" in plan_small.deltas[0].rendered_text


def test_dynamic_slash_commands_and_acp_advertised_equals_executable(tmp_path: Path):
    s1 = _make_skill(tmp_path, "caveman", scope="local", description="Terse")
    s2 = _make_skill(tmp_path, "deploy", scope="project", description="Proj deploy")
    s3 = _make_skill(tmp_path, "deploy", scope="user", description="User deploy")
    specs = list_skill_commands({"metas": [s1, s2, s3]})
    by_name = {s.name: s for s in specs}

    assert "caveman" in by_name
    assert by_name["caveman"].ambiguous is False
    assert "deploy" in by_name
    assert by_name["deploy"].ambiguous is True
    assert set(by_name["deploy"].disambiguated_names) == {"project/deploy", "user/deploy"}
    assert "project/deploy" in by_name
    assert "user/deploy" in by_name

    # Every non-ambiguous advertised command is executable by resolve_input
    eng = V2SkillEngine()
    ctx = {"skills": [s1, s2, s3], "explicit_stack_max": 5}
    for spec in specs:
        res = eng.resolve_input(f"/{spec.name} do task", "acp", ctx)
        if spec.ambiguous:
            assert res.action == "error"
            assert res.error_code == "AMBIGUOUS_SKILL"
        else:
            assert res.action == "transform"
            assert len(res.explicit_skills) == 1


@pytest.mark.asyncio
async def test_rpc_cutover_v2_no_raw_body_pasting_and_catalog_wired(tmp_path: Path):
    eng = V2SkillEngine()
    huge_body = "instruction " * 9000
    s1 = _make_skill(tmp_path, "bigskill", scope="project", body=huge_body, description="Huge skill")
    reg = _make_registry([s1])
    fake_loop = SimpleNamespace(
        _skill_engine_mode="v2",
        _skill_forge_config=SimpleNamespace(budgets=SimpleNamespace(explicit_stack_max=5)),
        context_engine=SimpleNamespace(skill_engine=eng),
        context=SimpleNamespace(skills=SimpleNamespace(registry=reg)),
    )
    factory = lambda: fake_loop

    # command.dispatch returns type='send' with slash command (no raw body pasting)
    d = await command_dispatch({"name": "bigskill", "arg": "go"}, agent_loop_factory=factory)
    assert d["type"] == "send"
    assert d["message"] == "/bigskill go"
    assert huge_body[:50] not in d["message"]

    # slash.exec returns action='send' with slash command
    se = await slash_exec({"command": "bigskill go"}, agent_loop_factory=factory)
    assert se["action"] == "send"
    assert se["message"] == "/bigskill go"

    # complete.slash returns dynamic V2 skill items
    cs = await complete_slash({"prefix": "big"}, agent_loop_factory=factory)
    assert any(item["name"] == "/bigskill" for item in cs["items"])

    # commands.catalog exposes skill_commands and skill_engine_mode == 'v2'
    cat = await commands_catalog({}, agent_loop_factory=factory)
    assert cat.get("skill_engine_mode") == "v2"
    assert any(c["name"] == "bigskill" for c in cat.get("skill_commands", []))


@pytest.mark.asyncio
async def test_zero_double_parsing_tracker_telemetry_and_sg_p13_prefix_invariance(tmp_path: Path, monkeypatch):
    from raven.agent.loop.organ_glue import OrganGlueMixin
    from raven.tracing import trace as _trace

    eng = V2SkillEngine()
    s1 = _make_skill(tmp_path, "caveman", scope="local", body="Be ultra terse.")

    resolve_calls = 0
    orig_resolve = eng.resolve_input

    def counting_resolve(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(eng, "resolve_input", counting_resolve)

    # Pre-resolve once (e.g. from ACP or Gateway)
    pre_res = eng.resolve_input("/caveman explain", "acp", {"skills": [s1]})
    assert resolve_calls == 1

    # Simulate OrganGlue applying explicit skills with pre-resolved InputResolution
    spans_recorded: list[tuple[str, dict[str, Any]]] = []

    class _CapSpan:
        def __init__(self, name, attrs):
            self.name = name
            self.attrs = attrs

        def __enter__(self):
            spans_recorded.append((self.name, dict(self.attrs or {})))
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(_trace, "span", lambda name, attrs=None, **kw: _CapSpan(name, attrs))

    tracker = SkillReadTracker()

    class _Harness(OrganGlueMixin):
        def __init__(self):
            self._skill_engine_mode = "v2"
            self._skill_read_tracker = tracker
            self.context_engine = SimpleNamespace(skill_engine=eng)
            self.workspace = tmp_path
            self._last_token_budget = SimpleNamespace(context_window=128000, reserved_output=4096)

        def _get_session_skill_router(self, session_key, **kw):
            return SimpleNamespace(snapshot=SimpleNamespace(skills=(s1,), system_full_ids=frozenset()))

    harness = _Harness()
    system_msg = {"role": "system", "content": "STATIC_SYSTEM_PROMPT_PREFIX"}
    user_msg = {"role": "user", "content": "explain"}
    messages = [system_msg, user_msg]

    await harness._apply_turn_skill_routing(
        "acp:s1",
        "explain",
        messages,
        input_resolution=pre_res,
    )

    # Zero double parsing: resolve_input was NOT called again
    assert resolve_calls == 1

    # SG-P13: system prompt prefix is byte-identical; delta appended to user message tail
    assert messages[0]["content"] == "STATIC_SYSTEM_PROMPT_PREFIX"
    assert '<raven-skill-context source="explicit_slash">' in messages[-1]["content"]
    assert "Be ultra terse." in messages[-1]["content"]

    # SG-P3: SkillReadTracker.mark_read recorded resident skill
    assert "caveman" in tracker.read_skills(session_key="acp:s1")
    assert any(cid == "local/caveman" for cid, _ in tracker.resident_keys(session_key="acp:s1"))

    # SG-P11: OTel telemetry emitted with skill.name, skill.path, injection_source
    assert len(spans_recorded) == 1
    span_name, span_attrs = spans_recorded[0]
    assert span_name == "skill.read"
    assert span_attrs["skill.name"] == "caveman"
    assert span_attrs["skill.path"]
    assert span_attrs["skill.injection_source"] == "explicit_slash"


def test_factory_attaches_skill_engine_for_v2_and_legacy_zero_import(tmp_path: Path):
    from raven.agent.context import ContextBuilder
    from raven.config.raven import ContextConfig, SkillForgeConfig
    from raven.plugins import PluginRegistry
    from raven.plugins.discover import DiscoveredPlugin, ManifestOrigin
    from raven.plugins.manifest import PluginManifest

    manifest_path = (
        Path(__file__).resolve().parents[1]
        / "plugins-dist"
        / "raven-skill-kernel"
        / "raven_skill_kernel"
        / "raven-plugin.toml"
    )
    reg = PluginRegistry()
    reg.activate(
        [DiscoveredPlugin(PluginManifest.from_toml_path(manifest_path), ManifestOrigin.USER, None)],
        skill_engine="v2",
    )

    builder = ContextBuilder(tmp_path)
    provider = MagicMock()
    # v2 attaches V2SkillEngine
    engine_v2 = build_context_engine(
        workspace=tmp_path,
        config=ContextConfig(),
        builder=builder,
        provider=provider,
        model="gpt-4o",
        context_window_tokens=128000,
        get_tool_definitions=lambda: [],
        skill_forge_config=SkillForgeConfig(engine="v2"),
        plugin_registry=reg,
    )
    assert getattr(engine_v2, "skill_engine", None) is not None

    # Rollback to legacy: zero raven_skill_kernel imports in fresh subprocess
    code = (
        "import sys; "
        "from pathlib import Path; "
        "from unittest.mock import MagicMock; "
        "from raven.agent.context import ContextBuilder; "
        "from raven.config.raven import ContextConfig, SkillForgeConfig; "
        "from raven.config.schema import Config; "
        "from raven.context_engine.factory import build_context_engine; "
        "cfg = Config(); "
        "assert cfg.skill_forge.engine == 'legacy'; "
        "eng = build_context_engine(workspace=Path('.'), config=ContextConfig(), builder=ContextBuilder(Path('.')), "
        "provider=MagicMock(), model='gpt-4o', context_window_tokens=128000, get_tool_definitions=lambda: [], "
        "skill_forge_config=SkillForgeConfig(engine='legacy')); "
        "assert getattr(eng, 'skill_engine', None) is None; "
        "assert not any(k.startswith('raven_skill_kernel') for k in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_handled_resolution_does_not_crash_any_ingress(tmp_path: Path):
    handled = InputResolution(
        action="handled", surface="rpc", original_text="/new", remainder_text="", handled_response="done",
    )

    class _Eng:
        def resolve_input(self, *_a, **_k):
            return handled

        def list_slash_commands(self, _ctx):
            return ()

    fake_loop = SimpleNamespace(
        _skill_engine_mode="v2",
        _skill_forge_config=SimpleNamespace(budgets=SimpleNamespace(explicit_stack_max=5)),
        context_engine=SimpleNamespace(skill_engine=_Eng()),
        context=SimpleNamespace(skills=SimpleNamespace(registry=_make_registry([]))),
    )
    factory = lambda: fake_loop

    assert (await command_dispatch({"name": "new"}, agent_loop_factory=factory))["output"] == "done"
    assert (await slash_exec({"command": "new"}, agent_loop_factory=factory))["output"] == "done"


@pytest.mark.asyncio
async def test_turn_send_accepts_pre_resolved_skill_resolution(tmp_path: Path):
    from raven.rpc.methods.turn import turn_send

    resolution = InputResolution(action="continue", surface="acp", original_text="hi", remainder_text="hi")

    submitted: list = []

    class _Scheduler:
        def submit(self, req):
            submitted.append(req)
            return SimpleNamespace()

        def has_running(self):
            return False

    result = await turn_send(
        {"session_key": "acp:s1", "content": "hi", "_skill_input_resolution": resolution},
        scheduler=_Scheduler(),
    )
    assert result["accepted"] is True
    assert submitted[0].skill_input_resolution is resolution


def test_skill_forge_config_is_stored_on_agent_loop():
    import inspect

    from raven.agent.loop.main import AgentLoop

    src = inspect.getsource(AgentLoop.__init__)
    assert "self._skill_forge_config = skill_forge_config" in src


def test_v2_explicit_skill_fails_closed_when_engine_missing(tmp_path: Path):
    from raven.agent.loop.turn_path import resolve_v2_slash_input

    with pytest.raises(RuntimeError, match="skill_engine"):
        resolve_v2_slash_input(
            "/caveman hi",
            surface="web_gateway",
            skill_engine=None,
            skills=(),
            explicit_stack_max=5,
        )


def test_v2_explicit_skills_still_route_when_router_disabled(tmp_path: Path):
    from raven.agent.loop.organ_glue import OrganGlueMixin

    eng = V2SkillEngine()
    s1 = _make_skill(tmp_path, "caveman", scope="local", body="Be ultra terse.")
    pre_res = eng.resolve_input("/caveman explain", "acp", {"skills": [s1]})
    tracker = SkillReadTracker()

    class _Harness(OrganGlueMixin):
        _skill_engine_mode = "v2"
        _skill_read_tracker = tracker
        workspace = tmp_path
        _last_token_budget = SimpleNamespace(context_window=128000, reserved_output=4096)
        context = SimpleNamespace(skills=SimpleNamespace(registry=_make_registry([s1])))

        def __init__(self):
            self.context_engine = SimpleNamespace(skill_engine=eng)

        def _get_session_skill_router(self, session_key, **kw):
            return None

        def _append_to_user_message_tail(self, messages, block):
            messages[-1]["content"] += "\n" + block

    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "explain"}]
    asyncio.run(_Harness()._apply_turn_skill_routing("acp:s1", "explain", messages, input_resolution=pre_res))
    assert '<raven-skill-context source="explicit_slash">' in messages[-1]["content"]
    assert "Be ultra terse." in messages[-1]["content"]


def test_skill_read_span_not_emitted_for_overflow_warning(tmp_path: Path, monkeypatch):
    from raven.agent.loop.organ_glue import OrganGlueMixin
    from raven.tracing import trace as _trace

    spans: list[str] = []

    class _CapSpan:
        def __init__(self, name):
            spans.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(_trace, "span", lambda name, attrs=None, **kw: _CapSpan(name))
    overflow_delta = SimpleNamespace(
        skill_id="local/big", mode="overflow_warning", rendered_text="CONTEXT_OVERFLOW",
        content_hash="h", token_cost=0, base_dir=None, injection_source="explicit_slash",
    )
    plan = SimpleNamespace(deltas=[overflow_delta])

    class _Eng:
        def plan_turn_fast(self, *_a, **_k):
            return plan

    class _Harness(OrganGlueMixin):
        _skill_read_tracker = None
        workspace = tmp_path
        _last_token_budget = None

        def __init__(self):
            self.context_engine = SimpleNamespace(skill_engine=_Eng())

    router = SimpleNamespace(snapshot=SimpleNamespace(skills=(), system_full_ids=frozenset()))
    asyncio.run(
        _Harness()._apply_v2_explicit_skills(
            skill_engine=_Eng(), router=router, session_key="s", current_message="x",
            messages=[{"role": "user", "content": "x"}], input_resolution=SimpleNamespace(explicit_skills=()),
        )
    )
    assert "skill.read" not in spans


def test_overflow_preflight_counts_existing_message_tokens(tmp_path: Path):
    eng = V2SkillEngine()
    body = "word " * 2000  # ~2,000 tokens
    skill = _make_skill(tmp_path, "medium", scope="project", body=body)
    res = eng.resolve_input("/medium run", "web_gateway", {"skills": [skill]})
    plan_ctx = SimpleNamespace(
        session_key="s", turn_index=0, current_message="run", workspace=tmp_path, router=None,
        skills=[skill], catalog_fingerprint=None, system_full_ids=frozenset(), resident_keys=frozenset(),
        resident_names=frozenset(), touched_paths=(), records=(),
        context_window_tokens=4096, reserved_output_tokens=0, existing_message_tokens=3500,
    )
    plan = eng.plan_turn_fast(res, plan_ctx, read_only=False)
    assert plan.deltas[0].mode == "overflow_warning"


def test_commands_catalog_emits_engine_mode_when_no_skills(tmp_path: Path):
    fake_loop = SimpleNamespace(
        _skill_engine_mode="v2",
        _skill_forge_config=SimpleNamespace(budgets=SimpleNamespace(explicit_stack_max=5)),
        context_engine=SimpleNamespace(skill_engine=V2SkillEngine()),
        context=SimpleNamespace(skills=SimpleNamespace(registry=_make_registry([]))),
    )
    cat = asyncio.run(commands_catalog({}, agent_loop_factory=lambda: fake_loop))
    assert cat.get("skill_engine_mode") == "v2"


def test_rpc_response_models_accept_v2_fields():
    from raven.rpc.models import CommandDispatchResult, CommandsCatalogResponse, SlashExecResult

    SlashExecResult(output="x", action="send", message="/a", error_code="AMBIGUOUS_SKILL",
                    disambiguation_choices=["project/a", "user/a"],
                    skill_input_resolution={"action": "transform"})
    CommandDispatchResult(type="exec", output="x", error_code="X", disambiguation_choices=[], notice="",
                          skill_input_resolution={"action": "transform"})
    assert "skill_commands" in CommandsCatalogResponse.model_fields
    assert "skill_engine_mode" in CommandsCatalogResponse.model_fields


def test_openrpc_schema_sync_for_v2_slash_models():
    import json

    from raven.rpc.models import CommandDispatchResult, CommandsCatalogResponse, SlashExecResult

    schema_path = Path(__file__).resolve().parents[1] / "rpc-schema" / "openrpc.json"
    doc = json.loads(schema_path.read_text(encoding="utf-8"))
    methods = {m["name"]: m for m in doc["methods"]}

    catalog_props = set(doc["components"]["schemas"]["CommandsCatalogResponse"]["properties"])
    for field in ("skill_commands", "skill_engine_mode"):
        assert field in CommandsCatalogResponse.model_fields
        assert field in catalog_props

    slash_exec_props = set(methods["slash.exec"]["result"]["schema"]["properties"])
    for field in ("action", "message", "error_code", "disambiguation_choices", "skill_input_resolution"):
        assert field in SlashExecResult.model_fields
        assert field in slash_exec_props

    cmd_dispatch_props = set(methods["command.dispatch"]["result"]["schema"]["properties"])
    for field in ("notice", "error_code", "disambiguation_choices", "skill_input_resolution"):
        assert field in CommandDispatchResult.model_fields
        assert field in cmd_dispatch_props


def test_v2_leading_token_scope_qualified_stacking_keeps_remainder(tmp_path: Path):
    eng = V2SkillEngine()
    foo = _make_skill(tmp_path, "foo", scope="project")
    bar = _make_skill(tmp_path, "bar", scope="project")
    res = eng.resolve_input("/project/foo /bar run task", "tui", {"skills": [foo, bar], "explicit_stack_max": 5})
    assert [(r.scope, r.slug) for r in res.explicit_skills] == [("project", "foo"), (None, "bar")]
    assert res.remainder_text == "run task"


def test_overflow_preflight_runs_from_the_loops_real_context_window(tmp_path: Path):
    from raven.agent.loop.organ_glue import OrganGlueMixin

    eng = V2SkillEngine()
    body = "word " * 6000  # ~6,000 tokens, larger than the 4,096 window
    skill = _make_skill(tmp_path, "huge", scope="project", body=body)
    res = eng.resolve_input("/huge run", "web_gateway", {"skills": [skill]})
    deltas_seen: list[str] = []

    class _Harness(OrganGlueMixin):
        _skill_engine_mode = "v2"
        _skill_read_tracker = None
        workspace = tmp_path
        context = SimpleNamespace(skills=SimpleNamespace(registry=_make_registry([skill])))

        def __init__(self):
            self.context_engine = SimpleNamespace(skill_engine=eng)

        @property
        def context_window_tokens(self) -> int:
            return 4096

        def _get_session_skill_router(self, session_key, **kw):
            return None

        def _append_to_user_message_tail(self, messages, block):
            deltas_seen.append(block)

    asyncio.run(
        _Harness()._apply_turn_skill_routing(
            "web:s1", "run", [{"role": "user", "content": "run"}], input_resolution=res,
        )
    )
    assert deltas_seen, "explicit skill produced no delta"
    assert "CONTEXT_OVERFLOW" in deltas_seen[0]


def test_explicit_turn_runs_passive_routing_on_remainder_without_duplicating_explicit_skill(tmp_path: Path):
    from raven.agent.loop.organ_glue import OrganGlueMixin
    from raven.agent.skills.router import SkillRouter, build_session_snapshot

    eng = V2SkillEngine()
    explicit_s = _make_skill(tmp_path, "caveman", scope="local", body="Be ultra terse.")
    passive_s = _make_skill(
        tmp_path,
        "postgres-tuning",
        scope="local",
        body="Analyze slow PostgreSQL queries with EXPLAIN ANALYZE.",
    )
    res = eng.resolve_input(
        "/caveman optimize slow postgres-tuning query",
        "web_gateway",
        {"skills": [explicit_s, passive_s]},
    )
    snap = build_session_snapshot(
        (explicit_s, passive_s),
        session_key="web:s1",
    )
    router = SkillRouter(snap)

    class _Harness(OrganGlueMixin):
        _skill_engine_mode = "v2"
        _skill_read_tracker = None
        workspace = tmp_path
        context = SimpleNamespace(skills=SimpleNamespace(registry=_make_registry([explicit_s, passive_s])))

        def __init__(self):
            self.context_engine = SimpleNamespace(skill_engine=eng)

        def _get_session_skill_router(self, *_a, **_k):
            return router

    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": res.remainder_text}]
    asyncio.run(
        _Harness()._apply_turn_skill_routing(
            "web:s1",
            res.remainder_text,
            messages,
            input_resolution=res,
        )
    )
    tail = messages[-1]["content"]
    assert '<raven-skill-context source="explicit_slash">' in tail
    assert "Be ultra terse." in tail
    assert tail.count("local/caveman") == 1
    assert "postgres-tuning" in tail


@pytest.mark.asyncio
async def test_turn_send_with_wire_resolution_is_not_reparsed_by_turn_path(tmp_path: Path, monkeypatch):
    from raven.rpc.methods.turn import turn_send
    from raven.skills.protocol import resolution_to_wire

    eng = V2SkillEngine()
    s1 = _make_skill(tmp_path, "caveman", scope="local", body="Be terse.")
    resolve_calls = 0
    orig_resolve = eng.resolve_input

    def counting_resolve(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(eng, "resolve_input", counting_resolve)
    pre = eng.resolve_input("/caveman explain", "tui", {"skills": [s1]})
    assert resolve_calls == 1

    submitted: list = []

    class _Scheduler:
        def submit(self, req):
            submitted.append(req)
            return SimpleNamespace()

        def has_running(self):
            return False

    await turn_send(
        {"session_key": "tui:s1", "content": "explain", "_skill_input_resolution": resolution_to_wire(pre)},
        scheduler=_Scheduler(),
    )
    req = submitted[0]
    assert isinstance(req.skill_input_resolution, InputResolution)
    assert req.skill_input_resolution.action == "transform"
    assert [r.slug for r in req.skill_input_resolution.explicit_skills] == ["caveman"]

    from datetime import datetime as _dt
    from raven.agent.loop.turn_path import TurnPathMixin

    class _StopAfterIngress(Exception):
        pass

    class _Session:
        key = "tui:s1"
        pending_clarification = None

    class _Sessions:
        def get_or_create(self, _k):
            return _Session()

        def peek(self, _k):
            return None

    class _Mem:
        owns_compaction = False

    class _Consolidator:
        async def maybe_consolidate_by_tokens(self, _s):
            raise _StopAfterIngress()

    class _Loop(TurnPathMixin):
        _skill_engine_mode = "v2"
        _skill_forge_config = SimpleNamespace(budgets=SimpleNamespace(explicit_stack_max=5))
        hooks = ()
        personalization_enabled = False
        _discard_skill_tracker = staticmethod(lambda key: None)
        sessions = _Sessions()
        memory_consolidator = _Consolidator()
        harness = SimpleNamespace(memory=_Mem())

        def __init__(self):
            self.context_engine = SimpleNamespace(skill_engine=eng)

        def _now_fn(self):
            return _dt.now()

        def _turn_participants(self):
            return ()

        def _get_session_skill_router(self, _k):
            return SimpleNamespace(snapshot=SimpleNamespace(skills=(s1,)))

    resolve_calls = 0
    with pytest.raises(_StopAfterIngress):
        await _Loop()._process_message(req, session_key="tui:s1")
    assert resolve_calls == 0


@pytest.mark.asyncio
async def test_acp_send_bound_turn_serializes_wire_resolution_as_json(tmp_path: Path):
    import json

    from raven.acp.methods import AcpMethods, AcpSession

    eng = V2SkillEngine()
    s1 = _make_skill(tmp_path, "caveman", scope="local", body="Be terse.")
    res = eng.resolve_input("/local/caveman explain", "acp", {"skills": [s1]})

    captured: list[tuple[str, dict]] = []

    class _StubAcp(AcpMethods):
        def __init__(self):
            self._channel = "acp"

        async def _call(self, method: str, params: dict):
            captured.append((method, params))
            return {"turn_id": "t1", "accepted": True}

    session = AcpSession(session_id="s1", session_key="acp:s1", cwd=str(tmp_path))
    await _StubAcp()._send_bound_turn(session, "explain", [], None, input_resolution=res)

    assert len(captured) == 1
    method, payload = captured[0]
    assert method == "turn.send"
    assert isinstance(payload["_skill_input_resolution"], dict)
    assert json.loads(json.dumps(payload)) == payload
    assert payload["_skill_input_resolution"]["explicit_skills"][0]["slug"] == "caveman"


def test_resolution_wire_round_trip_is_json_serializable(tmp_path: Path):
    import json

    from raven.skills.protocol import resolution_from_wire, resolution_to_wire

    eng = V2SkillEngine()
    s1 = _make_skill(tmp_path, "caveman", scope="local", body="Be terse.")
    res = eng.resolve_input("/local/caveman explain", "acp", {"skills": [s1]})
    wire = resolution_to_wire(res)
    assert json.loads(json.dumps(wire)) == wire
    assert resolution_from_wire(wire) == res


@pytest.mark.asyncio
async def test_slash_exec_transform_returns_resolution_payload(tmp_path: Path):
    s1 = _make_skill(tmp_path, "caveman", scope="local", body="Be terse.")
    eng = V2SkillEngine()
    fake_loop = SimpleNamespace(
        _skill_engine_mode="v2",
        _skill_forge_config=SimpleNamespace(budgets=SimpleNamespace(explicit_stack_max=5)),
        context_engine=SimpleNamespace(skill_engine=eng),
        context=SimpleNamespace(skills=SimpleNamespace(registry=_make_registry([s1]))),
    )
    se = await slash_exec({"command": "caveman go"}, agent_loop_factory=lambda: fake_loop)
    assert se["action"] == "send"
    assert se["skill_input_resolution"]["action"] == "transform"
    assert se["skill_input_resolution"]["explicit_skills"][0]["slug"] == "caveman"


def test_warm_p95_latency_under_15ms(tmp_path: Path):
    eng = V2SkillEngine()
    skills = [_make_skill(tmp_path, f"skill{i}", scope="project", body=f"Body for skill {i}") for i in range(40)]
    ctx = {"skills": skills, "explicit_stack_max": 5}
    plan_ctx = SimpleNamespace(
        session_key="perf",
        turn_index=0,
        current_message="run fast",
        workspace=tmp_path,
        router=None,
        skills=skills,
        catalog_fingerprint=None,
        system_full_ids=frozenset(),
        resident_keys=frozenset(),
        resident_names=frozenset(),
        touched_paths=(),
        records=(),
        context_window_tokens=128000,
        reserved_output_tokens=4096,
    )

    # Warmup
    for _ in range(5):
        res = eng.resolve_input("/skill0 /skill1 run fast", "web_gateway", ctx)
        eng.plan_turn_fast(res, plan_ctx, read_only=False)

    samples_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        res = eng.resolve_input("/skill0 /skill1 run fast", "web_gateway", ctx)
        plan = eng.plan_turn_fast(res, plan_ctx, read_only=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert len(plan.deltas) == 2
        samples_ms.append(elapsed_ms)

    samples_ms.sort()
    p95 = samples_ms[int(len(samples_ms) * 0.95)]
    assert p95 <= 15.0, f"warm p95 was {p95:.2f} ms (> 15 ms)"


@pytest.mark.asyncio
async def test_overflow_rejected_explicit_skill_not_reinjected_by_passive_routing(tmp_path: Path):
    from raven.agent.loop.organ_glue import OrganGlueMixin
    from raven.agent.skills.router import SkillRouter, build_session_snapshot

    big_body = "OVERFLOW_SENTINEL " + ("word " * 1200)
    s_big = _make_skill(
        tmp_path,
        "big-guide",
        scope="project",
        body=big_body,
        description="postgres migration guide",
    )
    s_big.triggers = ("postgres migration",)
    eng = V2SkillEngine()
    router = SkillRouter(build_session_snapshot([s_big], session_key="tui:ovf"))
    indexed = router.snapshot.skills[0]
    tracker = SkillReadTracker()

    class _Harness(OrganGlueMixin):
        def __init__(self):
            self._skill_engine_mode = "v2"
            self._skill_read_tracker = tracker
            self.context_engine = SimpleNamespace(skill_engine=eng)
            self.workspace = tmp_path
            self.context_window_tokens = 100

        def _get_session_skill_router(self, session_key, **kw):
            return router

    res = eng.resolve_input("/big-guide run postgres migration now", "tui", {"skills": [indexed]})
    messages = [{"role": "user", "content": res.remainder_text}]
    await _Harness()._apply_turn_skill_routing("tui:ovf", res.remainder_text, messages, input_resolution=res)

    content = messages[-1]["content"]
    assert "CONTEXT_OVERFLOW" in content
    assert "OVERFLOW_SENTINEL" not in content
    assert '<raven-skill-context source="harness">' not in content


@pytest.mark.asyncio
async def test_already_resident_explicit_skill_not_reinjected_by_passive_routing(tmp_path: Path):
    from raven.agent.loop.organ_glue import OrganGlueMixin
    from raven.agent.skills.router import SkillRouter, build_session_snapshot

    s1 = _make_skill(
        tmp_path,
        "pg-guide",
        scope="project",
        body="PG_GUIDE_BODY",
        description="postgres migration guide",
    )
    s1.triggers = ("postgres migration",)
    eng = V2SkillEngine()
    router = SkillRouter(build_session_snapshot([s1], session_key="tui:res"))
    indexed = router.snapshot.skills[0]
    tracker = SkillReadTracker()
    tracker.mark_read(
        indexed.name,
        session_key="tui:res",
        canonical_id=indexed.canonical_id,
        content_digest=indexed.content_digest,
        resident_in_context=True,
        delivered_in_session=True,
    )

    class _Harness(OrganGlueMixin):
        def __init__(self):
            self._skill_engine_mode = "v2"
            self._skill_read_tracker = tracker
            self.context_engine = SimpleNamespace(skill_engine=eng)
            self.workspace = tmp_path
            self.context_window_tokens = 128000

        def _get_session_skill_router(self, session_key, **kw):
            return router

    res = eng.resolve_input("/pg-guide run postgres migration now", "tui", {"skills": [indexed]})
    messages = [{"role": "user", "content": res.remainder_text}]
    await _Harness()._apply_turn_skill_routing("tui:res", res.remainder_text, messages, input_resolution=res)

    content = messages[-1]["content"]
    assert "PG_GUIDE_BODY" not in content
    assert '<raven-skill-context source="harness">' not in content


def test_unattributed_skill_context_replacement_preserves_explicit_slash_block():
    from raven.agent.loop.organ_glue import OrganGlueMixin

    explicit_block = '<raven-skill-context source="explicit_slash">\nEXPLICIT_KEEP\n</raven-skill-context>'
    unattr_old = "<raven-skill-context>\nOLD_UNATTR\n</raven-skill-context>"
    unattr_new = "<raven-skill-context>\nNEW_UNATTR\n</raven-skill-context>"
    messages = [{"role": "user", "content": "hello"}]

    OrganGlueMixin._append_to_user_message_tail(messages, explicit_block)
    OrganGlueMixin._append_to_user_message_tail(messages, unattr_old)
    OrganGlueMixin._append_to_user_message_tail(messages, unattr_new)

    content = messages[-1]["content"]
    assert explicit_block in content
    assert unattr_new in content
    assert "OLD_UNATTR" not in content
