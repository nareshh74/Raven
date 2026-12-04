"""Phase 0c startup, recovery, and legacy pass-through contracts."""

import json
import subprocess
import sys
from typing import get_args

import pytest

from raven.agent.hook.composite import CompositeHook
from raven.agent.subagent.dag_graph import DagNodeSpec
from raven.agent.subagent.dag_tool import SubAgentDagTool
from raven.agent.subagent.prompt_errors import DagValidationError
from raven.config.loader import EXTENSION_KEYS
from raven.config.raven import ContextConfig, SkillForgeConfig, load_raven_config
from raven.config.self_surface import validation_error
from raven.context_engine.factory import build_context_engine
from raven.contracts.loop_hooks import AgentHook, AgentSpawnHookContext, SpawnHookDecision
from raven.plugins import PluginContext, PluginNegotiationError, PluginRegistry, ServiceLocator
from raven.plugins.discover import DiscoveredPlugin, ManifestOrigin
from raven.plugins.manifest import PluginManifest
from raven.skills.protocol import (
    SKILL_ENGINE_API_VERSION,
    LegacySkillEngine,
    RecoveryClass,
    SkillActivation,
    SpawnSkillRequest,
    SurfaceName,
    recover_activation,
    resolve_input,
)


def make_engine(ctx):
    assert isinstance(ctx, PluginContext)
    return LegacySkillEngine()


def slash_provider(ctx):
    return ctx


def registry_with_manifest(version=1, header=1):
    manifest = PluginManifest.from_toml_str(f"""
[plugin]
id = "test-skill-kernel"
version = "1"
skill_engine_api_version = {header}
[[plugin.contributes.skill_engines]]
id = "v2"
entrypoint = "{__name__}:make_engine"
api_version = {version}
[[plugin.contributes.slash_commands]]
id = "dynamic-skills"
provider = "{__name__}:slash_provider"
priority = 50
""")
    registry = PluginRegistry()
    registry.activate([DiscoveredPlugin(manifest, ManifestOrigin.USER, None)], skill_engine="v2")
    return registry, manifest


def test_legacy_import_isolation(tmp_path):
    plugin_dir = tmp_path / "raven-skill-kernel"
    plugin_dir.mkdir()
    (plugin_dir / "raven_skill_kernel.py").write_text(
        'raise AssertionError("legacy imported V2")\n', encoding="utf-8",
    )
    (plugin_dir / "raven-plugin.toml").write_text("""
[plugin]
id = "raven-skill-kernel"
version = "1"
skill_engine_api_version = 1
[[plugin.contributes.skill_engines]]
id = "v2"
entrypoint = "raven_skill_kernel:create"
api_version = 1
""", encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", """
import sys
from pathlib import Path
from raven.config.raven import RavenConfig
from raven.context_engine.factory import build_context_engine
from raven.plugins.bootstrap import assemble_plugin_registry
from raven.plugins.discover import PluginDiscovery
config = RavenConfig.model_validate_json('{"skillForge":{"engine":"legacy"}}')
assert [item.manifest.id for item in PluginDiscovery(extra_dirs=(Path(sys.argv[1]),)).discover()] == ['raven-skill-kernel']
registry = assemble_plugin_registry(
    entry_points_group=None, extra_dirs=(Path(sys.argv[1]),), skill_engine=config.skill_forge.engine,
)
assert not registry.activation_failures()
assert not registry.skill_engine_names()
assert registry.negotiate_skill_engine(config.skill_forge.engine) is None
assert not any(name.split('.')[0] == 'raven_skill_kernel' for name in sys.modules)
""", str(tmp_path)], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mode", ["v2", "shadow"])
def test_factory_startup_gate(mode, tmp_path):
    with pytest.raises(PluginNegotiationError, match=r'skillForge.engine = "legacy"'):
        build_context_engine(
            workspace=tmp_path, config=ContextConfig(), builder=None, provider=None,
            model="test", context_window_tokens=4096, get_tool_definitions=list,
            skill_forge_config=SkillForgeConfig(engine=mode),
        )


@pytest.mark.parametrize("version, header", [(2, 1), (1, 2)])
def test_mismatched_engine_api(version, header):
    registry, _manifest = registry_with_manifest(version, header)
    with pytest.raises(PluginNegotiationError, match="incompatible API version"):
        registry.negotiate_skill_engine("v2")


def test_manifest_registry_and_context(tmp_path):
    registry, manifest = registry_with_manifest()
    services = ServiceLocator(workspace=tmp_path, user_id="owner", agent_id="agent")
    assert manifest.skill_engine_api_version == SKILL_ENGINE_API_VERSION == 1
    assert manifest.contributes.slash_commands[0].priority == 50
    assert registry.skill_engine_names() == ["v2"]
    assert registry.slash_command_provider_names() == ["dynamic-skills"]
    assert registry.negotiate_skill_engine("shadow") is registry.negotiate_skill_engine("v2") is make_engine
    assert isinstance(registry.build_skill_engine("v2", config={}, services=services), SkillActivation)
    ctx = registry.build_slash_command_provider("dynamic-skills", config={"test": 1}, services=services)
    assert isinstance(ctx, PluginContext)
    assert ctx.config == {"test": 1}
    assert ctx.services is services


def test_config_json(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"skillForge": {
        "budgets": {"explicitStackMax": 3}, "safety": {"runDirRetentionHours": 12},
    }}), encoding="utf-8")
    loaded = load_raven_config(config_path).skill_forge
    assert loaded.engine == "legacy"
    assert loaded.budgets.explicit_stack_max == 3
    assert loaded.safety.run_dir_retention_hours == 12
    assert "skillForge" in EXTENSION_KEYS and "skills" not in EXTENSION_KEYS
    error = validation_error({"skills": {"engine": "legacy"}})
    assert error is not None and "skills" in error and "extra_forbidden" in error


@pytest.mark.parametrize("surface", get_args(SurfaceName))
def test_legacy_input_parity(surface):
    raw = " \t/new /help\r\n /unicode ☃  "
    resolution = resolve_input(raw, surface)
    assert LegacySkillEngine().resolve_input(raw, surface) == resolution
    assert resolution.action == "continue"
    assert resolution.surface == surface
    assert resolution.original_text == resolution.remainder_text == raw


@pytest.mark.parametrize(("failure", "committed", "error", "calls"), [
    (RecoveryClass.PRE_COMMIT, False, None, ["notice", "legacy"]),
    (RecoveryClass.V2_ONLY_OBLIGATION, False, "V2_ONLY_OBLIGATION", []),
    (RecoveryClass.DENIED_BY_POLICY, False, "DENIED_BY_POLICY", []),
    (RecoveryClass.POST_COMMIT, True, "POST_COMMIT_FAILURE", ["cleanup"]),
    (RecoveryClass.PRE_COMMIT, True, "POST_COMMIT_FAILURE", ["cleanup"]),
])
def test_recovery_matrix(failure, committed, error, calls):
    events = []
    initial = resolve_input("/test", "rpc")

    def legacy():
        events.append("legacy")
        return initial

    result = recover_activation(
        failure, initial, legacy=legacy, committed=committed,
        cleanup=lambda: events.append("cleanup"), notify=lambda _message: events.append("notice"),
    )
    assert events == calls
    assert result.error_code == error
    assert result.action == ("continue" if error is None else "error")


@pytest.mark.asyncio
async def test_spawn_hook_chain(tmp_path):
    request = SpawnSkillRequest("child", "generic")
    preload = LegacySkillEngine().plan_spawn(request, None)
    ctx = AgentSpawnHookContext("test:direct", request, preload)
    assert await AgentHook().before_spawn(ctx) == SpawnHookDecision()

    class Modify(AgentHook):
        async def before_spawn(self, ctx):
            return SpawnHookDecision(preload="amended")

    class Deny(AgentHook):
        async def before_spawn(self, ctx):
            assert ctx.preload == "amended"
            return SpawnHookDecision(block=True, reason="policy")

    class Unreachable(AgentHook):
        async def before_spawn(self, ctx):
            pytest.fail("hook ran after deny")

    allowed = await CompositeHook([AgentHook(), Modify()]).before_spawn(ctx)
    denied = await CompositeHook([Modify(), Deny(), Unreachable()]).before_spawn(ctx)
    assert allowed == SpawnHookDecision(preload="amended")
    assert denied == SpawnHookDecision(block=True, reason="policy")

    class _Row:
        name = "generic"
        enabled = True
        caps = type("_Caps", (), {"stateful": False, "reads_local_files": True})()
        injectable = type("_Injectable", (), {"mcps": False, "skills": False})()

    class _Registry:
        def enabled(self):
            return [_Row()]

        def get(self, _name):
            return _Row()

        def backend(self, _name, build=None):
            return object()

    seen = []

    async def _allow(hook_ctx):
        seen.append((hook_ctx.request.spawn_id, hook_ctx.request.target_runtime))
        return SpawnHookDecision()

    node = DagNodeSpec(id="child", subagent="generic", prompt_template="do work")
    allow_tool = SubAgentDagTool(workspace=tmp_path, registry=_Registry(), before_spawn=_allow)
    row, backend = await allow_tool._node_check(node)
    assert row.enabled is True and backend is not None and seen == [("child", "generic")]

    tool = SubAgentDagTool(
        workspace=tmp_path,
        registry=_Registry(),
        before_spawn=CompositeHook([Modify(), Deny()]).before_spawn,
    )
    with pytest.raises(DagValidationError, match="policy"):
        await tool._node_check(node)


@pytest.mark.asyncio
async def test_dag_tool_before_spawn_hook(tmp_path):
    from raven.agent.subagent.dag_graph import parse_dag_spec
    from raven.agent.subagent.dag_tool import SubAgentDagTool
    from raven.agent.subagent.prompt_errors import DagValidationError
    from raven.config.schema import ThirdPartyCliSubagentConfig
    from raven.skills.protocol import SkillRef

    seen: list[AgentSpawnHookContext] = []

    class ObserveAndPreload(AgentHook):
        async def before_spawn(self, ctx: AgentSpawnHookContext) -> SpawnHookDecision:
            seen.append(ctx)
            return SpawnHookDecision(preload="amended")

    class DenyNodeB(AgentHook):
        async def before_spawn(self, ctx: AgentSpawnHookContext) -> SpawnHookDecision:
            assert ctx.preload == "amended"
            if ctx.request.spawn_id == "b":
                return SpawnHookDecision(block=True, reason="blocked by policy")
            return SpawnHookDecision()

    agents = [ThirdPartyCliSubagentConfig(name="x", command="true")]
    allow_hooks = CompositeHook([ObserveAndPreload()])
    allow_tool = SubAgentDagTool(workspace=tmp_path, agents=agents, before_spawn=allow_hooks.before_spawn)
    allow_tool.set_context("cli", "direct", None)
    spec = parse_dag_spec({
        "task_summary": "check hooks",
        "nodes": [
            {
                "id": "a",
                "subagent": "x",
                "node_summary": "first",
                "prompt_template": "run a",
                "skills": ["demo-skill"],
            },
            {
                "id": "b",
                "subagent": "x",
                "node_summary": "second",
                "prompt_template": "run b",
            },
        ],
    })
    preflight = await allow_tool._preflight(spec)
    assert set(preflight.backends) == {"a", "b"}
    assert [
        (ctx.session_key, ctx.request.spawn_id, ctx.request.target_runtime, ctx.request.requested_skills)
        for ctx in seen
    ] == [
        ("cli:direct", "a", "x", (SkillRef("demo-skill"),)),
        ("cli:direct", "b", "x", ()),
    ]

    deny_hooks = CompositeHook([ObserveAndPreload(), DenyNodeB()])
    deny_tool = SubAgentDagTool(workspace=tmp_path, agents=agents, before_spawn=deny_hooks.before_spawn)
    deny_tool.set_context("cli", "direct", None)
    with pytest.raises(DagValidationError, match="blocked by policy"):
        await deny_tool._preflight(spec)
    with pytest.raises(DagValidationError, match="blocked by policy"):
        await deny_tool._node_backend(spec.nodes[1])

    bare_tool = SubAgentDagTool.__new__(SubAgentDagTool)
    bare_tool._registry = allow_tool._registry
    bare_tool._resolve_node = allow_tool._resolve_node
    row, backend = await bare_tool._node_check(spec.nodes[0])
    assert row.name == "x" and backend is not None
