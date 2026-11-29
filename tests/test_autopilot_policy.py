"""Autopilot policy: hard gates, ask_user preemption, tail bounce, breaker, legacy names."""

from __future__ import annotations

import json

import pytest

from raven.agent import autopilot as ap
from raven.config.schema import AgentDefaults
from raven.context_engine.segments import render


@pytest.mark.parametrize(
    "cmd",
    [
        "git push origin main",
        "echo ok && git push origin main",
        "true; git push origin master",
        "git status | cat || git push --force origin main",
        "bash -c 'git push origin main'",
        "git reset --hard HEAD~1",
        "rm -rf /tmp/x",
        "echo hi\ngit push origin +main",
    ],
)
def test_hard_gate_blocks_in_every_mode(cmd):
    assert ap.check_command(cmd) is not None


@pytest.mark.parametrize("cmd", ["git status", "git push origin feat/x", "echo 'git push origin main'", "rm file.txt", "ls | wc -l"])
def test_safe_commands_pass(cmd):
    assert ap.check_command(cmd) is None


def test_gh_pr_create_non_owner_blocked():
    assert ap.check_command("gh pr create --repo someoneelse/raven") is not None
    assert ap.check_command("gh pr create --repo nareshh74/raven") is None


def test_pending_gate_structured():
    g = ap.check_command("git push origin main")
    assert g.reason and g.target and g.evidence and "BLOCKED" in g.block_text()


def test_ask_preempt_auto_once_shared_budget():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert guard.preempt_ask() == ap.AUTO_ASK_PREEMPT
    assert guard.preempt_ask() == ""  # budget spent
    assert guard.tail_bounce("Want me to run it?") == ""  # shared budget


def test_tail_bounce_then_no_ask_preempt():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert guard.tail_bounce("Done with part one. " * 30 + "Should I proceed?") == ap.AUTO_CONTINUE_DIRECTIVE
    assert guard.preempt_ask() == ""


def test_pending_gate_disables_corrections():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    guard.record_gate(ap.PendingGate("hard_gate", "git push main", "x"))
    assert guard.preempt_ask() == ""
    assert guard.tail_bounce("would you like me to push?") == ""


@pytest.mark.parametrize("mode", ["manual", "balanced"])
def test_manual_balanced_unchanged(mode):
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve(mode))
    assert guard.preempt_ask() == ""
    assert guard.tail_bounce("Want me to apply it?") == ""
    assert not guard.tripped("exec", {"c": 1})


def test_permission_tail_only_in_last_300_chars():
    assert not ap.has_permission_tail("want me to " + "x" * 400)
    assert ap.has_permission_tail("x" * 400 + " shall I apply it?")


def test_circuit_breaker_two_identical_failures():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    args = {"command": "make"}
    guard.note_result("exec", args, "Error: boom")
    assert not guard.tripped("exec", args)
    guard.note_result("exec", args, "Error: boom")
    assert guard.tripped("exec", args)
    guard.note_result("exec", args, "ok")
    assert not guard.tripped("exec", args)


def test_subagent_ceiling_and_rule():
    parent = ap.AutopilotPolicy.resolve("balanced")
    child = ap.AutopilotPolicy.resolve("auto", ceiling=parent.mode)
    assert child.mode == "balanced"
    assert "BLOCKED:" in ap.AutopilotPolicy.resolve("auto").for_subagent().subagent_rule()
    assert ap.AutopilotPolicy.resolve("manual").subagent_rule() == ""


def test_legacy_names_load_silently():
    assert AgentDefaults.model_validate({"autonomyMode": "auto"}).autopilot_mode == "auto"
    assert AgentDefaults.model_validate({"autonomy_mode": "manual"}).autopilot_mode == "manual"
    assert AgentDefaults().autopilot_mode == "balanced"
    assert ap.stored_mode({"autonomy_mode": "auto"}) == "auto"
    assert ap.stored_mode({"autopilot_mode": "manual", "autonomy_mode": "auto"}) == "manual"


def test_auto_prompt_drops_open_decision_nudge(monkeypatch):
    monkeypatch.setattr("raven.agent.subagent.role.is_subagent_process", lambda: False)
    monkeypatch.setattr(render, "_autopilot_mode", lambda: "auto")
    note = render.reply_rules_note()
    assert "still open" not in note
    assert "zero optional questions" in render.autopilot_guideline("auto")
    monkeypatch.setattr(render, "_autopilot_mode", lambda: "balanced")
    assert "still open" in render.reply_rules_note()


async def test_exec_tool_records_gate(tmp_path):
    from raven.agent.tools.shell import ExecTool

    with ap.turn_guard_scope("auto") as guard:
        out = await ExecTool(working_dir=str(tmp_path)).execute("echo ok && git push origin main")
        assert "BLOCKED" in str(out)
        assert guard.pending_gate is not None
    assert ap.current_guard() is None


async def test_ask_user_description_mode_aware():
    from raven.agent.tools.ask_user import AskUserTool

    with ap.turn_guard_scope("auto"):
        assert "Autopilot (auto)" in AskUserTool().description
        props = AskUserTool().parameters["properties"]
        assert set(props["gate_reason"]["enum"]) == set(ap.GATE_REASONS)
    with ap.turn_guard_scope("balanced"):
        assert "Autopilot (auto)" not in AskUserTool().description


@pytest.mark.parametrize(
    "cmd",
    [
        "echo $(git push origin main)",
        "echo `rm -rf /tmp/x`",
        "cat <(git reset --hard)",
        "git push 'origin main",
        "git push --force origin feat/x",
        "git push -f origin feat/x",
        "git push --force-with-lease origin feat/x",
        "git push origin +feat/x",
        "git push origin :main",
        "git push origin :master",
        "git push --delete origin main",
        "rm --recursive -f /tmp/x",
        "rm.exe -r --force C:\\temp\\x",
        "Remove-Item -Recurse -Force C:\\temp\\x",
        "ri -r -fo C:\\temp\\x",
        "del /s /q C:\\temp\\x",
        "rd /s /q C:\\temp\\x",
        "gh.exe -R upstream/raven pr create --title x --body y",
        "gh -Rupstream/raven pr create --title x --body y",
        "gh pr create --repo ssh://git@github.com/upstream/raven.git",
    ],
)
def test_hard_gate_edge_cases_and_windows_commands(cmd):
    assert ap.check_command(cmd) is not None


def test_hard_gate_gh_owner_case_insensitive_and_urls():
    assert ap.check_command("gh.exe -R NareshH74/raven.git pr create") is None
    assert ap.check_command("gh pr create --repo ssh://git@github.com/NareshH74/raven.git") is None
    assert ap.check_command("gh pr create --repo https://github.com/NARESHH74/raven") is None


def test_hard_gate_git_c_dir_and_head_on_main(monkeypatch):
    seen: list[str | None] = []

    def fake_branch(cwd: str | None) -> str:
        seen.append(cwd)
        return "main" if cwd == r"C:\learn\raven" else "feat/x"

    monkeypatch.setattr(ap, "current_branch", fake_branch)
    assert ap.check_command(r'git -C C:\learn\raven commit -m "oops"', cwd=r"C:\learn\raven.wt") is not None
    assert seen[-1] == r"C:\learn\raven"
    assert ap.check_command(r"git -C C:\learn\raven push origin HEAD", cwd=r"C:\learn\raven.wt") is not None
    assert ap.check_command(r"git -C C:\learn\raven.wt push origin HEAD", cwd=r"C:\learn\raven") is None


def test_circuit_breaker_trips_on_tool_output_ok_false():
    from raven.contracts.tool import ToolOutput

    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    args = {"command": "pytest -q"}
    fail = ToolOutput("FAILED tests/test_x.py::test_a - exit code 1", ok=False)
    guard.note_result("exec", args, fail)
    assert not guard.tripped("exec", args)
    guard.note_result("exec", args, fail)
    assert guard.tripped("exec", args)
    guard.note_result("exec", args, ToolOutput("1 passed", ok=True))
    assert not guard.tripped("exec", args)


def test_turn_guard_scope_resets_contextvar_on_exception():
    assert ap.current_guard() is None
    with pytest.raises(RuntimeError):
        with ap.turn_guard_scope("auto") as guard:
            assert ap.current_guard() is guard
            raise RuntimeError("boom")
    assert ap.current_guard() is None


async def test_exec_tool_machine_path_still_gated(tmp_path):
    from raven.agent.tools.shell import ExecTool

    with ap.turn_guard_scope("auto") as guard:
        out = await ExecTool(working_dir=str(tmp_path)).execute("rm -rf /tmp/x", machine="gpu-box")
        assert "BLOCKED" in str(out)
        assert guard.pending_gate is not None


async def test_turn_path_ask_user_preempt_tail_bounce_and_circuit_breaker(tmp_path):
    from raven.agent.loop.bundles import EngineWiring, TurnPolicy
    from raven.agent.loop.main import AgentLoop
    from raven.config.raven import ContextConfig, SkillForgeConfig
    from raven.contracts.tool import Tool, ToolOutput
    from raven.providers.base import ChatDelta, LLMResponse, ToolCallRequest
    from raven.spine.events import StreamDelta as EvStreamDelta
    from raven.spine.events import Text as EvText
    from raven.spine.message import ChatType, Source
    from raven.spine.turn import Origin, TurnRequest

    class _FailTool(Tool):
        @property
        def name(self) -> str:
            return "flaky"

        @property
        def description(self) -> str:
            return "fails"

        @property
        def parameters(self) -> dict:
            return {"type": "object", "properties": {"x": {"type": "string"}}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return ToolOutput("fatal: bad state", ok=False)

    class _AskTool(Tool):
        @property
        def name(self) -> str:
            return "ask_user"

        @property
        def description(self) -> str:
            return "ask"

        @property
        def parameters(self) -> dict:
            return {"type": "object", "properties": {"questions": {"type": "array"}}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "user answered"

    class _ScriptedProvider:
        def __init__(self, responses: list[LLMResponse]) -> None:
            self._responses = list(responses)
            self.calls = 0
            self.tool_results: list[str] = []

        def get_default_model(self) -> str:
            return "scripted/model"

        async def chat_with_retry(self, **kwargs) -> LLMResponse:
            self.calls += 1
            self.tool_results.extend(str(m.get("content")) for m in kwargs["messages"] if m["role"] == "tool")
            return self._responses.pop(0)

        async def chat_stream(self, **kwargs):
            resp = await self.chat_with_retry(**kwargs)
            if resp.content:
                yield ChatDelta(content=resp.content)
            for index, call in enumerate(resp.tool_calls):
                yield ChatDelta(
                    content=None,
                    tool_call_delta={
                        "tool_calls": [
                            {
                                "index": index,
                                "id": call.id,
                                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                            }
                        ]
                    },
                )
            yield ChatDelta(content=None, finish_reason=resp.finish_reason)

    def _make_loop(provider: _ScriptedProvider) -> tuple[AgentLoop, _AskTool, _FailTool]:
        loop = AgentLoop(
            provider=provider,
            workspace=tmp_path,
            model="scripted/model",
            policy=TurnPolicy(max_iterations=8),
            engine=EngineWiring(
                context_config=ContextConfig(),
                skill_forge_config=SkillForgeConfig(enabled=False),
            ),
        )
        ask_tool = _AskTool()
        fail_tool = _FailTool()
        loop.tools.register(ask_tool)
        loop.tools.register(fail_tool)
        sess = loop.sessions.get_or_create("tui:auto")
        sess.metadata["autopilot_mode"] = "auto"
        loop.sessions.save(sess)
        return loop, ask_tool, fail_tool

    # 1. ask_user preemption in auto mode (first ask never reaches tool)
    p1 = _ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="ask_user", arguments={"questions": [{"question": "Go?"}]})],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Done without asking.", finish_reason="stop"),
        ]
    )
    loop1, ask1, _ = _make_loop(p1)
    events1: list = []

    async def _emit1(ev):
        events1.append(ev)

    req1 = TurnRequest(
        text="do work",
        source=Source(channel="tui", sender_id="u", chat_id="auto", chat_type=ChatType.DM),
        origin=Origin.USER,
        conversation="tui:auto",
    )
    await loop1.run_turn(req1, _emit1, lambda: [])
    assert any(ap.AUTO_ASK_PREEMPT in result for result in p1.tool_results)
    assert ask1.calls == 0
    assert any(
        (isinstance(e, EvText) and "Done without asking." in e.content)
        or (isinstance(e, EvStreamDelta) and "Done without asking." in e.delta)
        for e in events1
    )
    assert ap.current_guard() is None

    # 2. tail_bounce discards streamed draft before release
    p2 = _ScriptedProvider(
        [
            LLMResponse(content="Draft complete. Want me to apply it?", finish_reason="stop"),
            LLMResponse(content="Applied and verified.", finish_reason="stop"),
        ]
    )
    loop2, _, _ = _make_loop(p2)
    streamed: list[str] = []

    async def _emit2(ev):
        if isinstance(ev, EvStreamDelta):
            streamed.append(ev.delta)
        elif isinstance(ev, EvText):
            streamed.append(ev.content)

    req2 = TurnRequest(
        text="apply fix",
        source=Source(channel="tui", sender_id="u", chat_id="auto", chat_type=ChatType.DM),
        origin=Origin.USER,
        conversation="tui:auto",
    )
    await loop2.run_turn(req2, _emit2, lambda: [])
    assert p2.calls == 2
    joined = "".join(streamed)
    assert "Applied and verified." in joined
    assert "Want me to apply it?" not in joined

    # 3. circuit_breaker stops 3rd identical ToolOutput(ok=False) call
    def tc(cid):
        return [ToolCallRequest(id=cid, name="flaky", arguments={"x": "1"})]

    p3 = _ScriptedProvider(
        [
            LLMResponse(content="", tool_calls=tc("f1"), finish_reason="tool_calls"),
            LLMResponse(content="", tool_calls=tc("f2"), finish_reason="tool_calls"),
            LLMResponse(content="", tool_calls=tc("f3"), finish_reason="tool_calls"),
            LLMResponse(content="Stopped retrying.", finish_reason="stop"),
        ]
    )
    loop3, _, fail3 = _make_loop(p3)
    events3: list = []

    async def _emit3(ev):
        events3.append(ev)

    req3 = TurnRequest(
        text="run flaky",
        source=Source(channel="tui", sender_id="u", chat_id="auto", chat_type=ChatType.DM),
        origin=Origin.USER,
        conversation="tui:auto",
    )
    await loop3.run_turn(req3, _emit3, lambda: [])
    assert fail3.calls == 2
    assert any(ap.CIRCUIT_BREAKER_MESSAGE in result for result in p3.tool_results)
    assert any(
        (isinstance(e, EvText) and "Stopped retrying." in e.content)
        or (isinstance(e, EvStreamDelta) and "Stopped retrying." in e.delta)
        for e in events3
    )


async def test_raven_loop_subagent_enforces_auto_policy_and_blocks_ask_user(tmp_path):
    from raven.agent.subagent.backends.raven_loop import RavenLoopBackend
    from raven.providers.base import LLMResponse, ToolCallRequest

    class _SubProvider:
        def __init__(self) -> None:
            self.seen_system: list[str] = []
            self.seen_tools: list[str] = []
            self._step = 0

        def get_default_model(self) -> str:
            return "stub/model"

        async def chat_with_retry(self, *, messages, **kwargs) -> LLMResponse:
            self._step += 1
            if self._step == 1:
                self.seen_system.append(messages[0]["content"])
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCallRequest(id="a1", name="ask_user", arguments={})],
                    finish_reason="tool_calls",
                )
            self.seen_tools.append(messages[-1]["content"])
            return LLMResponse(content="BLOCKED: hard_gate | main", finish_reason="stop")

    provider = _SubProvider()
    backend = RavenLoopBackend(provider=provider, agent_home=tmp_path, model="stub/model", max_iterations=4)
    # Pass explicit snapshotted policy with no ambient ContextVar active
    assert ap.current_guard() is None
    result = await backend.run(
        "finish task",
        task_id="t1",
        workspace=tmp_path,
        executor=None,
        autopilot_policy=ap.AutopilotPolicy.resolve("auto").for_subagent(),
    )
    assert ap.current_guard() is None
    assert "BLOCKED:" in result
    assert any("subagents do not ask the user" in t for t in provider.seen_tools)
    assert any("Autopilot (auto): do not call ask_user" in s for s in provider.seen_system)


async def test_manager_announce_dag_uses_origin_session_policy(tmp_path, monkeypatch):
    from raven.agent.subagent.manager import SubagentManager

    class _StubProvider:
        def get_default_model(self) -> str:
            return "stub-model"

    mgr = SubagentManager(provider=_StubProvider(), workspace=tmp_path, max_concurrent=1)
    submitted = []
    mgr.set_submit(submitted.append)
    mgr.policy_resolver = lambda origin: ap.AutopilotPolicy.resolve("auto")
    monkeypatch.setattr(render, "_autopilot_mode", lambda: "balanced")

    origin = {"channel": "cli", "chat_id": "c1", "session_key": "cli:c1"}
    await mgr.announce_dag_result("run1", "summary", origin)
    assert "still open" not in submitted[-1].text

    await mgr.announce_dag_exception("run1", "n1", "node report", origin, awaiting_decision=True)
    assert "resolve it yourself with the safest reversible default" in submitted[-1].text
