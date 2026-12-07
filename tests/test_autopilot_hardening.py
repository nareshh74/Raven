"""Review fixes: guard scope, gate edge cases, breaker on ToolOutput, legacy keys, child enforcement."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from raven.agent import autopilot as ap


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _repo(tmp_path: Path, name: str, branch: str) -> str:
    path = tmp_path / name
    path.mkdir()
    _git(path, "init", "-q", "-b", branch)
    _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "i")
    return str(path)


@pytest.fixture
def repo_on_main(tmp_path):
    return _repo(tmp_path, "m", "main")


@pytest.fixture
def repo_on_feature(tmp_path):
    return _repo(tmp_path, "f", "feat/x")


def test_guard_scope_resets_and_nests():
    assert ap.current_guard() is None
    with ap.turn_guard_scope("auto") as outer:
        with ap.turn_guard_scope("manual") as inner:
            assert ap.current_guard() is inner
        assert ap.current_guard() is outer
    assert ap.current_guard() is None


def test_guard_scope_resets_on_error():
    with pytest.raises(RuntimeError), ap.turn_guard_scope("auto"):
        raise RuntimeError
    assert ap.current_guard() is None


@pytest.mark.parametrize(
    "cmd",
    [
        "git push origin $(echo main)",
        "git push origin `echo main`",
        "git push origin 'main",
        "rm -rf $(pwd)",
        "git push --force origin feat/x",
        "git push -f",
        "git push --force-with-lease origin feat/x",
        "git push origin +feat/x",
        "git push origin :main",
        "git push origin --delete master",
        "rm --recursive -f dir",
        "rm.exe -rf dir",
        "Remove-Item -Recurse -Force C:\\x",
        "ri -r -fo C:\\x",
        "del /s /q C:\\x",
        "rd /s /q C:\\x",
        'powershell -Command "Remove-Item -Recurse -Force C:\\x"',
        r'echo \"safe\"; git push origin main',
    ],
)
def test_new_gate_cases_blocked(cmd, repo_on_feature):
    assert ap.check_command(cmd, repo_on_feature) is not None


def test_git_push_in_subshell_fails_closed():
    gate = ap.check_command("echo $(git push origin main)")
    assert gate is not None
    assert gate.reason == "unparseable_command"


def test_head_push_on_main_blocked_but_not_on_feature(repo_on_main, repo_on_feature):
    assert ap.check_command("git push origin HEAD", repo_on_main) is not None
    assert ap.check_command("git push origin HEAD", repo_on_feature) is None


def test_dash_C_uses_target_repo_branch(repo_on_main, repo_on_feature):
    assert ap.check_command(f'git -C "{repo_on_main}" push', repo_on_feature) is not None
    assert ap.check_command(f'git -C "{repo_on_feature}" push origin HEAD', repo_on_main) is None


def test_windows_backslash_path_not_mangled():
    assert ap.check_command(r"git -C C:\learn\raven status") is None
    assert ap.check_command(r"dir C:\learn\raven\x") is None


def test_relative_git_directory_is_resolved_from_command_cwd(repo_on_main, repo_on_feature):
    assert ap.check_command("git -C .. -C m commit -m test", repo_on_feature) is not None


async def test_exec_gate_uses_tool_working_directory(repo_on_main, monkeypatch):
    from raven.agent.tools.shell import ExecTool

    monkeypatch.setattr(ap, "current_branch", lambda cwd: "main" if cwd == repo_on_main else "feat/x")
    result = await ExecTool(working_dir=repo_on_main).execute("git commit -m test")
    assert "BLOCKED" in str(result)


async def test_child_guard_resets_when_setup_fails(tmp_path, monkeypatch):
    from raven.agent.subagent.backends.base import IN_SUBAGENT_RUN
    from raven.agent.subagent.backends.raven_loop import RavenLoopBackend

    backend = RavenLoopBackend(provider=None, agent_home=tmp_path, model="stub/model")

    def fail(_):
        raise RuntimeError("grant unavailable")

    monkeypatch.setattr(backend, "resolve_mcp_grant", fail)
    with ap.turn_guard_scope("manual") as parent:
        with pytest.raises(RuntimeError, match="grant unavailable"):
            await backend.run(
                "task",
                task_id="child",
                workspace=tmp_path,
                executor=None,
                autopilot_policy=ap.AutopilotPolicy.resolve("auto"),
            )
        assert ap.current_guard() is parent
        assert not IN_SUBAGENT_RUN.get()


def test_announcer_fallback_does_not_read_ambient_guard(tmp_path):
    from raven.agent.subagent.manager import SubagentManager
    from raven.config.live import LiveConfig, hold_for_this_turn

    cfg = tmp_path / "c.json"
    cfg.write_text('{"agents": {"defaults": {"autopilotMode": "manual"}}}', encoding="utf-8")
    manager = SubagentManager(provider=SimpleNamespace(get_default_model=lambda: "stub/model"), workspace=tmp_path)
    manager._live_config = LiveConfig(cfg)
    with hold_for_this_turn(**{"agents.defaults.autopilotMode": "auto"}), ap.turn_guard_scope("auto"):
        assert manager._policy_for({}).mode == "manual"


async def test_spawn_keeps_policy_when_origin_session_changes(tmp_path):
    import asyncio

    from raven.agent.subagent.manager import SubagentManager
    from raven.providers.base import LLMResponse
    from raven.session.manager import SessionManager

    class Provider:
        def __init__(self):
            self.modes = []

        def get_default_model(self):
            return "stub/model"

        async def chat_with_retry(self, **kwargs):
            guard = ap.current_guard()
            self.modes.append((guard.policy.mode, guard.policy.ceiling))
            return LLMResponse(content="Done.")

    provider = Provider()
    manager = SubagentManager(provider=provider, workspace=tmp_path)
    manager.set_submit(lambda request: None)
    sessions = SessionManager(tmp_path)
    session = sessions.get_or_create("cli:policy")
    session.metadata["autopilot_mode"] = "auto"
    sessions.save(session)
    manager.policy_resolver = lambda origin: ap.AutopilotPolicy.for_session(session.metadata)
    await manager.spawn("Finish the task.", node_id="policy_snapshot", session_key="cli:policy")
    session.metadata["autopilot_mode"] = "manual"
    sessions.save(session)
    await asyncio.gather(*manager._running_tasks.values())
    assert provider.modes == [("auto", "auto")]
    assert ap.current_guard() is None


@pytest.mark.parametrize(
    "command",
    [
        "gh.exe pr create --repo other/repo",
        "gh pr create --title t -R other/repo",
        "gh.exe -R upstream/repo pr create",
        "gh -Rupstream/repo pr create",
        "gh pr create --repo=other/repo",
        'gh pr create --repo="other/repo"',
        "gh pr create --repo https://github.com/Upstream/repo",
        "gh pr create --repo ssh://git@github.com/upstream/repo.git",
        "gh pr create --title t --body b",
        "gh pr create --body 'Updated `foo()`'",
        'gh pr create --body "$(cat pr.md)"',
    ],
)
def test_pr_creation_is_not_owner_gated(command, repo_on_feature):
    assert ap.check_command(command, repo_on_feature) is None


def test_breaker_counts_tool_output_ok_false():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    bad = SimpleNamespace(ok=False, model_text="exit 2: boom")
    args = {"command": "make"}
    guard.note_result("exec", args, bad)
    guard.note_result("exec", args, bad)
    assert guard.tripped("exec", args)


def test_breaker_falls_back_to_str_without_model_text():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    guard.note_result("exec", {}, SimpleNamespace(ok=False))
    guard.note_result("exec", {}, SimpleNamespace(ok=False))
    assert guard.tripped("exec", {})


def test_for_session_reads_legacy_key_then_live(tmp_path):
    from raven.config.live import LiveConfig

    assert ap.AutopilotPolicy.for_session({"autonomy_mode": "auto"}).mode == "auto"
    cfg = tmp_path / "c.json"
    cfg.write_text('{"agents": {"defaults": {"autonomyMode": "manual"}}}', encoding="utf-8")
    assert ap.AutopilotPolicy.for_session({}, LiveConfig(cfg)).mode == "manual"
    assert ap.AutopilotPolicy.for_session({"autopilot_mode": "auto"}, LiveConfig(cfg)).mode == "auto"


def test_live_reads_legacy_snake_key(tmp_path):
    from raven.config.live import LiveConfig, _live_autopilot_mode

    cfg = tmp_path / "c.json"
    cfg.write_text('{"agents": {"defaults": {"autonomy_mode": "auto"}}}', encoding="utf-8")
    assert _live_autopilot_mode(LiveConfig(cfg)) == "auto"


def test_write_session_autopilot_clears_legacy_key():
    from raven.rpc.methods.config import _write_session_autopilot

    class Sessions:
        def __init__(self):
            self.s = SimpleNamespace(metadata={"autonomy_mode": "auto"})

        def get_or_create(self, _):
            return self.s

        def append_metadata_patch(self, _id, patch):
            return True

        def save(self, _s):
            pass

    sess = Sessions()

    def factory():
        return SimpleNamespace(sessions=sess)

    assert _write_session_autopilot(factory, "s1", None) == "auto"
    assert ap.stored_mode(sess.s.metadata) is None
    assert _write_session_autopilot(factory, "s1", "manual") is None
    assert ap.stored_mode(sess.s.metadata) == "manual"


async def test_announcer_uses_origin_policy_not_contextvar(tmp_path):
    from raven.agent.subagent.manager import SubagentManager

    class P:
        def get_default_model(self):
            return "m"

    mgr = SubagentManager(provider=P(), workspace=tmp_path, max_concurrent=1)
    sent = []
    mgr.set_submit(sent.append)
    mgr.policy_resolver = lambda origin: ap.AutopilotPolicy.resolve("auto")
    origin = {"channel": "cli", "chat_id": "c", "session_key": "cli:c"}
    await mgr._announce_result("abcd1234", "T", "do", "done", origin, "ok")
    assert "dispatch the remaining safe in-scope work now" in sent[0].text
    assert "ask the user how to proceed" not in sent[0].text


def test_child_guard_ceiling_never_exceeds_parent():
    with ap.turn_guard_scope("auto") as parent:
        with ap.turn_guard_scope(parent.policy.mode, ceiling=parent.policy.mode) as child:
            assert child.policy.auto and child.policy.ceiling == "auto"
            assert "BLOCKED:" in child.policy.for_subagent().subagent_rule()
    with ap.turn_guard_scope("balanced") as parent:
        with ap.turn_guard_scope("auto", ceiling=parent.policy.mode) as child:
            assert child.policy.mode == "balanced"


def test_ask_preempt_decoupled_bounded_and_gates_honored():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert guard.preempt_ask() == ap.AUTO_ASK_PREEMPT
    assert guard.preempt_ask(gate_reason="hard_gate") == ap.AUTO_ASK_PREEMPT
    assert guard.preempt_ask() == ap.AUTO_ASK_LIMIT_MESSAGE
    assert not guard.ask_preempt_exhausted()
    assert guard.preempt_ask() == ap.AUTO_ASK_LIMIT_MESSAGE
    assert guard.ask_preempt_exhausted()
    assert guard.tail_bounce("Done. Want me to continue?") == ap.AUTO_CONTINUE_DIRECTIVE
    assert guard.tail_bounce("Done. Want me to continue?") == ""

    g_input = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert g_input.preempt_ask(gate_reason="missing_required_input") == ""
    assert g_input.has_active_gate()
    assert g_input.tail_bounce("Please provide the API token. Want me to continue?") == ""

    g_blocker = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert g_blocker.preempt_ask(gate_reason="operational_blocker") == ""
    assert g_blocker.has_active_gate()

    g_ext = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert g_ext.preempt_ask(gate_reason="hard_gate", blocked_target="gh pr create --repo upstream/repo") == ""
    assert g_ext.has_active_gate()

    g_hard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    g_hard.record_gate(ap.PendingGate("shared_branch_write", "git push main", "blocked"))
    assert g_hard.preempt_ask(gate_reason="hard_gate") == ""
    assert g_hard.has_active_gate()


def test_resolved_runtime_gate_clears_on_subsequent_non_gated_tool_success():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    gate = ap.PendingGate("shared_branch_write", "git push origin main", "Direct pushes gated.")
    guard.record_gate(gate)
    guard.note_result("exec", {"command": "git push origin main"}, gate.block_text())
    assert guard.pending_gate is gate
    assert guard.has_active_gate()

    guard.note_result("exec", {"command": "git push origin feat/x"}, "ok")
    assert guard.pending_gate is None
    assert not guard.has_active_gate()
    assert guard.preempt_ask() == ap.AUTO_ASK_PREEMPT
    assert guard.tail_bounce("Done. Want me to merge?") == ap.AUTO_CONTINUE_DIRECTIVE


def test_user_gate_clears_on_answered_ask_user_and_persists_when_unanswered():
    guard = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert guard.preempt_ask(gate_reason="missing_required_input") == ""
    assert guard.has_active_gate()
    guard.note_result("exec", {"command": "echo ok"}, "ok")
    assert guard.has_active_gate()
    guard.note_result("ask_user", {"questions": [{"question": "Token?"}]}, 'User answered: "Token?" -> "tok". Continue.')
    assert not guard.has_active_gate()

    unanswered = ap.TurnGuard(ap.AutopilotPolicy.resolve("auto"))
    assert unanswered.preempt_ask(gate_reason="missing_required_input") == ""
    unanswered.note_result(
        "ask_user",
        {"questions": [{"question": "Token?"}]},
        'For "Token?": (user did not answer; proceed with best judgment). Continue.',
    )
    assert unanswered.has_active_gate()
    unanswered.note_result("exec", {"command": "echo ok"}, "ok")
    assert unanswered.has_active_gate()


@pytest.mark.parametrize(
    "text",
    [
        "1. Apply patch now\n2. Skip tests\nHow would you like to proceed?",
        "1. Option A\n2. Option B\nWhich option do you prefer?",
        "1. Run full suite\n2. Run fast subset\nReply with 1 or 2.",
        "1. Run full suite\n2. Run fast subset.\nreply with 1 or 2.",
        "A. Run full suite\nB. Run fast subset.\nreply with A or B.",
        "- Run full suite\n- Run fast subset\nReply with 1 or 2.",
        "- Option 1: Run full suite\n- Option 2: Run fast subset\nReply with 1 or 2.",
        "- Option A: Run full suite\n* Option B: Run fast subset\nReply with A/B.",
        "- [1] Run full suite\n- [2] Run fast subset\nReply with 2.",
        "Choose a suite:\nReply with 1 or 2.",
        'The input contains an unmatched ".\n\nReply with "full" or "fast".',
        'The input contains an unmatched ".\nReply with "full" or "fast".',
        "I don't know which suite it's safe to run. Reply with your choice.",
        "Changes are staged locally. Just say go when ready.",
        'Just say "go" when ready.',
        "Branch is prepared. Just say 'ship' when you're ready.",
        "All checks passed.\nSkipped: push and PR creation pending your review.",
        "Updated files.\n- **Deferred**: merge pending merge approval.",
        "Implemented fixes.\nLeft commit pending your confirmation.",
    ],
)
def test_permission_tail_catches_option_menus_and_hold_trailers(text):
    assert ap.has_permission_tail(text)


@pytest.mark.parametrize(
    "text",
    [
        "Fixed the bug and ran unit tests.\n> Want me to proceed?\nDone.",
        'The error handler checks for "How would you like to proceed?" in prompts.\nUpdated regex and verified.',
        "The prompt mentions \u201cHow would you like to proceed?\u201d as an example.\nVerified.",
        "The endpoint is configured to reply with JSON.",
        "The endpoint has one job:\nreply with JSON.",
        "The API must\nreply with JSON.",
        "1. Run full suite\n2. Run fast subset\nreply with 1 or 2.",
        "Completed:\n1. Updated schema.\n2. Added parser so the API can\nreply with JSON.",
        "Completed:\n1. Updated schema.\n2. Added parser so the API can\nreply with JSON?",
        "1. Updated schema.\n2. Updated the endpoint so it can\nreply with 200 on success.",
        "1. Updated schema.\n2. Updated the endpoint so it can\nreply with 2 on success.",
        "A. Run full suite.\nB. Run fast subset.\nReply with A or C.",
        'The template says "Pick a number and\nreply with 1 or 2?" before exiting.',
        'The template says "Pick a number.\nReply with 1 or 2?" before exiting.',
        'The template says "Pick a number.\n\nReply with 1 or 2?" before exiting.',
        'The banner displays "Done. Just say go when ready." after staging.',
        "The template says 'Pick a number.\nReply with 1 or 2?' before exiting.",
        "The template says 'Don't use the default.\nReply with 1 or 2?' before exiting.",
        "The template says \u201cPick a number.\nReply with 1 or 2?\u201d before exiting.",
        "The template says \u2018Pick a number.\nReply with 1 or 2?\u2019 before exiting.",
        "```text\n" + ("line\n" * 120) + "Want me to proceed?\n```\nAll tests pass.",
        "```text\n1. Foo\n2. Bar\nWhich option?\n```\nAll tests pass.",
        "1. Updated `autopilot.py` to decouple budgets.\n2. Updated `turn_path.py` to pass `gate_reason`.\n3. Verified compile and assertions.",
        "Completed Fixes 1, 2, and 3. Verified via py_compile and direct assertions.",
        "The user previously asked 'want me to run it?' so I added a regression check.",
    ],
)
def test_permission_tail_ignores_quotes_fences_and_declarative_summaries(text):
    assert not ap.has_permission_tail(text)


def test_task_board_auto_mode_suppresses_routine_needs_you():
    from raven.agent.task_board.board import (
        Board,
        Dispatch,
        ProgressStep,
        TaskGroup,
        apply_carry,
        apply_update,
        board_from_dict,
        board_to_dict,
        clear_routine_needs_you,
        update_context_scope,
    )

    empty = Board([], [])
    step_args = {
        "steps": [
            {
                "new_title": "Harden autopilot",
                "new_summary": "Keep auto mode moving without stalling",
                "title": "Applied fix",
                "summary": "Patched autopilot and turn loop.",
                "status": "needs_you",
                "questions": ["Want me to run tests?"],
            }
        ]
    }
    auto_board = apply_update(
        empty, step_args, [], turn_at="T1", turn_id="t1", now_ms=10, autopilot_mode="auto", has_active_gate=False
    )
    assert auto_board.groups[0].status == "idle"
    assert auto_board.groups[0].steps[0].questions == []

    disp = Dispatch("spawn:n1", "Run check")
    step_with_task = {
        "steps": [
            {
                **step_args["steps"][0],
                "tasks": [disp.handle],
            }
        ]
    }
    with update_context_scope(autopilot_mode="auto", has_active_gate=False):
        auto_running = apply_update(empty, step_with_task, [disp], turn_at="T1", turn_id="t1", now_ms=10)
    assert auto_running.groups[0].status == "running"
    assert auto_running.groups[0].steps[0].questions == []

    gated_board = apply_update(
        empty, step_args, [], turn_at="T1", turn_id="t1", now_ms=10, autopilot_mode="auto", has_active_gate=True
    )
    assert gated_board.groups[0].status == "needs_you"
    assert gated_board.groups[0].steps[0].questions == ["Want me to run tests?"]
    assert gated_board.groups[0].steps[0].gated is True
    assert "gated" not in board_to_dict(gated_board)["groups"][0]["steps"][0]
    assert board_from_dict(board_to_dict(gated_board, revisions=True)).groups[0].steps[0].gated is True

    for mode in ("balanced", "manual"):
        normal_board = apply_update(
            empty, step_args, [], turn_at="T1", turn_id="t1", now_ms=10, autopilot_mode=mode, has_active_gate=False
        )
        assert normal_board.groups[0].status == "needs_you"
        assert normal_board.groups[0].steps[0].questions == ["Want me to run tests?"]
        assert normal_board.groups[0].steps[0].gated is False

    waiting_board = Board(
        [
            TaskGroup(
                "g1",
                "Matter",
                "Summary",
                "needs_you",
                1,
                2,
                [ProgressStep("s1", "T0", None, "Asked", "Asked earlier", [], ["Old routine question?"])],
            ),
            TaskGroup(
                "g2",
                "Blocked",
                "Summary",
                "needs_you",
                1,
                2,
                [ProgressStep("s2", "T0", None, "Gated", "Needs token", [], ["Provide token?"], gated=True)],
            ),
        ],
        [],
    )
    carried_auto = apply_carry(
        waiting_board,
        {
            "groups": [
                {"group": "g1", "questions": ["Old routine question?"]},
                {"group": "g2", "questions": ["Provide token?"]},
            ]
        },
        ["g1", "g2"],
        turn_at="T1",
        now_ms=20,
        autopilot_mode="auto",
        has_active_gate=False,
    )
    assert carried_auto.groups[0].status == "idle"
    assert carried_auto.groups[0].steps[0].questions == []
    assert carried_auto.groups[1].status == "needs_you"
    assert carried_auto.groups[1].steps[0].questions == ["Provide token?"]

    cleaned = clear_routine_needs_you(
        waiting_board, turn_at="T1", now_ms=25, autopilot_mode="auto", has_active_gate=False
    )
    assert cleaned.groups[0].status == "idle"
    assert cleaned.groups[0].steps[0].questions == []
    assert cleaned.groups[1].status == "needs_you"
    assert cleaned.groups[1].steps[0].questions == ["Provide token?"]

    carried_gated = apply_carry(
        waiting_board,
        {"groups": [{"group": "g1", "questions": ["Old routine question?"]}]},
        ["g1"],
        turn_at="T1",
        now_ms=20,
        autopilot_mode="auto",
        has_active_gate=True,
    )
    assert carried_gated.groups[0].status == "needs_you"
    assert carried_gated.groups[0].steps[0].questions == ["Old routine question?"]


async def test_task_board_runner_clears_untouched_routine_needs_you_and_preserves_gated(tmp_path):
    from raven.agent.task_board.board import Board, ProgressStep, TaskGroup, update_context_scope
    from raven.agent.task_board.runner import run_post_turn
    from raven.agent.task_board.service import TaskBoardService
    from raven.agent.task_board.store import load_board, save_board
    from raven.contracts.llm_provider import LLMResponse, ToolCallRequest
    from raven.session.manager import SessionManager

    service = TaskBoardService(SessionManager(tmp_path), now_ms=lambda: 100)
    key = "web:auto_cleanup"
    initial = Board(
        [
            TaskGroup(
                "g_routine",
                "Routine",
                "Summary",
                "needs_you",
                1,
                2,
                [ProgressStep("s1", "T0", None, "Asked", "Routine ask", [], ["Proceed?"])],
            ),
            TaskGroup(
                "g_gated",
                "Gated",
                "Summary",
                "needs_you",
                1,
                2,
                [ProgressStep("s2", "T0", None, "Blocked", "Needs secret", [], ["API key?"], gated=True)],
            ),
        ],
        [],
    )
    save_board(service.session_dir(key), initial)

    async def call(_rows):
        return LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(id="tb1", name="task_board", arguments={"action": "update", "steps": []})],
        )

    with update_context_scope(autopilot_mode="auto", has_active_gate=False):
        await run_post_turn(
            service,
            session_key=key,
            call=call,
            window=[{"role": "user", "content": "continue"}],
            dispatches=[],
            turn_at="T1",
            turn_id="t1",
            now_ms=lambda: 200,
            generation=service.generation(key),
            reply_rows=[{"role": "assistant", "content": "Done."}],
        )

    stored = load_board(service.session_dir(key))
    by_id = {g.id: g for g in stored.groups}
    assert by_id["g_routine"].status == "idle"
    assert by_id["g_routine"].steps[-1].questions == []
    assert by_id["g_gated"].status == "needs_you"
    assert by_id["g_gated"].steps[-1].questions == ["API key?"]


async def test_turn_path_ask_user_repeated_preempt_and_gate_reason(tmp_path):
    import json

    from raven.agent.loop.bundles import EngineWiring, TurnPolicy
    from raven.agent.loop.main import AgentLoop
    from raven.config.raven import ContextConfig, SkillForgeConfig
    from raven.contracts.tool import Tool
    from raven.providers.base import ChatDelta, LLMResponse, ToolCallRequest
    from raven.spine.message import ChatType, Source
    from raven.spine.turn import Origin, TurnRequest

    class _AskTool(Tool):
        @property
        def name(self) -> str:
            return "ask_user"

        @property
        def description(self) -> str:
            return "ask"

        @property
        def parameters(self) -> dict:
            return {
                "type": "object",
                "properties": {
                    "questions": {"type": "array"},
                    "gate_reason": {"type": "string"},
                    "blocked_target": {"type": "string"},
                },
            }

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return 'User answered: "Q" -> "ok". Continue.'

    class _Provider:
        def __init__(self, responses: list[LLMResponse]) -> None:
            self._responses = list(responses)
            self.tool_results: list[str] = []
            self.calls = 0

        def get_default_model(self) -> str:
            return "scripted/model"

        async def chat_with_retry(self, **kwargs) -> LLMResponse:
            self.calls += 1
            self.tool_results.extend(str(m.get("content")) for m in kwargs["messages"] if m["role"] == "tool")
            return self._responses.pop(0) if self._responses else LLMResponse(content="Wrapped up.", finish_reason="stop")

        async def chat_stream(self, **kwargs):
            resp = await self.chat_with_retry(**kwargs)
            if resp.content:
                yield ChatDelta(content=resp.content)
            for idx, call in enumerate(resp.tool_calls):
                yield ChatDelta(
                    content=None,
                    tool_call_delta={
                        "tool_calls": [
                            {
                                "index": idx,
                                "id": call.id,
                                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                            }
                        ]
                    },
                )
            yield ChatDelta(content=None, finish_reason=resp.finish_reason)

    def _run_loop(responses: list[LLMResponse]):
        provider = _Provider(responses)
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
        ask = _AskTool()
        loop.tools.register(ask)
        sess = loop.sessions.get_or_create("tui:auto")
        sess.metadata["autopilot_mode"] = "auto"
        loop.sessions.save(sess)
        req = TurnRequest(
            text="finish task",
            source=Source(channel="tui", sender_id="u", chat_id="auto", chat_type=ChatType.DM),
            origin=Origin.USER,
            conversation="tui:auto",
        )
        return loop, provider, ask, req

    loop1, p1, ask1, req1 = _run_loop(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="a1", name="ask_user", arguments={"questions": [{"question": "Q1?"}]})],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="a2", name="ask_user", arguments={"questions": [{"question": "Q2?"}]})],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="a3", name="ask_user", arguments={"questions": [{"question": "Q3?"}]})],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="a4", name="ask_user", arguments={"questions": [{"question": "Q4?"}]})],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="a5", name="ask_user", arguments={"questions": [{"question": "Q5?"}]})],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Synthesized stop.", finish_reason="stop"),
        ]
    )
    await loop1.run_turn(req1, lambda _ev: _noop(), lambda: [])
    assert ask1.calls == 0
    assert any(ap.AUTO_ASK_PREEMPT in r for r in p1.tool_results)
    assert any(ap.AUTO_ASK_LIMIT_MESSAGE in r for r in p1.tool_results)
    assert p1.calls <= 5

    loop2, _p2, ask2, req2 = _run_loop(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="g1",
                        name="ask_user",
                        arguments={
                            "questions": [{"question": "Open PR to upstream/repo?"}],
                            "gate_reason": "hard_gate",
                            "blocked_target": "gh pr create --repo upstream/repo",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Approved.", finish_reason="stop"),
        ]
    )
    await loop2.run_turn(req2, lambda _ev: _noop(), lambda: [])
    assert ask2.calls == 1


async def _noop():
    return None
