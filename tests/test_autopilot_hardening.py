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
