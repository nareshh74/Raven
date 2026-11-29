"""Autopilot policy: hard gates, ask_user preemption, tail bounce, breaker, legacy names."""

from __future__ import annotations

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

    ap.begin_turn("auto")
    out = await ExecTool(working_dir=str(tmp_path)).execute("echo ok && git push origin main")
    assert "BLOCKED" in str(out)
    assert ap.current_guard().pending_gate is not None


async def test_ask_user_description_mode_aware():
    from raven.agent.tools.ask_user import AskUserTool

    ap.begin_turn("auto")
    assert "Autopilot (auto)" in AskUserTool().description
    props = AskUserTool().parameters["properties"]
    assert set(props["gate_reason"]["enum"]) == set(ap.GATE_REASONS)
    ap.begin_turn("balanced")
    assert "Autopilot (auto)" not in AskUserTool().description
