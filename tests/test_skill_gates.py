"""Tests for declarative skill-invocation and pre-tool enforcement gates."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from raven.agent import workdir
from raven.agent.tools.registry import ToolRegistry
from raven.agent.tools.skill_gates import (
    DISABLE_ENV_VAR,
    SkillEnforcementGate,
    SkillReadTracker,
    load_rules_from_skill_md,
)
from raven.agent.tools.tool_search import (
    DEFAULT_ALWAYS_VISIBLE,
    ToolCallTool,
    ToolSearchController,
    ToolSearchStrategy,
    ToolSearchTool,
)
from raven.contracts.tool import Tool
from raven.memory_engine.skill_local.registry import SkillRegistry


class _StubTool(Tool):
    def __init__(self, name: str, parameters: dict[str, Any] | None = None, result: str = "ok") -> None:
        self._name = name
        self._parameters = parameters or {"type": "object", "properties": {}}
        self._result = result
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"stub tool {self._name}"

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameters

    async def execute(self, **kwargs: Any) -> str:
        self.calls.append(dict(kwargs))
        return self._result


def _make_exec_tool() -> _StubTool:
    return _StubTool(
        "exec",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_dir": {"type": "string"},
            },
            "required": ["command"],
        },
        result="executed",
    )


def _make_read_skill_tool() -> _StubTool:
    return _StubTool(
        "read_skill",
        parameters={
            "type": "object",
            "properties": {"skill_id": {"type": "string"}},
            "required": ["skill_id"],
        },
        result="### Skill: ship\nbody",
    )


def _make_read_file_tool(result: str = "file content") -> _StubTool:
    return _StubTool(
        "read_file",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        result=result,
    )


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> None:
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test User"], check=True)
    readme = repo_dir / "README.md"
    readme.write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "initial"], check=True, capture_output=True, text=True)
    for rel_path, content in files.items():
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _valid_pr_body(
    *,
    include_ui_image: bool = True,
    include_code_block: bool = True,
    empty_code_block: bool = False,
) -> str:
    if empty_code_block:
        e2e_block = "```text\n   \n```\n"
    elif include_code_block:
        e2e_block = "```text\n$ uv run pytest tests/test_skill_gates.py\npassed\n```\n"
    else:
        e2e_block = "Ran manually.\n"
    ui_line = "![Demo](https://example.com/demo.gif)\n" if include_ui_image else ""
    return (
        "## Problem\n"
        "Skills were skipped before PR creation.\n\n"
        "## Solution\n"
        "Enforce declarative skill gates at ToolRegistry dispatch.\n\n"
        "## Changes\n"
        "- Added raven/agent/tools/skill_gates.py\n\n"
        "## Evidences\n"
        "### 1. Functional End-to-End Validation\n"
        f"{e2e_block}"
        f"{ui_line}\n"
        "### 2. Automated Tests & Static Checks\n"
        "- `uv run pytest tests/test_skill_gates.py`: all passed.\n"
    )


@pytest.mark.asyncio
async def test_read_skill_stays_visible_in_tool_search_over_50_tools() -> None:
    reg = ToolRegistry()
    reg.register(_make_read_skill_tool())
    reg.register(_make_exec_tool())
    for i in range(60):
        reg.register(_StubTool(f"mcp_extra_tool_{i}"))

    ctrl = ToolSearchController(reg, always_visible=set(DEFAULT_ALWAYS_VISIBLE), search_result_limit=10)
    reg.register(ToolSearchTool(ctrl))
    reg.register(ToolCallTool(ctrl))
    strategy = ToolSearchStrategy(ctrl, compaction_threshold=20)

    defs = reg.get_definitions()
    assert len(defs) > 50

    _, out, _ = await strategy.before_llm_call([], defs, "test-model")
    exposed_names = {d["function"]["name"] for d in (out or [])}
    assert "read_skill" in exposed_names


@pytest.mark.asyncio
async def test_declarative_require_before_tool_from_skill_md(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "deploy-guard"
    skill_dir.mkdir(parents=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\n"
        "name: deploy-guard\n"
        "description: Guard production deploys\n"
        "require_before_tool:\n"
        "  - tool: exec\n"
        "    command_regex: '\\bdeploy-prod\\b'\n"
        "---\n"
        "# Deploy Guard\n"
        "Always check rollback plan.\n",
        encoding="utf-8",
    )

    rules = load_rules_from_skill_md(skill_md)
    assert len(rules) == 1
    assert rules[0].skill_name == "deploy-guard"
    assert rules[0].tool_name == "exec"

    skill_registry = SkillRegistry(tmp_path)
    tracker = SkillReadTracker()
    gate = SkillEnforcementGate(
        tracker,
        skill_registry_provider=lambda: skill_registry,
        include_builtins=False,
    )
    reg = ToolRegistry(builtin_gates=(gate,))
    exec_tool = _make_exec_tool()
    read_skill_tool = _make_read_skill_tool()
    reg.register(exec_tool)
    reg.register(read_skill_tool)

    blocked = await reg.execute("exec", {"command": "deploy-prod --env staging"})
    assert "Error:" in str(blocked)
    assert "deploy-guard" in str(blocked)
    assert len(exec_tool.calls) == 0

    await reg.execute("read_skill", {"skill_id": "local/deploy-guard"})
    allowed = await reg.execute("exec", {"command": "deploy-prod --env staging"})
    assert str(allowed) == "executed"
    assert len(exec_tool.calls) == 1


@pytest.mark.asyncio
async def test_ship_gate_blocks_gh_pr_create_and_merge_until_skill_read() -> None:
    tracker = SkillReadTracker()
    gate = SkillEnforcementGate(tracker)
    reg = ToolRegistry(builtin_gates=(gate,))
    exec_tool = _make_exec_tool()
    read_skill_tool = _make_read_skill_tool()
    reg.register(exec_tool)
    reg.register(read_skill_tool)

    for cmd in (
        "gh pr create --title 'x' --body 'y'",
        "gh -R owner/repo pr create --title 'x' --body 'y'",
        "gh.exe pr create --title 'x' --body 'y'",
        "gh pr merge 12 --squash",
    ):
        blocked = await reg.execute("exec", {"command": cmd})
        assert "Error:" in str(blocked)
        assert 'read_skill("local/ship")' in str(blocked)
    assert len(exec_tool.calls) == 0

    await reg.execute("read_skill", {"skill_id": "local/ship"})
    allowed_merge = await reg.execute("exec", {"command": "gh pr merge 12 --squash"})
    assert str(allowed_merge) == "executed"
    assert len(exec_tool.calls) == 1


@pytest.mark.asyncio
async def test_read_file_skill_md_satisfies_gate_and_failed_read_does_not() -> None:
    tracker = SkillReadTracker()
    gate = SkillEnforcementGate(tracker)
    reg = ToolRegistry(builtin_gates=(gate,))
    exec_tool = _make_exec_tool()
    failing_read = _make_read_file_tool(result="Error: file not found")
    reg.register(exec_tool)
    reg.register(failing_read)

    await reg.execute("read_file", {"path": r"C:\workspace\skills\ship\SKILL.md"})
    assert not tracker.has_read("ship")

    blocked = await reg.execute("exec", {"command": "gh pr merge 42"})
    assert "Error:" in str(blocked)
    assert len(exec_tool.calls) == 0

    reg.register(_make_read_file_tool(result="### Skill: ship\n"))
    await reg.execute("read_file", {"path": r"C:\workspace\skills\ship\SKILL.md"})
    assert tracker.has_read("ship")

    allowed = await reg.execute("exec", {"command": "gh pr merge 42"})
    assert str(allowed) == "executed"
    assert len(exec_tool.calls) == 1


@pytest.mark.asyncio
async def test_ship_pr_body_validation_blocks_missing_sections_pii_ui_and_logs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(
        repo,
        {
            "ui-web/src/App.tsx": "export const App = () => null;\n",
            "raven/agent/sample.py": "VALUE = 1\n",
        },
    )

    tracker = SkillReadTracker()
    tracker.mark_read("ship")
    gate = SkillEnforcementGate(tracker)
    reg = ToolRegistry(builtin_gates=(gate,))
    exec_tool = _make_exec_tool()
    reg.register(exec_tool)

    with workdir.bind(repo):
        short_res = await reg.execute("exec", {"command": "gh pr create --title 't' --body 'short summary'"})
        assert "Missing required PR body heading(s)" in str(short_res)

        attached_short = await reg.execute("exec", {"command": 'gh pr create --title "t" -b"short"'})
        assert "Missing required PR body heading(s)" in str(attached_short)

        stdin_res = await reg.execute("exec", {"command": "gh pr create --title 't' --body-file -"})
        assert "stdin" in str(stdin_res).lower()

        repo_flag_res = await reg.execute("exec", {"command": "gh -R owner/repo pr create --title 't' -b'short'"})
        assert "Missing required PR body heading(s)" in str(repo_flag_res)

        gh_exe_res = await reg.execute("exec", {"command": "gh.exe pr create --title 't' --body 'short'"})
        assert "Missing required PR body heading(s)" in str(gh_exe_res)

        pii_body = _valid_pr_body() + "\nLocal path: c:\\users\\alice\\secret\\repo\n"
        pii_file = repo / "pii_pr.md"
        pii_file.write_text(pii_body, encoding="utf-8")
        pii_res = await reg.execute("exec", {"command": "gh pr create --title 't' --body-file pii_pr.md"})
        assert "unredacted local home path" in str(pii_res)

        no_ui_file = repo / "no_ui_pr.md"
        no_ui_file.write_text(_valid_pr_body(include_ui_image=False, include_code_block=True), encoding="utf-8")
        no_ui_res = await reg.execute("exec", {"command": "gh pr create --title 't' --body-file no_ui_pr.md"})
        assert "visual evidence" in str(no_ui_res)

        no_log_file = repo / "no_log_pr.md"
        no_log_file.write_text(_valid_pr_body(include_ui_image=True, include_code_block=False), encoding="utf-8")
        no_log_res = await reg.execute("exec", {"command": "gh pr create --title 't' --body-file no_log_pr.md"})
        assert "fenced code block" in str(no_log_res)

        empty_fence_file = repo / "empty_fence_pr.md"
        empty_fence_file.write_text(_valid_pr_body(include_ui_image=True, empty_code_block=True), encoding="utf-8")
        empty_fence_res = await reg.execute("exec", {"command": "gh pr create --title 't' --body-file empty_fence_pr.md"})
        assert "fenced code block" in str(empty_fence_res)
        assert len(exec_tool.calls) == 0

        valid_file = repo / "valid_pr.md"
        valid_file.write_text(_valid_pr_body(include_ui_image=True, include_code_block=True), encoding="utf-8")
        ok_res = await reg.execute("exec", {"command": f"gh pr create --title 't' --body-file {valid_file}"})
        assert str(ok_res) == "executed"
        assert len(exec_tool.calls) == 1

        crlf_file = repo / "crlf_pr.md"
        crlf_file.write_bytes(_valid_pr_body(include_ui_image=True, include_code_block=True).replace("\n", "\r\n").encode("utf-8"))
        crlf_res = await reg.execute("exec", {"command": f"gh pr create --title 't' --body-file {crlf_file}"})
        assert str(crlf_res) == "executed"
        assert len(exec_tool.calls) == 2

        edit_title_only = await reg.execute("exec", {"command": "gh pr edit 9 --title 'new title'"})
        assert str(edit_title_only) == "executed"
        assert len(exec_tool.calls) == 3


@pytest.mark.asyncio
async def test_session_isolation_prevents_cross_session_skill_unlock() -> None:
    reg_holder: dict[str, ToolRegistry] = {}
    tracker = SkillReadTracker(
        session_key_provider=lambda: reg_holder["reg"].current_session_key() if "reg" in reg_holder else None
    )
    gate = SkillEnforcementGate(tracker)
    reg = ToolRegistry(builtin_gates=(gate,))
    reg_holder["reg"] = reg
    exec_tool = _make_exec_tool()
    read_skill_tool = _make_read_skill_tool()
    reg.register(exec_tool)
    reg.register(read_skill_tool)

    with reg.session_scope_for("cli:session-a"):
        await reg.execute("read_skill", {"skill_id": "local/ship"})
        allowed_a = await reg.execute("exec", {"command": "gh pr merge 1"})
        assert str(allowed_a) == "executed"

    with reg.session_scope_for("cli:session-b"):
        blocked_b = await reg.execute("exec", {"command": "gh pr merge 1"})
        assert "Error:" in str(blocked_b)
        assert 'read_skill("local/ship")' in str(blocked_b)

    assert len(exec_tool.calls) == 1


@pytest.mark.asyncio
async def test_env_escape_hatch_disables_skill_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DISABLE_ENV_VAR, "1")
    tracker = SkillReadTracker()
    gate = SkillEnforcementGate(tracker)
    reg = ToolRegistry(builtin_gates=(gate,))
    exec_tool = _make_exec_tool()
    reg.register(exec_tool)

    result = await reg.execute("exec", {"command": "gh pr create --title 't' --body 'short'"})
    assert str(result) == "executed"
    assert len(exec_tool.calls) == 1
