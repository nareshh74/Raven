"""Regression checks for Windows ``CREATE_NO_WINDOW`` subprocess enforcement."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from raven.acp_client import npx_fetch
from raven.agent.subagent import node_runtime
from raven.cli import serve_commands
from raven.updates import upgrade
from raven.utils import mirrors, office
from raven.utils.processes import windows_no_window_kwargs

_CREATE_NO_WINDOW = 0x08000000
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_DETACHED_PROCESS = 0x00000008

_SPAWN_ATTRS = frozenset(
    {
        "run",
        "Popen",
        "call",
        "check_call",
        "check_output",
        "create_subprocess_exec",
        "create_subprocess_shell",
        "subprocess_exec",
        "subprocess_shell",
    }
)
_ASYNC_SPAWN_ATTRS = frozenset(
    {
        "create_subprocess_exec",
        "create_subprocess_shell",
        "subprocess_exec",
        "subprocess_shell",
    }
)

# Call sites that intentionally run POSIX-only branches, inherit an interactive
# terminal, or open a visible desktop UI window/file manager on Windows.
_ALLOWED_VISIBLE_OR_POSIX_ONLY: set[tuple[str, str]] = {
    ("acp_client/client.py", "launch"),  # POSIX else branch (win32 uses windows.launch)
    ("cli/serve_commands.py", "_spawn_supervisor"),  # else branch (POSIX only)
    ("cli/serve_commands.py", "_supervise"),  # else branch (POSIX only)
    ("cli/serve_commands.py", "_run_foreground"),
    ("cli/tracing_commands.py", "_serve_foreground"),
    ("cli/tui_commands.py", "run_subprocess"),
    ("cli/tui_commands.py", "_spawn_with_rpc_socket"),
    ("rpc/methods/console.py", "_run_pick_dir"),  # non-Windows folder dialog
    ("rpc/methods/console.py", "_show_in_file_manager"),  # Explorer GUI
    ("updates/upgrade.py", "_handoff_upgrade"),  # CLI foreground handoff
    ("updates/upgrade.py", "spawn_detached_upgrade"),  # passes kwargs = windows_no_window_kwargs() on win32
    ("utils/processes.py", "_command_line_posix"),  # POSIX ps only
}


def test_windows_no_window_kwargs_windows_and_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("raven.utils.processes.sys.platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", _CREATE_NO_WINDOW, raising=False)
    monkeypatch.setattr(subprocess, "DETACHED_PROCESS", _DETACHED_PROCESS, raising=False)

    assert windows_no_window_kwargs() == {"creationflags": _CREATE_NO_WINDOW}
    assert windows_no_window_kwargs(_CREATE_NEW_PROCESS_GROUP) == {
        "creationflags": _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW,
    }
    assert windows_no_window_kwargs(_DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP) == {
        "creationflags": _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW,
    }

    monkeypatch.setattr("raven.utils.processes.sys.platform", "linux")
    assert windows_no_window_kwargs() == {}
    assert windows_no_window_kwargs(_CREATE_NEW_PROCESS_GROUP) == {}


def test_mirrors_npm_calls_pass_create_no_window_on_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("raven.utils.processes.sys.platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", _CREATE_NO_WINDOW, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _CREATE_NEW_PROCESS_GROUP, raising=False)
    monkeypatch.setattr(mirrors.shutil, "which", lambda name, **kw: f"C:/bin/{name}.cmd")

    run_calls: list[dict] = []

    def _fake_run(argv, **kwargs):
        run_calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout=b"C:\\cache\n", stderr=b"")

    monkeypatch.setattr(mirrors.subprocess, "run", _fake_run)
    assert mirrors._npm_config({}, None, ("cache",)) == {"cache": "C:\\cache"}
    assert run_calls[-1]["creationflags"] & _CREATE_NO_WINDOW

    popen_calls: list[dict] = []

    class _FakeProc:
        pid = 4321
        returncode = 0

        def communicate(self, timeout=None):
            return b"", b""

        def kill(self):
            pass

    def _fake_popen(argv, **kwargs):
        popen_calls.append(kwargs)
        return _FakeProc()

    monkeypatch.setattr(mirrors.subprocess, "Popen", _fake_popen)
    assert mirrors._npm_install(tmp_path, "install", {}, None) is True
    assert popen_calls[-1]["creationflags"] & _CREATE_NO_WINDOW
    assert popen_calls[-1]["creationflags"] & _CREATE_NEW_PROCESS_GROUP

    monkeypatch.setattr(mirrors.os, "name", "nt")
    mirrors._end_group(_FakeProc())
    assert run_calls[-1]["creationflags"] & _CREATE_NO_WINDOW


def test_npx_fetch_and_node_runtime_pass_create_no_window_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("raven.utils.processes.sys.platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", _CREATE_NO_WINDOW, raising=False)

    npx_calls: list[dict] = []
    monkeypatch.setattr(npx_fetch.shutil, "which", lambda name, **kw: "C:/nodejs/npm.cmd")
    monkeypatch.setattr(
        "raven.agent.subagent.backends.env.resolve_program",
        lambda argv, env, **kw: argv,
    )

    def _fake_npx_run(argv, **kwargs):
        npx_calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout="C:/npm-cache\n", stderr="")

    monkeypatch.setattr(npx_fetch.subprocess, "run", _fake_npx_run)
    assert npx_fetch._ask_npm_for_its_cache({"PATH": "C:/nodejs"}) == Path("C:/npm-cache")
    assert npx_calls[-1]["creationflags"] & _CREATE_NO_WINDOW

    node_calls: list[dict] = []

    def _fake_node_run(argv, **kwargs):
        node_calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout="v22.15.0\n", stderr="")

    monkeypatch.setattr(node_runtime.subprocess, "run", _fake_node_run)
    assert node_runtime._version_of("C:/nodejs/node.exe") == (22, 15, 0)
    assert node_calls[-1]["creationflags"] & _CREATE_NO_WINDOW


def test_office_preserves_process_group_with_create_no_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("raven.utils.processes.sys.platform", "win32")
    monkeypatch.setattr(office.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", _CREATE_NO_WINDOW, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _CREATE_NEW_PROCESS_GROUP, raising=False)

    captured: list[dict] = []
    fake_proc = MagicMock()
    fake_proc.communicate.return_value = ("ok", "")
    fake_proc.returncode = 0

    def _fake_popen(argv, **kwargs):
        captured.append(kwargs)
        return fake_proc

    monkeypatch.setattr(office.subprocess, "Popen", _fake_popen)
    rc, out, _ = office._run(["soffice", "--headless"], timeout_s=5.0)
    assert (rc, out) == (0, "ok")
    assert captured[-1]["creationflags"] == (_CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW)


def test_serve_supervisor_uses_create_no_window_without_detached_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("raven.utils.processes.sys.platform", "win32")
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", _CREATE_NO_WINDOW, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _CREATE_NEW_PROCESS_GROUP, raising=False)
    monkeypatch.setattr(subprocess, "DETACHED_PROCESS", _DETACHED_PROCESS, raising=False)
    monkeypatch.setattr(serve_commands, "_web_log_path", lambda: tmp_path / "web.log")

    captured: list[dict] = []
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: captured.append(kw))
    serve_commands._spawn_supervisor(18999)

    flags = captured[-1]["creationflags"]
    assert flags == (_CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW)
    assert not (flags & _DETACHED_PROCESS)


def test_upgrade_detached_vs_foreground_no_window_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("raven.utils.processes.sys.platform", "win32")
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", _CREATE_NO_WINDOW, raising=False)

    helper_ns: dict[str, object] = {}
    exec(compile(upgrade._UPGRADE_HELPER_SOURCE, "upgrade_helper", "exec"), helper_ns)
    no_window_kwargs = helper_ns["_no_window_kwargs"]
    assert callable(no_window_kwargs)

    monkeypatch.delenv("RAVEN_UPGRADE_DETACHED", raising=False)
    assert no_window_kwargs() == {"creationflags": _CREATE_NO_WINDOW}
    assert no_window_kwargs(detached_only=True) == {}

    monkeypatch.setenv("RAVEN_UPGRADE_DETACHED", "1")
    assert no_window_kwargs(detached_only=True) == {"creationflags": _CREATE_NO_WINDOW}

    fake_uv = tmp_path / "uv.exe"
    fake_py = tmp_path / "python.exe"
    fake_uv.write_text("", encoding="utf-8")
    fake_py.write_text("", encoding="utf-8")
    plan = upgrade.UpgradePlan(
        current_version="0.1.0",
        release=upgrade.ReleaseInfo(version="0.2.0", wheel_url="https://example.invalid/raven.whl"),
        target=upgrade.ToolInstallTarget(tool_dir=tmp_path / "tools", bin_dir=tmp_path / "bin"),
    )
    monkeypatch.setattr(upgrade.shutil, "which", lambda name: str(fake_uv))
    monkeypatch.setattr(upgrade.sys, "_base_executable", str(fake_py), raising=False)
    monkeypatch.setattr(upgrade._install_guard, "write_marker", lambda **kw: tmp_path / "marker.json")
    monkeypatch.setattr(upgrade, "_hand_over_system_ca", lambda env: None)
    monkeypatch.setattr(upgrade, "_sandbox_sdk_installed", lambda: False)

    captured: list[dict] = []
    monkeypatch.setattr(upgrade.subprocess, "Popen", lambda argv, **kw: captured.append(kw))
    upgrade.spawn_detached_upgrade(plan, parent_pid=1234)
    assert captured[-1]["creationflags"] == _CREATE_NO_WINDOW
    assert captured[-1]["env"]["RAVEN_UPGRADE_DETACHED"] == "1"


def _enclosing_functions(tree: ast.AST) -> dict[int, str]:
    by_line: dict[int, str] = {}

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.stack.append(node.name)
            for child in ast.walk(node):
                if hasattr(child, "lineno"):
                    by_line.setdefault(child.lineno, node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

    _Visitor().visit(tree)
    return by_line


def test_all_background_subprocess_spawns_enforce_create_no_window() -> None:
    raven_root = Path(__file__).resolve().parent.parent / "raven"
    uncovered: list[str] = []

    for path in sorted(raven_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "subprocess" not in text and "_sp." not in text:
            continue
        tree = ast.parse(text, filename=str(path))
        fn_by_line = _enclosing_functions(tree)
        rel = path.relative_to(raven_root).as_posix()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            spawn_name: str | None = None
            if isinstance(fn, ast.Attribute) and fn.attr in _SPAWN_ATTRS:
                if fn.attr in _ASYNC_SPAWN_ATTRS:
                    spawn_name = fn.attr
                elif isinstance(fn.value, ast.Name) and fn.value.id in {"subprocess", "_sp"}:
                    spawn_name = f"{fn.value.id}.{fn.attr}"
            elif isinstance(fn, ast.Attribute) and fn.attr == "to_thread" and node.args:
                arg0 = node.args[0]
                if (
                    isinstance(arg0, ast.Attribute)
                    and isinstance(arg0.value, ast.Name)
                    and arg0.value.id == "subprocess"
                    and arg0.attr in _SPAWN_ATTRS
                ):
                    spawn_name = f"to_thread(subprocess.{arg0.attr})"
            if spawn_name is None:
                continue

            enforces = any(
                (kw.arg == "creationflags" and "CREATE_NO_WINDOW" in ast.unparse(kw.value))
                or (
                    kw.arg is None
                    and any(
                        token in ast.unparse(kw.value)
                        for token in ("windows_no_window_kwargs", "_no_window_kwargs")
                    )
                )
                for kw in node.keywords
            )
            if enforces:
                continue

            enclosing = fn_by_line.get(node.lineno, "<module>")
            if (rel, enclosing) in _ALLOWED_VISIBLE_OR_POSIX_ONLY:
                continue
            uncovered.append(f"{rel}:{node.lineno} ({enclosing}) {spawn_name}")

    assert not uncovered, "Subprocess spawns missing CREATE_NO_WINDOW:\n" + "\n".join(uncovered)


def test_no_detached_process_combined_with_create_no_window() -> None:
    raven_root = Path(__file__).resolve().parent.parent / "raven"
    conflicts: list[str] = []

    for path in sorted(raven_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "DETACHED_PROCESS" not in text:
            continue
        tree = ast.parse(text, filename=str(path))
        rel = path.relative_to(raven_root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "creationflags":
                        src = ast.unparse(kw.value)
                        if "DETACHED_PROCESS" in src and "CREATE_NO_WINDOW" in src:
                            conflicts.append(f"{rel}:{node.lineno}: {src}")

    assert not conflicts, "DETACHED_PROCESS combined with CREATE_NO_WINDOW:\n" + "\n".join(conflicts)
