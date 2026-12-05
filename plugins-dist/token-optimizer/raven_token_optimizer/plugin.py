"""Native Raven plugin integrating alexgreensh/token-optimizer (tool, ToolGate, AgentHook)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from raven.agent import workdir as raven_workdir
from raven.contracts.tool import Tool, ToolResult

from raven_token_optimizer.gate import (
    SessionOptimizationTracker,
    TokenOptimizerToolGate,
    get_shared_tracker,
)
from raven_token_optimizer.hook import TokenOptimizerHook
from raven_token_optimizer.sync import (
    resolve_ledger_db_path,
    resolve_sessions_dir,
    resolve_telemetry_dir,
    resolve_trends_db_path,
    summarize_raven_costs,
    sync_raven_to_trends,
)

DEFAULT_MEASURE_CANDIDATES = (
    Path.home() / ".raven" / "workspace" / "skills" / "token-optimizer" / "scripts" / "measure.py",
    Path.home()
    / ".claude"
    / "plugins"
    / "marketplaces"
    / "alexgreensh-token-optimizer"
    / "skills"
    / "token-optimizer"
    / "scripts"
    / "measure.py",
    Path("C:/learn/tools/token-optimizer/skills/token-optimizer/scripts/measure.py"),
    Path.home() / ".claude" / "token-optimizer" / "skills" / "token-optimizer" / "scripts" / "measure.py",
)

DEFAULT_CLAUDE_CACHE_ROOT = (
    Path.home() / ".claude" / "plugins" / "cache" / "alexgreensh-token-optimizer" / "token-optimizer"
)
DEFAULT_DASHBOARD_URL = "http://127.0.0.1:24842"

SUPPORTED_RUNTIMES = frozenset(
    {
        "antigravity",
        "claude",
        "codex",
        "copilot",
        "cursor",
        "devin",
        "grok",
        "hermes",
        "opencode",
    }
)

MEASURE_CLI_ACTIONS = (
    "report",
    "scan",
    "quick",
    "doctor",
    "health",
    "trends",
    "coach",
    "drift",
    "codex-doctor",
    "copilot-doctor",
    "hermes-doctor",
    "hermes-summary",
)

RAVEN_NATIVE_ACTIONS = (
    "sync-raven",
    "session-cost",
    "dashboard",
)

SUPPORTED_ACTIONS = MEASURE_CLI_ACTIONS + RAVEN_NATIVE_ACTIONS

_SEMVER_PART_RE = re.compile(r"\d+")


def _semver_sort_key(version_name: str) -> tuple[int, ...]:
    nums = [int(tok) for tok in _SEMVER_PART_RE.findall(version_name)]
    return tuple(nums) if nums else (0,)


def _discover_highest_cached_measure(cache_root: Path | None = None) -> Path | None:
    """Return measure.py from the highest semver directory under Claude's plugin cache."""
    root = cache_root if cache_root is not None else DEFAULT_CLAUDE_CACHE_ROOT
    if not root.is_dir():
        return None
    matches: list[tuple[tuple[int, ...], Path]] = []
    try:
        for child in root.iterdir():
            if not child.is_dir():
                continue
            candidate = child / "skills" / "token-optimizer" / "scripts" / "measure.py"
            if candidate.is_file():
                matches.append((_semver_sort_key(child.name), candidate))
    except OSError:
        return None
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[0][1]


def resolve_measure_script(
    configured_path: str | Path | None = None,
    *,
    cache_root: Path | None = None,
) -> Path | None:
    """Resolve Token Optimizer measure.py script path across config, env, cache, and defaults."""
    candidates: list[Path] = []
    if configured_path:
        candidates.append(Path(configured_path).expanduser())
    env_override = os.environ.get("TOKEN_OPTIMIZER_MEASURE_SCRIPT", "").strip()
    if env_override:
        candidates.append(Path(env_override).expanduser())
    cached = _discover_highest_cached_measure(cache_root=cache_root)
    if cached is not None:
        candidates.append(cached)
    candidates.extend(DEFAULT_MEASURE_CANDIDATES)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _resolve_cwd(project_path: str | None = None) -> str:
    if isinstance(project_path, str) and project_path.strip():
        target = Path(project_path).expanduser()
        if target.is_dir():
            return str(target)
    bound = raven_workdir.current()
    if bound is not None and Path(bound).is_dir():
        return str(bound)
    env_dir = os.environ.get("RAVEN_WORKDIR", "").strip()
    if env_dir and Path(env_dir).is_dir():
        return env_dir
    return os.getcwd()


def _normalize_runtime(runtime: str | None, default_runtime: str | None = None) -> str | None:
    raw = (runtime or default_runtime or "").strip().lower()
    if not raw or raw == "auto":
        return None
    if raw not in SUPPORTED_RUNTIMES:
        raise ValueError(
            f"Unsupported runtime {raw!r}; choose one of: {', '.join(sorted(SUPPORTED_RUNTIMES))}"
        )
    return raw


def build_measure_command(
    script_path: Path,
    *,
    action: str = "report",
    runtime: str | None = None,
    as_json: bool = False,
    days: int | None = None,
    context_size: int | None = None,
    extra_args: list[str] | None = None,
    python_executable: str | None = None,
) -> list[str]:
    """Construct measure.py CLI argv list."""
    act = (action or "report").strip().lower()
    if act not in MEASURE_CLI_ACTIONS:
        raise ValueError(
            f"Unsupported action {act!r}; choose one of: {', '.join(MEASURE_CLI_ACTIONS)}"
        )

    subcommand = "quick" if act == "scan" else act
    if subcommand == "doctor" and runtime == "hermes":
        subcommand = "hermes-doctor"
    elif subcommand == "doctor" and runtime == "copilot":
        subcommand = "copilot-doctor"

    cmd: list[str] = [python_executable or sys.executable, str(script_path)]
    if runtime:
        cmd.extend(["--runtime", runtime])
    if context_size is not None and int(context_size) > 0:
        cmd.extend(["--context-size", str(int(context_size))])
    cmd.append(subcommand)
    if as_json and subcommand in {
        "quick",
        "doctor",
        "codex-doctor",
        "copilot-doctor",
        "hermes-doctor",
        "trends",
        "coach",
    }:
        cmd.append("--json")
    if days is not None and int(days) > 0 and subcommand == "trends":
        cmd.extend(["--days", str(int(days))])
    if extra_args:
        for arg in extra_args:
            if isinstance(arg, str) and arg.strip():
                cmd.append(arg.strip())
    return cmd


def _run_subprocess(cmd: list[str], cwd: str, timeout: float = 110.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _check_dashboard(
    base_url: str = DEFAULT_DASHBOARD_URL,
    *,
    regenerate: bool = False,
    days: int | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Query the live Token Optimizer dashboard daemon health endpoint and optionally trigger regenerate."""
    root = base_url.rstrip("/")
    health_url = f"{root}/api/health"
    info: dict[str, Any] = {
        "ok": False,
        "url": root,
        "health_url": health_url,
        "reachable": False,
    }
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            info["http_status"] = getattr(resp, "status", 200)
            info["reachable"] = True
            try:
                info["health"] = json.loads(raw)
            except ValueError:
                info["health"] = {"raw": raw}
            info["ok"] = True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        info["error"] = f"Dashboard daemon not reachable at {health_url}: {exc}"
        return info

    if regenerate:
        regen_url = f"{root}/api/regenerate"
        body_payload: dict[str, Any] = {}
        if days is not None and int(days) > 0:
            body_payload["days"] = int(days)
        data = json.dumps(body_payload).encode("utf-8")
        try:
            regen_req = urllib.request.Request(
                regen_url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(regen_req, timeout=max(timeout, 15.0)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                try:
                    info["regenerate"] = json.loads(raw)
                except ValueError:
                    info["regenerate"] = {"raw": raw}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            info["regenerate"] = {"ok": False, "error": str(exc)}
    return info


class TokenOptimizerTool(Tool):
    """Native Raven tool exposing Token Optimizer diagnostics, sync, cost, and dashboard."""

    timeout_seconds = 120.0

    def __init__(
        self,
        *,
        measure_script: str | Path | None = None,
        default_runtime: str | None = None,
        trends_db_path: str | Path | None = None,
        ledger_db_path: str | Path | None = None,
        telemetry_dir: str | Path | None = None,
        sessions_dir: str | Path | None = None,
        dashboard_url: str | None = None,
        include_topic: bool = False,
    ) -> None:
        self._include_topic = bool(include_topic)
        self._configured_script = measure_script
        self._default_runtime = default_runtime
        self._trends_db_path = Path(trends_db_path).expanduser() if trends_db_path else None
        self._ledger_db_path = Path(ledger_db_path).expanduser() if ledger_db_path else None
        self._telemetry_dir = Path(telemetry_dir).expanduser() if telemetry_dir else None
        self._sessions_dir = Path(sessions_dir).expanduser() if sessions_dir else None
        self._dashboard_url = (dashboard_url or DEFAULT_DASHBOARD_URL).strip()

    @property
    def name(self) -> str:
        return "token_optimizer"

    @property
    def description(self) -> str:
        return (
            "Run Token Optimizer diagnostics, quick overhead scans, full token reports, "
            "doctor health checks, usage trends across runtimes (claude, codex, copilot, "
            "hermes, etc.), sync Raven telemetry to trends.db ('sync-raven'), summarize "
            "Raven session/date costs ('session-cost'), or check/regenerate the live "
            "dashboard ('dashboard')."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": (
                        "Action to run: 'report', 'scan'/'quick', 'doctor', 'health', 'trends', "
                        "'coach', 'drift', 'codex-doctor', 'copilot-doctor', 'hermes-doctor', "
                        "'hermes-summary', 'sync-raven' (roll up Raven sessions into trends.db), "
                        "'session-cost' (summarize Raven session/date costs), 'dashboard' "
                        "(check live :24842 dashboard health & optionally regenerate)."
                    ),
                },
                "runtime": {
                    "type": "string",
                    "description": (
                        "Optional target runtime (e.g. 'claude', 'codex', 'copilot', 'hermes'). "
                        "Defaults to auto-detection or configured default_runtime."
                    ),
                },
                "project_path": {
                    "type": "string",
                    "description": "Optional project directory to run scan/check against.",
                },
                "as_json": {
                    "type": "boolean",
                    "description": "Return machine-readable JSON output when supported by the action.",
                },
                "days": {
                    "type": "integer",
                    "description": "Optional day window for 'trends', 'sync-raven', 'session-cost', or 'dashboard'.",
                },
                "context_size": {
                    "type": "integer",
                    "description": "Optional context window size override in tokens (e.g. 1000000).",
                },
                "session_key": {
                    "type": "string",
                    "description": "Optional Raven session_key filter for 'session-cost'.",
                },
                "regenerate": {
                    "type": "boolean",
                    "description": "For action='dashboard', also trigger POST /api/regenerate.",
                },
            },
            "required": ["action"],
        }

    async def execute(
        self,
        action: str = "report",
        runtime: str | None = None,
        project_path: str | None = None,
        as_json: bool = False,
        days: int | None = None,
        context_size: int | None = None,
        session_key: str | None = None,
        regenerate: bool = False,
        **_: Any,
    ) -> str | ToolResult:
        act = (action or "report").strip().lower()
        if act == "sync-raven":
            try:
                summary = await asyncio.to_thread(
                    sync_raven_to_trends,
                    telemetry_dir=self._telemetry_dir or resolve_telemetry_dir(),
                    sessions_dir=self._sessions_dir or resolve_sessions_dir(),
                    trends_db_path=self._trends_db_path or resolve_trends_db_path(),
                    ledger_db_path=self._ledger_db_path or resolve_ledger_db_path(),
                    days=days,
                    create_trends_if_missing=True,
                    include_topic=self._include_topic,
                )
            except Exception as exc:
                return ToolResult(model_text=f"Error syncing Raven telemetry: {exc}", ok=False)
            return ToolResult(
                model_text=json.dumps(summary, indent=2),
                display_text=(
                    f"token_optimizer sync-raven: {summary['sessions_scanned']} sessions "
                    f"(+{summary['inserted']} new, ~{summary['updated']} updated, "
                    f"{summary['savings_events_synced']} savings)"
                ),
                ok=True,
            )

        if act == "session-cost":
            try:
                summary = await asyncio.to_thread(
                    summarize_raven_costs,
                    telemetry_dir=self._telemetry_dir or resolve_telemetry_dir(),
                    sessions_dir=self._sessions_dir or resolve_sessions_dir(),
                    days=days,
                    session_key=session_key,
                )
            except Exception as exc:
                return ToolResult(model_text=f"Error summarizing Raven costs: {exc}", ok=False)
            totals = summary["totals"]
            return ToolResult(
                model_text=json.dumps(summary, indent=2),
                display_text=(
                    f"token_optimizer session-cost: {totals['sessions']} sessions, "
                    f"{totals['input_tokens']:,} in / {totals['output_tokens']:,} out, "
                    f"${totals['cost_usd']:.4f}"
                ),
                ok=True,
            )

        if act == "dashboard":
            info = await asyncio.to_thread(
                _check_dashboard,
                self._dashboard_url,
                regenerate=bool(regenerate),
                days=days,
            )
            return ToolResult(
                model_text=json.dumps(info, indent=2),
                display_text=f"token_optimizer dashboard ({info['url']}): {'online' if info['ok'] else 'offline'}",
                ok=bool(info["ok"]),
            )

        script = resolve_measure_script(self._configured_script)
        if script is None:
            return ToolResult(
                model_text=(
                    "Error: Token Optimizer measure.py was not found. Configure "
                    "plugins.config['token-optimizer'].measure_script or set "
                    "TOKEN_OPTIMIZER_MEASURE_SCRIPT."
                ),
                ok=False,
            )

        try:
            resolved_runtime = _normalize_runtime(runtime, self._default_runtime)
            cmd = build_measure_command(
                script,
                action=act,
                runtime=resolved_runtime,
                as_json=bool(as_json),
                days=days,
                context_size=context_size,
            )
        except ValueError as exc:
            return ToolResult(model_text=f"Error: {exc}", ok=False)

        cwd = _resolve_cwd(project_path)
        try:
            proc = await asyncio.to_thread(_run_subprocess, cmd, cwd)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return ToolResult(
                model_text=f"Error running TokenOptimizer ({act}): {exc}",
                ok=False,
            )

        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        output_parts = [p for p in (stdout, stderr) if p]
        combined = "\n".join(output_parts) if output_parts else f"TokenOptimizer ({act}) produced no output."

        # Doctor commands return exit code 1 when a check has FAIL status,
        # while still emitting valid diagnostic output. Treat non-empty doctor output as ok.
        is_doctor = act in {"doctor", "codex-doctor", "copilot-doctor", "hermes-doctor"}
        ok = proc.returncode == 0 or (is_doctor and bool(stdout))
        return ToolResult(
            model_text=combined,
            display_text=f"token_optimizer {act}" + (f" ({resolved_runtime})" if resolved_runtime else ""),
            ok=ok,
        )


def _tracker_from_ctx(ctx: Any) -> SessionOptimizationTracker:
    raw_cfg = getattr(ctx, "config", None)
    cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
    services = getattr(ctx, "services", None)
    workspace = getattr(services, "workspace", None)
    scope = str(workspace) if workspace is not None else "default"
    trends_db = cfg.get("trends_db_path")
    ledger_db = cfg.get("ledger_db_path")
    min_bytes = int(cfg.get("read_dedup_min_bytes", 1024))
    tracker = get_shared_tracker(
        scope_key=scope,
        min_dedup_bytes=min_bytes,
        trends_db_path=Path(trends_db).expanduser() if trends_db else None,
        ledger_db_path=Path(ledger_db).expanduser() if ledger_db else None,
        enable_read_dedup=bool(cfg.get("read_dedup_enabled", True)),
        enable_mcp_refetch_guard=bool(cfg.get("mcp_refetch_guard_enabled", True)),
    )
    tracker.set_mcp_servers(cfg.get("mcp_servers") or _host_mcp_servers(ctx))
    return tracker


def _host_mcp_servers(ctx: Any = None) -> tuple[str, ...]:
    """Configured host `tools.mcp_servers` names, so `mcp_<server>_<tool>` splits authoritatively."""
    ctx_tools = getattr(getattr(ctx, "config", None), "tools", None)
    ctx_servers = getattr(ctx_tools, "mcp_servers", None)
    if ctx_servers is not None:
        return tuple(ctx_servers)
    try:
        from raven.config.loader import load_config_cached

        return tuple(load_config_cached().tools.mcp_servers)
    except Exception:  # fail open: gate falls back to heuristic splitting
        return ()


def make_tool(ctx: Any) -> Tool | None:
    """Plugin tool-factory entry point (manifest `contributes.tools`)."""
    cfg = getattr(ctx, "config", None) or {}
    if cfg.get("enabled") is False:
        return None
    measure_script = cfg.get("measure_script")
    default_runtime = cfg.get("default_runtime")
    # Always register: sync-raven/session-cost/dashboard need no measure.py; the
    # measure.py-backed actions return a clear error at call time when it is absent.
    return TokenOptimizerTool(
        include_topic=bool(cfg.get("include_topic", False)),
        measure_script=measure_script,
        default_runtime=default_runtime,
        trends_db_path=cfg.get("trends_db_path"),
        ledger_db_path=cfg.get("ledger_db_path"),
        telemetry_dir=cfg.get("telemetry_dir"),
        sessions_dir=cfg.get("sessions_dir"),
        dashboard_url=cfg.get("dashboard_url"),
    )


def make_tool_gate(ctx: Any) -> TokenOptimizerToolGate | None:
    """Plugin tool-gate factory entry point (manifest `contributes.tool_gates`)."""
    cfg = getattr(ctx, "config", None) or {}
    if cfg.get("enabled") is False or cfg.get("tool_gate_enabled") is False:
        return None
    tracker = _tracker_from_ctx(ctx)
    return TokenOptimizerToolGate(tracker)


def make_hook(ctx: Any) -> TokenOptimizerHook | None:
    """Plugin lifecycle-hook factory entry point (manifest `contributes.hooks`)."""
    cfg = getattr(ctx, "config", None) or {}
    if cfg.get("enabled") is False or cfg.get("hook_enabled") is False:
        return None
    tracker = _tracker_from_ctx(ctx)
    trends_db = cfg.get("trends_db_path")
    ledger_db = cfg.get("ledger_db_path")
    telemetry_dir = cfg.get("telemetry_dir")
    sessions_dir = cfg.get("sessions_dir")
    return TokenOptimizerHook(
        tracker,
        trends_db_path=Path(trends_db).expanduser() if trends_db else None,
        ledger_db_path=Path(ledger_db).expanduser() if ledger_db else None,
        telemetry_dir=Path(telemetry_dir).expanduser() if telemetry_dir else None,
        sessions_dir=Path(sessions_dir).expanduser() if sessions_dir else None,
        sync_on_send=bool(cfg.get("sync_on_send", True)),
        include_topic=bool(cfg.get("include_topic", False)),
        sync_interval_seconds=float(cfg.get("sync_interval_seconds", 30.0)),
    )


def register(ctx: Any) -> Tool | None:
    """Entry-point callable; manifest factory owns Raven activation."""
    return make_tool(ctx)


__all__ = [
    "DEFAULT_CLAUDE_CACHE_ROOT",
    "DEFAULT_DASHBOARD_URL",
    "DEFAULT_MEASURE_CANDIDATES",
    "MEASURE_CLI_ACTIONS",
    "RAVEN_NATIVE_ACTIONS",
    "SUPPORTED_ACTIONS",
    "SUPPORTED_RUNTIMES",
    "SessionOptimizationTracker",
    "TokenOptimizerHook",
    "TokenOptimizerTool",
    "TokenOptimizerToolGate",
    "build_measure_command",
    "make_hook",
    "make_tool",
    "make_tool_gate",
    "register",
    "resolve_measure_script",
]
