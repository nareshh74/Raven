"""Unit and integration tests for the raven-token-optimizer plugin."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from raven.agent.tools.registry import ToolRegistry  # noqa: E402
from raven.contracts.loop_hooks import AgentHookContext  # noqa: E402
from raven.contracts.tool import Tool, ToolResult  # noqa: E402
from raven.contracts.tool_gate import ToolGate  # noqa: E402
from raven.plugins.context import ServiceLocator  # noqa: E402
from raven.plugins.discover import DiscoveredPlugin, ManifestOrigin  # noqa: E402
from raven.plugins.manifest import PluginManifest  # noqa: E402
from raven.plugins.registry import PluginRegistry  # noqa: E402
from raven.token_wise import usage_context  # noqa: E402
from raven_token_optimizer.gate import (  # noqa: E402
    SessionOptimizationTracker,
    TokenOptimizerToolGate,
    reset_shared_trackers,
)
from raven_token_optimizer.hook import TokenOptimizerHook  # noqa: E402
from raven_token_optimizer.plugin import (  # noqa: E402
    TokenOptimizerTool,
    build_measure_command,
    make_hook,
    make_tool,
    make_tool_gate,
    resolve_measure_script,
)
from raven_token_optimizer.sync import (  # noqa: E402
    record_savings_event,
    summarize_raven_costs,
    sync_raven_to_trends,
)


@pytest.fixture(autouse=True)
def _clean_shared_trackers() -> None:
    reset_shared_trackers()


# ---------------------------------------------------------------------------
# Manifest & registry activation
# ---------------------------------------------------------------------------


def test_manifest_parses_and_activates_all_contributions(tmp_path: Path) -> None:
    manifest_path = PLUGIN_ROOT / "raven_token_optimizer" / "raven-plugin.toml"
    manifest = PluginManifest.from_toml_path(manifest_path)
    assert manifest.id == "token-optimizer"
    assert manifest.version == "0.2.0"
    assert [t.name for t in manifest.contributes.tools] == ["token_optimizer"]
    assert [g.name for g in manifest.contributes.tool_gates] == ["token_optimizer_gate"]
    assert [h.name for h in manifest.contributes.hooks] == ["token_optimizer_hook"]

    registry = PluginRegistry()
    registry.activate(
        [
            DiscoveredPlugin(
                manifest=manifest,
                source=ManifestOrigin.PROJECT,
                location=manifest_path,
            )
        ]
    )
    assert "token-optimizer" in registry.activated_ids()
    assert "token_optimizer" in registry.tool_names()
    assert "token_optimizer_gate" in registry.tool_gate_names()
    assert "token_optimizer_hook" in registry.hook_names()
    assert registry.tool_plugin_id("token_optimizer") == "token-optimizer"

    services = ServiceLocator(workspace=tmp_path, user_id="test", agent_id="raven")
    gate = registry.build_tool_gate(
        "token_optimizer_gate",
        config={"enabled": True, "trends_db_path": str(tmp_path / "trends.db")},
        services=services,
    )
    hook = registry.build_hook(
        "token_optimizer_hook",
        config={"enabled": True, "trends_db_path": str(tmp_path / "trends.db")},
        services=services,
    )
    assert isinstance(gate, TokenOptimizerToolGate)
    assert isinstance(gate, ToolGate)
    assert isinstance(hook, TokenOptimizerHook)
    # ToolGate and Hook share the same workspace-scoped SessionOptimizationTracker
    assert gate.tracker is hook._tracker


# ---------------------------------------------------------------------------
# resolve_measure_script discovery (highest semver cache + candidates)
# ---------------------------------------------------------------------------


def test_resolve_measure_script_picks_highest_semver_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_root = tmp_path / "cache" / "token-optimizer"
    for ver in ("5.9.1", "5.13.75", "5.13.9", "5.2.0"):
        p = cache_root / ver / "skills" / "token-optimizer" / "scripts" / "measure.py"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {ver}\n", encoding="utf-8")

    monkeypatch.delenv("TOKEN_OPTIMIZER_MEASURE_SCRIPT", raising=False)
    monkeypatch.setattr("raven_token_optimizer.plugin.DEFAULT_MEASURE_CANDIDATES", ())
    resolved = resolve_measure_script(cache_root=cache_root)
    assert resolved is not None
    assert "5.13.75" in str(resolved)


def test_resolve_measure_script_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configured = tmp_path / "configured_measure.py"
    env_script = tmp_path / "env_measure.py"
    fallback = tmp_path / "fallback_measure.py"
    for p in (configured, env_script, fallback):
        p.write_text("print('ok')\n", encoding="utf-8")

    monkeypatch.setattr("raven_token_optimizer.plugin.DEFAULT_MEASURE_CANDIDATES", (fallback,))
    monkeypatch.setenv("TOKEN_OPTIMIZER_MEASURE_SCRIPT", str(env_script))

    assert resolve_measure_script(configured, cache_root=tmp_path / "empty") == configured
    assert resolve_measure_script(None, cache_root=tmp_path / "empty") == env_script
    monkeypatch.delenv("TOKEN_OPTIMIZER_MEASURE_SCRIPT", raising=False)
    assert resolve_measure_script(None, cache_root=tmp_path / "empty") == fallback


# ---------------------------------------------------------------------------
# Existing CLI command builder & factories
# ---------------------------------------------------------------------------


def test_build_measure_command_variants(tmp_path: Path) -> None:
    fake_script = tmp_path / "measure.py"
    fake_script.write_text("print('ok')\n", encoding="utf-8")

    cmd_scan = build_measure_command(
        fake_script,
        action="scan",
        runtime="claude",
        as_json=True,
        context_size=1000000,
        python_executable="python",
    )
    assert cmd_scan == [
        "python",
        str(fake_script),
        "--runtime",
        "claude",
        "--context-size",
        "1000000",
        "quick",
        "--json",
    ]

    cmd_hermes_doc = build_measure_command(
        fake_script,
        action="doctor",
        runtime="hermes",
        as_json=True,
        python_executable="python",
    )
    assert cmd_hermes_doc == [
        "python",
        str(fake_script),
        "--runtime",
        "hermes",
        "hermes-doctor",
        "--json",
    ]

    cmd_trends = build_measure_command(
        fake_script,
        action="trends",
        days=14,
        as_json=True,
        python_executable="python",
    )
    assert cmd_trends == [
        "python",
        str(fake_script),
        "trends",
        "--json",
        "--days",
        "14",
    ]


def test_build_measure_command_rejects_unknown_action(tmp_path: Path) -> None:
    fake_script = tmp_path / "measure.py"
    fake_script.write_text("print('ok')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported action"):
        build_measure_command(fake_script, action="rm-rf")


def test_gate_uses_host_mcp_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    import raven.config.loader as loader

    host = SimpleNamespace(tools=SimpleNamespace(mcp_servers={"my_search": object()}))
    monkeypatch.setattr(loader, "load_config_cached", lambda: host)
    ctx = SimpleNamespace(config={"enabled": True}, services=SimpleNamespace(workspace="ws-mcp-wiring"))
    gate = make_tool_gate(ctx)
    assert gate is not None
    assert gate.tracker._mcp_servers == frozenset({"my_search"})


def test_factories_respect_enabled_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_script = tmp_path / "measure.py"
    fake_script.write_text("print('ok')\n", encoding="utf-8")

    disabled_ctx = SimpleNamespace(config={"enabled": False, "measure_script": str(fake_script)})
    assert make_tool(disabled_ctx) is None
    assert make_tool_gate(disabled_ctx) is None
    assert make_hook(disabled_ctx) is None

    enabled_ctx = SimpleNamespace(config={"enabled": True, "measure_script": str(fake_script)})
    tool = make_tool(enabled_ctx)
    assert isinstance(tool, TokenOptimizerTool)
    assert tool.name == "token_optimizer"

    monkeypatch.setattr("raven_token_optimizer.plugin.DEFAULT_MEASURE_CANDIDATES", ())
    monkeypatch.setattr("raven_token_optimizer.plugin.DEFAULT_CLAUDE_CACHE_ROOT", tmp_path / "none")
    monkeypatch.delenv("TOKEN_OPTIMIZER_MEASURE_SCRIPT", raising=False)
    missing_ctx = SimpleNamespace(config={"enabled": True, "measure_script": str(tmp_path / "missing.py")})
    assert isinstance(make_tool(missing_ctx), TokenOptimizerTool)


# ---------------------------------------------------------------------------
# ToolGate: read-dedup, ranged passthrough, edit/exec invalidation, MCP guard, fail-open
# ---------------------------------------------------------------------------


class _FakeReadTool(Tool):
    def __init__(self) -> None:
        self.calls: list[dict] = []

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "fake read_file"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        }

    async def execute(self, path: str, offset: int | None = None, limit: int | None = None, **_: object) -> ToolResult:
        self.calls.append({"path": path, "offset": offset, "limit": limit})
        return ToolResult(model_text=Path(path).read_text(encoding="utf-8"), ok=True)


class _FakeEditTool(Tool):
    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def description(self) -> str:
        return "fake edit_file"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

    async def execute(self, path: str, **_: object) -> ToolResult:
        return ToolResult(model_text="edited", ok=True)


class _FakeMcpTool(Tool):
    def __init__(self, tool_name: str) -> None:
        self._name = tool_name
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "fake mcp"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {"query": {"type": "string"}}}

    async def execute(self, query: str = "", **_: object) -> ToolResult:
        self.calls += 1
        return ToolResult(model_text=f"result:{query}:{self.calls}", ok=True)


@pytest.mark.asyncio
async def test_tool_gate_read_dedup_ranged_passthrough_and_edit_invalidation(tmp_path: Path) -> None:
    sample = tmp_path / "module.py"
    body = "def alpha():\n    return 1\n\n" + ("# padding line to exceed dedup byte threshold\n" * 40)
    sample.write_text(body, encoding="utf-8")

    trends_db = tmp_path / "trends.db"
    ledger_db = tmp_path / "ledger.sqlite3"
    # Pre-create trends.db so savings events mirror directly into it
    sync_raven_to_trends(
        telemetry_dir=tmp_path / "empty_tel",
        sessions_dir=tmp_path / "empty_sess",
        trends_db_path=trends_db,
        ledger_db_path=ledger_db,
    )

    tracker = SessionOptimizationTracker(
        min_dedup_bytes=256,
        trends_db_path=trends_db,
        ledger_db_path=ledger_db,
    )
    gate = TokenOptimizerToolGate(tracker)
    read_tool = _FakeReadTool()
    edit_tool = _FakeEditTool()

    registry = ToolRegistry(tool_gates=[gate])
    registry.register(read_tool)
    registry.register(edit_tool)

    with usage_context.bind("tui:test_session_1"):
        # 1. First whole-file read passes through and populates cache via observe_tool_call
        r1 = await registry.execute("read_file", {"path": str(sample)})
        assert len(read_tool.calls) == 1
        assert "def alpha" in r1

        # 2. Second whole-file read of unchanged file is suppressed with compact outline
        r2 = await registry.execute("read_file", {"path": str(sample)})
        assert len(read_tool.calls) == 1  # NOT re-executed
        assert "Token Optimizer ReadCache" in r2
        assert "def alpha" in r2
        assert tracker.total_dedup_hits == 1
        assert tracker.total_tokens_saved > 0

        # 3. Ranged read (offset/limit specified) always passes through
        r3 = await registry.execute("read_file", {"path": str(sample), "offset": 1, "limit": 5})
        assert len(read_tool.calls) == 2
        assert "Token Optimizer ReadCache" not in r3

        # 4. edit_file invalidates cached entry -> next whole-file read executes fresh
        await registry.execute("edit_file", {"path": str(sample)})
        r4 = await registry.execute("read_file", {"path": str(sample)})
        assert len(read_tool.calls) == 3
        assert "Token Optimizer ReadCache" not in r4

        # 5. External disk modification also invalidates via SHA check
        sample.write_text(body + "\ndef beta():\n    return 2\n", encoding="utf-8")
        r5 = await registry.execute("read_file", {"path": str(sample)})
        assert len(read_tool.calls) == 4
        assert "def beta" in r5

    # Savings are queued off-loop; flush like the hook does
    tracker.flush_savings()
    # Verify realized savings event was logged idempotently in trends.db
    conn = sqlite3.connect(str(trends_db))
    rows = conn.execute("SELECT event_type, tokens_saved, backfill_key FROM savings_events").fetchall()
    conn.close()
    assert len(rows) >= 1
    assert rows[0][0] == "read_cache_dedup"
    assert rows[0][1] > 0
    assert rows[0][2].startswith("raven:")


@pytest.mark.asyncio
async def test_tool_gate_mcp_duplicate_read_guard_and_mutating_passthrough(tmp_path: Path) -> None:
    tracker = SessionOptimizationTracker(
        min_dedup_bytes=128,
        ledger_db_path=tmp_path / "ledger.sqlite3",
        trends_db_path=tmp_path / "missing_trends.db",
    )
    gate = TokenOptimizerToolGate(tracker)
    ro_tool = _FakeMcpTool("mcp__repowise__search_code")
    rw_tool = _FakeMcpTool("mcp__llm_wiki__create_note")

    registry = ToolRegistry(tool_gates=[gate])
    registry.register(ro_tool)
    registry.register(rw_tool)

    with usage_context.bind("tui:mcp_sess"):
        # First read-only MCP call executes
        out1 = await registry.execute("mcp__repowise__search_code", {"query": "ToolGate"})
        assert ro_tool.calls == 1
        assert "result:ToolGate:1" in out1

        # Identical read-only MCP call in same epoch is suppressed
        out2 = await registry.execute("mcp__repowise__search_code", {"query": "ToolGate"})
        assert ro_tool.calls == 1
        assert "MCP RefetchGuard" in out2

        # Different params pass through
        out3 = await registry.execute("mcp__repowise__search_code", {"query": "AgentHook"})
        assert ro_tool.calls == 2
        assert "result:AgentHook:2" in out3

        # Mutating MCP call is never suppressed even with identical params
        await registry.execute("mcp__llm_wiki__create_note", {"query": "same"})
        await registry.execute("mcp__llm_wiki__create_note", {"query": "same"})
        assert rw_tool.calls == 2

        # After epoch bump, previous read-only call is allowed again
        tracker.bump_epoch("tui:mcp_sess")
        await registry.execute("mcp__repowise__search_code", {"query": "ToolGate"})
        assert ro_tool.calls == 3


@pytest.mark.asyncio
async def test_tool_gate_is_strictly_fail_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = SessionOptimizationTracker(ledger_db_path=tmp_path / "ledger.sqlite3")
    gate = TokenOptimizerToolGate(tracker)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated internal cache failure")

    monkeypatch.setattr(tracker, "check_read_file", _boom)
    monkeypatch.setattr(tracker, "check_mcp_call", _boom)

    # Gate must swallow internal errors and return None (allow tool call)
    assert await gate.adjudicate("read_file", {"path": "x.py"}, session_workdir=tmp_path) is None
    assert await gate.adjudicate("mcp__ctx__search", {"q": "a"}, session_workdir=tmp_path) is None


# ---------------------------------------------------------------------------
# AgentHook lifecycle + trends.db sync + session_activity TEMP VIEW visibility
# ---------------------------------------------------------------------------


def _write_sample_telemetry(tel_dir: Path, sess_dir: Path) -> None:
    tel_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / "tui").mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "ts": "2026-12-05T10:00:00+00:00",
            "schema_version": 2,
            "model": "claude-sonnet-4-5",
            "input_tokens": 1200,
            "output_tokens": 350,
            "cache_read_tokens": 4000,
            "cache_write_tokens": 800,
            "cost_usd": 0.024,
            "session_key": "tui:20261205_100000_abc123",
            "root_session_key": "tui:20261205_100000_abc123",
            "finish_reason": "tool_calls",
        },
        {
            "_type": "tool_call",
            "ts": "2026-12-05T10:00:05+00:00",
            "schema_version": 2,
            "session_key": "tui:20261205_100000_abc123",
            "name": "read_file",
            "tool_call_id": "call_1",
        },
        {
            "ts": "2026-12-05T10:01:00+00:00",
            "schema_version": 2,
            "model": "claude-sonnet-4-5",
            "input_tokens": 900,
            "output_tokens": 450,
            "cache_read_tokens": 6000,
            "cache_write_tokens": 0,
            "cost_usd": 0.018,
            "session_key": "tui:20261205_100000_abc123",
            "root_session_key": "tui:20261205_100000_abc123",
            "finish_reason": "stop",
        },
    ]
    (tel_dir / "usage-2026-12-05.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    sess_lines = [
        {"_type": "metadata", "key": "tui:20261205_100000_abc123", "metadata": {"title": "Integrate token optimizer"}},
        {"role": "user", "content": "Integrate token optimizer"},
        {"role": "assistant", "content": "Done"},
    ]
    (sess_dir / "tui" / "20261205_100000_abc123.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sess_lines) + "\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_hook_lifecycle_compaction_and_trends_session_activity_view(tmp_path: Path) -> None:
    tel_dir = tmp_path / "telemetry"
    sess_dir = tmp_path / "sessions"
    trends_db = tmp_path / "trends.db"
    ledger_db = tmp_path / "ledger.sqlite3"
    _write_sample_telemetry(tel_dir, sess_dir)

    tracker = SessionOptimizationTracker(ledger_db_path=ledger_db, trends_db_path=trends_db)
    hook = TokenOptimizerHook(
        tracker,
        trends_db_path=trends_db,
        ledger_db_path=ledger_db,
        telemetry_dir=tel_dir,
        sessions_dir=sess_dir,
        sync_on_send=True,
        sync_interval_seconds=0.0,
    )

    # Record a pending savings event before trends.db exists so after_send flushes it
    record_savings_event(
        backfill_key="dedup-test-1",
        event_type="read_cache_dedup",
        tokens_saved=1200,
        session_id="tui:20261205_100000_abc123",
        detail="deduped sample.py",
        ledger_db_path=ledger_db,
        trends_db_path=trends_db,
    )

    skey = "tui:20261205_100000_abc123"
    ctx_in = AgentHookContext(session_key=skey, session_history=[{"role": "user"}] * 5)
    await hook.before_user_inbound(ctx_in)
    epoch_initial = tracker.current_epoch(skey)

    # Compaction shrinks messages list -> epoch bumps
    await hook.before_iteration(AgentHookContext(session_key=skey, messages=[{"role": "user"}] * 6))
    await hook.before_iteration(AgentHookContext(session_key=skey, messages=[{"role": "user"}] * 2))
    assert tracker.current_epoch(skey) > epoch_initial

    # after_iteration with exec tool call bumps epoch again
    epoch_before_exec = tracker.current_epoch(skey)
    await hook.after_iteration(
        AgentHookContext(
            session_key=skey,
            messages=[{"role": "assistant", "tool_calls": [{"function": {"name": "exec", "arguments": "{}"}}]}],
        )
    )
    assert tracker.current_epoch(skey) > epoch_before_exec

    # after_send syncs telemetry + pending savings into trends.db
    await hook.after_send(AgentHookContext(session_key=skey, outbound_content="All set"))

    conn = sqlite3.connect(str(trends_db))
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM session_log WHERE jsonl_path = ?",
        ("raven:tui:20261205_100000_abc123",),
    ).fetchone()
    assert row is not None
    assert row["platform"] == "raven"
    assert row["origin"] == "local"
    assert row["date"] == "2026-12-05"
    assert row["first_activity_day"] == "2026-12-05"
    assert row["last_activity_day"] == "2026-12-05"
    assert row["cache_ttl_scanned"] == 1
    assert row["cost_source"] == "raven_usage"
    assert abs(row["cost_usd"] - 0.042) < 1e-6
    assert row["quality_grade"] in {"A", "B", "C", "D", "F"}
    assert row["daily_usage_json"] == row["parent_daily_usage_json"]
    daily = json.loads(row["daily_usage_json"])
    assert "2026-12-05" in daily
    assert daily["2026-12-05"]["claude-sonnet-4-5"]["fresh_input"] == 2100
    assert daily["2026-12-05"]["claude-sonnet-4-5"]["cache_read"] == 10000
    assert daily["2026-12-05"]["claude-sonnet-4-5"]["output"] == 800

    # Verify alexgreensh's session_activity TEMP VIEW projects the Raven row!
    # Replicate the exact json_each projection used by session_activity.py
    projected = conn.execute(
        """
        SELECT s.jsonl_path, d.key AS activity_day,
               COALESCE((SELECT SUM(COALESCE(json_extract(value, '$.fresh_input'), 0)
                                  + COALESCE(json_extract(value, '$.cache_read'), 0)
                                  + COALESCE(json_extract(value, '$.cache_create'), 0))
                         FROM json_each(d.value)), 0) AS input_tokens,
               COALESCE((SELECT SUM(COALESCE(json_extract(value, '$.output'), 0))
                         FROM json_each(d.value)), 0) AS output_tokens
        FROM main.session_log s,
             json_each(COALESCE(s.daily_usage_json, s.parent_daily_usage_json)) d
        WHERE length(d.key) = 10
          AND d.key GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
          AND date(d.key) = d.key
          AND d.type = 'object'
        """
    ).fetchall()
    assert len(projected) == 1
    assert projected[0]["jsonl_path"] == "raven:tui:20261205_100000_abc123"
    assert projected[0]["activity_day"] == "2026-12-05"
    assert projected[0]["input_tokens"] == 12900
    assert projected[0]["output_tokens"] == 800

    # Verify alexgreensh's actual session_activity.py TEMP VIEW projects the Raven row when installed!
    live_script = resolve_measure_script()
    if live_script is not None and (live_script.parent / "session_activity.py").is_file():
        scripts_dir = str(live_script.parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import session_activity  # type: ignore[import-not-found]

        session_activity.ensure_activity_view(conn)
        view_rows = conn.execute(
            "SELECT jsonl_path, date, input_tokens, output_tokens, cache_hit_rate, quality_grade "
            "FROM session_activity WHERE jsonl_path = ?",
            ("raven:tui:20261205_100000_abc123",),
        ).fetchall()
        assert len(view_rows) == 1
        assert view_rows[0]["date"] == "2026-12-05"
        assert view_rows[0]["input_tokens"] == 12900
        assert view_rows[0]["output_tokens"] == 800
        assert view_rows[0]["cache_hit_rate"] > 0.7

    # Verify idempotent savings_events flush
    se_rows = conn.execute("SELECT backfill_key, tokens_saved FROM savings_events").fetchall()
    assert len(se_rows) == 1
    assert se_rows[0]["backfill_key"] == "raven:dedup-test-1"
    assert se_rows[0]["tokens_saved"] == 1200

    # Re-running sync is idempotent (no duplicate session_log or savings_events)
    res2 = sync_raven_to_trends(
        telemetry_dir=tel_dir,
        sessions_dir=sess_dir,
        trends_db_path=trends_db,
        ledger_db_path=ledger_db,
    )
    assert res2["unchanged"] == 1
    assert res2["inserted"] == 0
    assert res2["savings_events_synced"] == 0
    assert conn.execute("SELECT COUNT(*) FROM session_log").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM savings_events").fetchone()[0] == 1
    conn.close()


# ---------------------------------------------------------------------------
# Tool actions: stub CLI, sync-raven, session-cost, dashboard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_runs_stub_measure_script(tmp_path: Path) -> None:
    fake_script = tmp_path / "measure.py"
    fake_script.write_text(
        "import json, os, sys\nprint(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd()}))\n",
        encoding="utf-8",
    )
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()

    tool = TokenOptimizerTool(measure_script=fake_script, default_runtime="codex")
    res = await tool.execute(action="scan", as_json=True, project_path=str(proj_dir))
    assert res.ok is True
    payload = json.loads(res.model_text)
    assert payload["argv"] == ["--runtime", "codex", "quick", "--json"]
    assert Path(payload["cwd"]).resolve() == proj_dir.resolve()


@pytest.mark.asyncio
async def test_execute_handles_invalid_runtime(tmp_path: Path) -> None:
    fake_script = tmp_path / "measure.py"
    fake_script.write_text("print('ok')\n", encoding="utf-8")
    tool = TokenOptimizerTool(measure_script=fake_script)
    res = await tool.execute(action="report", runtime="nonexistent_runtime")
    assert res.ok is False
    assert "Unsupported runtime" in res.model_text


@pytest.mark.asyncio
async def test_execute_sync_raven_and_session_cost_actions(tmp_path: Path) -> None:
    tel_dir = tmp_path / "telemetry"
    sess_dir = tmp_path / "sessions"
    trends_db = tmp_path / "trends.db"
    ledger_db = tmp_path / "ledger.sqlite3"
    _write_sample_telemetry(tel_dir, sess_dir)

    tool = TokenOptimizerTool(
        trends_db_path=trends_db,
        ledger_db_path=ledger_db,
        telemetry_dir=tel_dir,
        sessions_dir=sess_dir,
    )

    sync_res = await tool.execute(action="sync-raven")
    assert sync_res.ok is True
    sync_data = json.loads(sync_res.model_text)
    assert sync_data["sessions_scanned"] == 1
    assert sync_data["inserted"] == 1
    assert sync_data["total_input_tokens"] == 12900
    assert sync_data["total_output_tokens"] == 800

    cost_res = await tool.execute(action="session-cost")
    assert cost_res.ok is True
    cost_data = json.loads(cost_res.model_text)
    assert cost_data["totals"]["sessions"] == 1
    assert cost_data["totals"]["api_calls"] == 2
    assert abs(cost_data["totals"]["cost_usd"] - 0.042) < 1e-6
    assert cost_data["by_date"][0]["date"] == "2026-12-05"

    # Filtered session_key lookup
    filtered = summarize_raven_costs(
        telemetry_dir=tel_dir,
        sessions_dir=sess_dir,
        session_key="abc123",
    )
    assert filtered["totals"]["sessions"] == 1


@pytest.mark.asyncio
async def test_execute_dashboard_action_health_and_regenerate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, body: dict, status: int = 200) -> None:
            self._body = json.dumps(body).encode("utf-8")
            self.status = status

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 5.0) -> _FakeResp:
        url = getattr(req, "full_url", str(req))
        method = getattr(req, "method", "GET")
        calls.append((method, url))
        if url.endswith("/api/health"):
            return _FakeResp({"ok": True, "server": "token-optimizer-daemon", "version": "5.13.75"})
        if url.endswith("/api/regenerate"):
            return _FakeResp({"ok": True})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    tool = TokenOptimizerTool(dashboard_url="http://127.0.0.1:24842")
    res = await tool.execute(action="dashboard", regenerate=True, days=14)
    assert res.ok is True
    data = json.loads(res.model_text)
    assert data["reachable"] is True
    assert data["health"]["version"] == "5.13.75"
    assert data["regenerate"]["ok"] is True
    assert calls == [
        ("GET", "http://127.0.0.1:24842/api/health"),
        ("POST", "http://127.0.0.1:24842/api/regenerate"),
    ]


@pytest.mark.asyncio
async def test_execute_live_measure_script_if_present(tmp_path: Path) -> None:
    live_script = resolve_measure_script()
    if live_script is None:
        pytest.skip("Live measure.py not present on this machine")

    manifest_path = PLUGIN_ROOT / "raven_token_optimizer" / "raven-plugin.toml"
    manifest = PluginManifest.from_toml_path(manifest_path)
    registry = PluginRegistry()
    registry.activate(
        [
            DiscoveredPlugin(
                manifest=manifest,
                source=ManifestOrigin.PROJECT,
                location=manifest_path,
            )
        ]
    )
    tool = registry.build_tool(
        "token_optimizer",
        config={"enabled": True, "measure_script": str(live_script)},
        services=ServiceLocator(workspace=tmp_path, user_id="test", agent_id="raven"),
    )
    assert tool is not None

    scan_res = await tool.execute(action="scan", runtime="claude", as_json=True)
    assert scan_res.ok is True
    scan_data = json.loads(scan_res.model_text)
    assert "context_window" in scan_data
    assert "overhead_tokens" in scan_data


# ---------------------------------------------------------------------------
# Review-fix regressions
# ---------------------------------------------------------------------------


def _usage_row(skey: str, ts: str, calls_in: int = 100) -> str:
    return json.dumps(
        {
            "session_key": skey,
            "ts": ts,
            "model": "m1",
            "input_tokens": calls_in,
            "output_tokens": 10,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "cost_usd": 0.01,
        }
    )


def _write_usage(tel: Path, day: str, *rows: str) -> None:
    tel.mkdir(parents=True, exist_ok=True)
    (tel / f"usage-{day}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _sync(tmp_path: Path, **kw: object) -> dict:
    return sync_raven_to_trends(
        telemetry_dir=tmp_path / "tel",
        sessions_dir=tmp_path / "sess",
        trends_db_path=kw.pop("trends", tmp_path / "trends.db"),
        ledger_db_path=tmp_path / "ledger.sqlite3",
        **kw,
    )


def test_mcp_native_naming_allowlist() -> None:
    from raven_token_optimizer.gate import _is_readonly_mcp_tool as ro

    srv = frozenset({"repowise"})
    assert ro("mcp_repowise_search_code", servers=srv)
    assert not ro("mcp_repowise_search_code")  # unknown server: ambiguous
    assert ro("mcp__repowise__get_symbol")
    assert not ro("mcp_wiki_create_note")
    assert not ro("mcp_wiki_frobnicate")  # unknown verb never suppressed
    assert not ro("read_file")
    assert ro("mcp_x_frobnicate", read_only_hint=True)
    assert not ro("mcp_x_delete_thing", read_only_hint=True)


@pytest.mark.asyncio
async def test_native_mcp_names_guarded_unknown_not(tmp_path: Path) -> None:
    tracker = SessionOptimizationTracker(ledger_db_path=tmp_path / "l.db", trends_db_path=tmp_path / "t.db")
    tracker.set_mcp_servers(["repowise"])
    registry = ToolRegistry(tool_gates=[TokenOptimizerToolGate(tracker)])
    ro = _FakeMcpTool("mcp_repowise_search_code")
    unk = _FakeMcpTool("mcp_repowise_frobnicate")
    registry.register(ro)
    registry.register(unk)
    with usage_context.bind("tui:native"):
        await registry.execute("mcp_repowise_search_code", {"query": "a"})
        out = await registry.execute("mcp_repowise_search_code", {"query": "a"})
        assert "RefetchGuard" in out and ro.calls == 1
        await registry.execute("mcp_repowise_frobnicate", {"query": "a"})
        await registry.execute("mcp_repowise_frobnicate", {"query": "a"})
        assert unk.calls == 2


def test_savings_queued_not_written_until_flush(tmp_path: Path) -> None:
    ledger = tmp_path / "l.db"
    tracker = SessionOptimizationTracker(ledger_db_path=ledger, trends_db_path=tmp_path / "t.db")
    tracker._log_savings(session_key="s", event_type="read_cache_dedup", tokens_saved=5, detail="d")
    assert not ledger.exists()
    assert tracker.flush_savings() == 1
    assert ledger.exists()
    assert tracker.flush_savings() == 0


def test_days_window_keeps_lifetime_totals_and_stale_guard(tmp_path: Path) -> None:
    tel = tmp_path / "tel"
    _write_usage(tel, "2026-12-01", _usage_row("tui:a", "2026-12-01T10:00:00Z"))
    _write_usage(
        tel, "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z"), _usage_row("tui:b", "2026-12-02T11:00:00Z")
    )
    _sync(tmp_path)
    _sync(tmp_path, days=1)  # window only contains day 2, session a spans both days
    conn = sqlite3.connect(str(tmp_path / "trends.db"))
    calls = conn.execute("SELECT api_calls FROM session_log WHERE jsonl_path='raven:tui:a'").fetchone()[0]
    assert calls == 2
    # Stale snapshot (fewer calls) must not overwrite newer totals
    from raven_token_optimizer.sync import _upsert_session_row

    stale = {"jsonl_path": "raven:tui:a", "date": "2026-12-02", "last_activity_day": "2026-12-02", "api_calls": 1}
    assert _upsert_session_row(conn, stale) == "stale"
    assert conn.execute("SELECT api_calls FROM session_log WHERE jsonl_path='raven:tui:a'").fetchone()[0] == 2
    conn.close()


def test_topic_redacted_by_default_and_opt_in(tmp_path: Path) -> None:
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:t", "2026-12-02T10:00:00Z"))
    sdir = tmp_path / "sess" / "tui"
    sdir.mkdir(parents=True)
    (sdir / "t.jsonl").write_text(
        json.dumps({"_type": "metadata", "key": "tui:t", "metadata": {}})
        + "\n"
        + json.dumps({"role": "user", "content": "my secret password is hunter2"})
        + "\n",
        encoding="utf-8",
    )
    _sync(tmp_path)
    conn = sqlite3.connect(str(tmp_path / "trends.db"))
    assert conn.execute("SELECT topic FROM session_log").fetchone()[0] is None
    conn.close()
    _sync(tmp_path, trends=tmp_path / "t2.db", include_topic=True)
    conn = sqlite3.connect(str(tmp_path / "t2.db"))
    assert "hunter2" in conn.execute("SELECT topic FROM session_log").fetchone()[0]
    conn.close()


def test_savings_replayed_into_fresh_trends_db(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.sqlite3"
    t1 = tmp_path / "t1.db"
    sync_raven_to_trends(
        telemetry_dir=tmp_path / "x", sessions_dir=tmp_path / "y", trends_db_path=t1, ledger_db_path=ledger
    )
    record_savings_event(
        backfill_key="k1",
        event_type="read_cache_dedup",
        tokens_saved=50,
        session_id="s",
        detail="d",
        ledger_db_path=ledger,
        trends_db_path=t1,
    )
    t2 = tmp_path / "t2.db"  # brand-new target
    res = sync_raven_to_trends(
        telemetry_dir=tmp_path / "x", sessions_dir=tmp_path / "y", trends_db_path=t2, ledger_db_path=ledger
    )
    assert res["savings_events_synced"] == 1
    conn = sqlite3.connect(str(t2))
    assert conn.execute("SELECT COUNT(*) FROM savings_events WHERE backfill_key='raven:k1'").fetchone()[0] == 1
    conn.close()


def test_make_tool_registers_without_measure_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("raven_token_optimizer.plugin.DEFAULT_MEASURE_CANDIDATES", ())
    monkeypatch.setattr("raven_token_optimizer.plugin.DEFAULT_CLAUDE_CACHE_ROOT", tmp_path / "none")
    monkeypatch.delenv("TOKEN_OPTIMIZER_MEASURE_SCRIPT", raising=False)
    tool = make_tool(
        SimpleNamespace(
            config={
                "telemetry_dir": str(tmp_path / "tel"),
                "sessions_dir": str(tmp_path / "s"),
                "trends_db_path": str(tmp_path / "t.db"),
                "ledger_db_path": str(tmp_path / "l.db"),
            }
        )
    )
    assert isinstance(tool, TokenOptimizerTool)
    import asyncio

    out = asyncio.run(tool.execute(action="report"))
    assert not out.ok and "measure.py" in out.model_text
    assert asyncio.run(tool.execute(action="session-cost")).ok


def test_daily_aggregates_rebuilt_after_sync(tmp_path: Path) -> None:
    trends = tmp_path / "trends.db"
    conn = sqlite3.connect(str(trends))
    conn.executescript(
        """
        CREATE TABLE daily_stats (date TEXT PRIMARY KEY, session_count INTEGER, total_input INTEGER,
            total_output INTEGER, total_duration REAL, avg_cache_hit REAL, avg_quality_score REAL, worst_grade TEXT);
        CREATE TABLE model_daily (date TEXT, model TEXT, total_tokens INTEGER, PRIMARY KEY(date, model));
        CREATE TABLE skill_daily (date TEXT, skill TEXT, session_count INTEGER, invocations INTEGER, PRIMARY KEY(date, skill));
        CREATE TABLE subagent_daily (date TEXT, agent_type TEXT, spawn_count INTEGER, PRIMARY KEY(date, agent_type));
        """
    )
    conn.commit()
    conn.close()
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z", 500))
    _sync(tmp_path)
    conn = sqlite3.connect(str(trends))
    row = conn.execute("SELECT session_count, total_input FROM daily_stats WHERE date='2026-12-02'").fetchone()
    assert row == (1, 500)
    assert (
        conn.execute("SELECT total_tokens FROM model_daily WHERE date='2026-12-02' AND model='m1'").fetchone()[0] == 510
    )
    conn.close()
    _sync(tmp_path)  # idempotent
    conn = sqlite3.connect(str(trends))
    assert conn.execute("SELECT COUNT(*) FROM daily_stats").fetchone()[0] == 1
    conn.close()


# ---------------------------------------------------------------------------
# Second review round
# ---------------------------------------------------------------------------


def test_mcp_server_name_never_grants_read_only() -> None:
    from raven_token_optimizer.gate import _is_readonly_mcp_tool as ro

    assert not ro("mcp_search_frobnicate")
    assert not ro("mcp__search__frobnicate")
    assert ro("mcp__search__get_item")
    assert ro("mcp_repowise_search_code", servers=frozenset({"repowise"}))
    assert not ro("mcp_search_delete_item")
    assert not ro("mcp_my_search_frobnicate")
    assert not ro("mcp_my_search_frobnicate", servers=frozenset({"my_search"}))
    assert ro("mcp_demo_get_item", servers=frozenset({"demo"}))
    assert ro("mcp_demo_get")  # exact mcp_<server>_<read verb>


def test_days_is_calendar_window(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone

    today = datetime.now(timezone.utc).date()
    old = (today - timedelta(days=10)).isoformat()
    new = today.isoformat()
    tel = tmp_path / "tel"
    _write_usage(tel, old, _usage_row("tui:old", f"{old}T10:00:00Z"))
    _write_usage(tel, new, _usage_row("tui:new", f"{new}T10:00:00Z"))
    res = _sync(tmp_path, days=2)
    assert res["sessions_scanned"] == 1
    # file-count slicing would have picked up 2 files for days=2
    res = _sync(tmp_path, trends=tmp_path / "t3.db", days=30)
    assert res["sessions_scanned"] == 2


def test_stale_snapshot_does_not_touch_ledger(tmp_path: Path) -> None:
    tel = tmp_path / "tel"
    _write_usage(
        tel, "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z"), _usage_row("tui:a", "2026-12-02T11:00:00Z")
    )
    _sync(tmp_path)
    _write_usage(tel, "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z"))
    _sync(tmp_path)
    lc = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    assert lc.execute("SELECT api_calls FROM synced_sessions").fetchone()[0] == 2
    lc.close()


def test_disabling_include_topic_clears_topic(tmp_path: Path) -> None:
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:t", "2026-12-02T10:00:00Z"))
    sdir = tmp_path / "sess" / "tui"
    sdir.mkdir(parents=True)
    (sdir / "t.jsonl").write_text(
        json.dumps({"_type": "metadata", "key": "tui:t", "metadata": {}})
        + "\n"
        + json.dumps({"role": "user", "content": "secret topic"})
        + "\n",
        encoding="utf-8",
    )
    _sync(tmp_path, include_topic=True)
    conn = sqlite3.connect(str(tmp_path / "trends.db"))
    assert conn.execute("SELECT topic FROM session_log").fetchone()[0] == "secret topic"
    conn.close()
    _sync(tmp_path, include_topic=False)
    conn = sqlite3.connect(str(tmp_path / "trends.db"))
    assert conn.execute("SELECT topic FROM session_log").fetchone()[0] is None
    conn.close()


def test_observe_read_does_no_hashing_on_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import raven_token_optimizer.gate as g

    f = tmp_path / "a.py"
    f.write_text("x = 1\n" * 500, encoding="utf-8")
    tracker = SessionOptimizationTracker(min_dedup_bytes=10, ledger_db_path=tmp_path / "l.db")
    monkeypatch.setattr(g, "_file_fingerprint", lambda *_: (_ for _ in ()).throw(AssertionError("hashed")))
    monkeypatch.setattr(
        g, "_build_structure_summary", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("parsed"))
    )
    tracker.observe_tool_call("read_file", {"path": str(f)}, session_key="s", session_workdir=tmp_path)
    monkeypatch.undo()
    out = tracker.check_read_file({"path": str(f)}, session_key="s", session_workdir=tmp_path)
    assert out is not None and "ReadCache" in out


def test_flush_savings_retries_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import raven_token_optimizer.gate as g

    tracker = SessionOptimizationTracker(ledger_db_path=tmp_path / "l.db", trends_db_path=tmp_path / "t.db")
    tracker._log_savings(session_key="s", event_type="read_cache_dedup", tokens_saved=5, detail="d")
    real = g.record_savings_event
    monkeypatch.setattr(g, "record_savings_event", lambda **_: False)
    assert tracker.flush_savings() == 0
    monkeypatch.setattr(g, "record_savings_event", real)
    assert tracker.flush_savings() == 1


def test_replay_creates_unique_index_on_legacy_schema(tmp_path: Path) -> None:
    t = tmp_path / "legacy.db"
    c = sqlite3.connect(str(t))
    c.executescript(
        "CREATE TABLE session_log (id INTEGER PRIMARY KEY, jsonl_path TEXT UNIQUE, date TEXT);"
        "CREATE TABLE savings_events (id INTEGER PRIMARY KEY, timestamp TEXT, event_type TEXT,"
        " tokens_saved INTEGER, cost_saved_usd REAL, session_id TEXT, session_uuid TEXT,"
        " detail TEXT, model TEXT, unjoinable INTEGER, origin TEXT, backfill_key TEXT);"
    )
    c.commit()
    c.close()
    ledger = tmp_path / "l.db"
    record_savings_event(
        backfill_key="k",
        event_type="e",
        tokens_saved=9,
        session_id="s",
        detail="d",
        ledger_db_path=ledger,
        trends_db_path=t,
    )
    for _ in range(2):
        sync_raven_to_trends(
            telemetry_dir=tmp_path / "x", sessions_dir=tmp_path / "y", trends_db_path=t, ledger_db_path=ledger
        )
    c = sqlite3.connect(str(t))
    assert c.execute("SELECT COUNT(*) FROM savings_events").fetchone()[0] == 1
    c.close()


def test_two_day_session_splits_per_day(tmp_path: Path) -> None:
    trends = tmp_path / "trends.db"
    c = sqlite3.connect(str(trends))
    c.executescript(
        """
        CREATE TABLE daily_stats (date TEXT PRIMARY KEY, session_count INTEGER, total_input INTEGER,
            total_output INTEGER, total_duration REAL, avg_cache_hit REAL, avg_quality_score REAL, worst_grade TEXT);
        CREATE TABLE model_daily (date TEXT, model TEXT, total_tokens INTEGER, PRIMARY KEY(date, model));
        """
    )
    c.commit()
    c.close()
    _write_usage(tmp_path / "tel", "2026-12-01", _usage_row("tui:a", "2026-12-01T10:00:00Z", 100))
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z", 300))
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    rows = dict(c.execute("SELECT date, total_input FROM daily_stats").fetchall())
    assert rows == {"2026-12-01": 100, "2026-12-02": 300}
    models = dict(c.execute("SELECT date, total_tokens FROM model_daily").fetchall())
    assert models == {"2026-12-01": 110, "2026-12-02": 310}
    c.close()


# ---------------------------------------------------------------------------
# Third review round
# ---------------------------------------------------------------------------


def test_local_date_days_cutoff(tmp_path: Path) -> None:
    from datetime import datetime, timedelta

    today = datetime.now().astimezone().date()
    day = (today - timedelta(days=1)).isoformat()
    _write_usage(tmp_path / "tel", day, _usage_row("tui:y", f"{day}T10:00:00Z"))
    assert _sync(tmp_path, days=1)["sessions_scanned"] == 0
    assert _sync(tmp_path, trends=tmp_path / "t2.db", days=2)["sessions_scanned"] == 1


def test_ledger_itself_rejects_stale_snapshot_with_fresh_trends_db(tmp_path: Path) -> None:
    tel = tmp_path / "tel"
    _write_usage(
        tel, "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z"), _usage_row("tui:a", "2026-12-02T11:00:00Z")
    )
    _sync(tmp_path)
    _write_usage(tel, "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z"))
    _sync(tmp_path, trends=tmp_path / "rebuilt.db")  # trends.db missing/rebuilt
    lc = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    assert lc.execute("SELECT api_calls FROM synced_sessions").fetchone()[0] == 2
    lc.close()


def test_topic_cleared_for_all_raven_rows_regardless_of_days(tmp_path: Path) -> None:
    _write_usage(tmp_path / "tel", "2026-01-02", _usage_row("tui:old", "2026-01-02T10:00:00Z"))
    sdir = tmp_path / "sess" / "tui"
    sdir.mkdir(parents=True)
    (sdir / "old.jsonl").write_text(
        json.dumps({"_type": "metadata", "key": "tui:old", "metadata": {}})
        + "\n"
        + json.dumps({"role": "user", "content": "leaky"})
        + "\n",
        encoding="utf-8",
    )
    _sync(tmp_path, include_topic=True)
    _sync(tmp_path, days=1)  # old session is outside the window
    conn = sqlite3.connect(str(tmp_path / "trends.db"))
    assert conn.execute("SELECT topic FROM session_log").fetchone()[0] is None
    conn.close()


def test_duplicate_backfill_keys_deduped_before_unique_index(tmp_path: Path) -> None:
    t = tmp_path / "dirty.db"
    c = sqlite3.connect(str(t))
    c.executescript(
        "CREATE TABLE session_log (id INTEGER PRIMARY KEY, jsonl_path TEXT UNIQUE, date TEXT);"
        "CREATE TABLE savings_events (id INTEGER PRIMARY KEY, timestamp TEXT, event_type TEXT,"
        " tokens_saved INTEGER, cost_saved_usd REAL, session_id TEXT, session_uuid TEXT,"
        " detail TEXT, model TEXT, unjoinable INTEGER, origin TEXT, backfill_key TEXT);"
        "INSERT INTO savings_events (timestamp,event_type,backfill_key) VALUES ('t','e','dup'),('t','e','dup'),('t','e',NULL),('t','e',NULL);"
    )
    c.commit()
    c.close()
    ledger = tmp_path / "l.db"
    record_savings_event(
        backfill_key="n",
        event_type="e",
        tokens_saved=3,
        session_id="s",
        detail="d",
        ledger_db_path=ledger,
        trends_db_path=t,
    )
    c = sqlite3.connect(str(t))
    assert c.execute("SELECT COUNT(*) FROM savings_events WHERE backfill_key='dup'").fetchone()[0] == 1
    assert c.execute("SELECT COUNT(*) FROM savings_events WHERE backfill_key IS NULL").fetchone()[0] == 2
    c.close()


def test_aggregates_keep_non_raven_rows_accurate(tmp_path: Path) -> None:
    trends = tmp_path / "trends.db"
    c = sqlite3.connect(str(trends))
    c.executescript(
        """
        CREATE TABLE daily_stats (date TEXT PRIMARY KEY, session_count INTEGER, total_input INTEGER,
            total_output INTEGER, total_duration REAL, avg_cache_hit REAL, avg_quality_score REAL, worst_grade TEXT);
        CREATE TABLE model_daily (date TEXT, model TEXT, total_tokens INTEGER, PRIMARY KEY(date, model));
        CREATE TABLE skill_daily (date TEXT, skill TEXT, session_count INTEGER, invocations INTEGER, PRIMARY KEY(date, skill));
        CREATE TABLE subagent_daily (date TEXT, agent_type TEXT, spawn_count INTEGER, PRIMARY KEY(date, agent_type));
        """
    )
    c.commit()
    c.close()
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z", 100))
    _sync(tmp_path)  # creates the full session_log schema
    c = sqlite3.connect(str(trends))
    cols = {r[1] for r in c.execute("PRAGMA table_info(session_log)")}
    assert {"parent_daily_usage_json", "daily_metrics_json"} <= cols
    usage = {
        "2026-12-02": {"claude-x": {"fresh_input": 40, "cache_read": 60, "cache_create": 0, "output": 7}},
        "2026-12-03": {"claude-x": {"fresh_input": 10, "cache_read": 0, "cache_create": 0, "output": 3}},
    }
    metrics = {"2026-12-03": {"skills": {"sk": 2}, "subagents": {"ag": 1}}}
    c.execute(
        "INSERT INTO session_log (jsonl_path, date, input_tokens, output_tokens, cache_hit_rate, duration_minutes,"
        " quality_score, quality_grade, skills_json, subagents_json, model_usage_json, platform,"
        " parent_daily_usage_json, daily_metrics_json)"
        " VALUES ('claude:1','2026-12-02',100,10,0.6,5,80,'B','{\"sk\":1}','{}','{}','claude',?,?)",
        (json.dumps(usage), json.dumps(metrics)),
    )
    c.commit()
    c.close()
    _write_usage(
        tmp_path / "tel",
        "2026-12-02",
        _usage_row("tui:a", "2026-12-02T10:00:00Z", 100),
        _usage_row("tui:a", "2026-12-02T11:00:00Z", 100),
    )
    _sync(tmp_path)  # touches 2026-12-02 -> rebuild
    c = sqlite3.connect(str(trends))
    assert c.execute(
        "SELECT session_count, total_input, total_output FROM daily_stats WHERE date='2026-12-02'"
    ).fetchone() == (2, 300, 27)
    assert (
        c.execute("SELECT total_tokens FROM model_daily WHERE date='2026-12-02' AND model='claude-x'").fetchone()[0]
        == 47
    )
    assert c.execute("SELECT invocations FROM skill_daily WHERE date='2026-12-02' AND skill='sk'").fetchone()[0] == 1
    c.close()
    _write_usage(tmp_path / "tel", "2026-12-03", _usage_row("tui:b", "2026-12-03T10:00:00Z", 5))
    _sync(tmp_path)  # touches 2026-12-03: the claude row's per-day metrics must survive
    c = sqlite3.connect(str(trends))
    assert c.execute("SELECT session_count, total_input FROM daily_stats WHERE date='2026-12-03'").fetchone() == (2, 15)
    assert c.execute("SELECT invocations FROM skill_daily WHERE date='2026-12-03' AND skill='sk'").fetchone()[0] == 2
    assert (
        c.execute("SELECT spawn_count FROM subagent_daily WHERE date='2026-12-03' AND agent_type='ag'").fetchone()[0]
        == 1
    )
    c.close()


def _aggregate_tables(path: Path) -> None:
    c = sqlite3.connect(str(path))
    c.executescript(
        """
        CREATE TABLE daily_stats (date TEXT PRIMARY KEY, session_count INTEGER, total_input INTEGER,
            total_output INTEGER, total_duration REAL, avg_cache_hit REAL, avg_quality_score REAL, worst_grade TEXT);
        CREATE TABLE model_daily (date TEXT, model TEXT, total_tokens INTEGER, PRIMARY KEY(date, model));
        CREATE TABLE skill_daily (date TEXT, skill TEXT, session_count INTEGER, invocations INTEGER, PRIMARY KEY(date, skill));
        CREATE TABLE subagent_daily (date TEXT, agent_type TEXT, spawn_count INTEGER, PRIMARY KEY(date, agent_type));
        """
    )
    c.commit()
    c.close()


def test_rebuild_matches_upstream_duration_and_model_buckets(tmp_path: Path) -> None:
    trends = tmp_path / "trends.db"
    _aggregate_tables(trends)
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z", 100))
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    usage = {
        "2026-12-02": {"claude-sonnet-4-6": {"fresh_input": 1, "cache_read": 0, "cache_create": 0, "output": 1}},
        "2026-12-03": {
            "claude-sonnet-4-6": {"fresh_input": 10, "cache_read": 0, "cache_create": 0, "output": 2},
            "claude-sonnet-5": {"fresh_input": 20, "cache_read": 0, "cache_create": 0, "output": 3},
            "claude-opus-4-7": {"fresh_input": 30, "cache_read": 0, "cache_create": 0, "output": 4},
            "claude-haiku-4-5-20251001": {"fresh_input": 5, "cache_read": 0, "cache_create": 0, "output": 1},
        },
    }
    metrics = {"2026-12-03": {"duration_minutes": 9}}
    c.execute(
        "INSERT INTO session_log (jsonl_path, date, input_tokens, output_tokens, cache_hit_rate, duration_minutes,"
        " quality_score, quality_grade, skills_json, subagents_json, model_usage_json, platform,"
        " parent_daily_usage_json, daily_metrics_json)"
        " VALUES ('claude:1','2026-12-02',100,10,0.6,5,80,'B','{}','{}','{}','claude',?,?)",
        (json.dumps(usage), json.dumps(metrics)),
    )
    c.commit()
    c.close()
    _write_usage(tmp_path / "tel", "2026-12-03", _usage_row("tui:b", "2026-12-03T10:00:00Z", 5))
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    raven_minutes = c.execute(
        "SELECT COALESCE(SUM(duration_minutes),0) FROM session_log WHERE platform='raven' AND date='2026-12-03'"
    ).fetchone()[0]
    total_duration = c.execute("SELECT total_duration FROM daily_stats WHERE date='2026-12-03'").fetchone()[0]
    assert total_duration == pytest.approx(9 + raven_minutes)
    models = dict(c.execute("SELECT model, total_tokens FROM model_daily WHERE date='2026-12-03'"))
    assert models["sonnet_legacy"] == 12
    assert models["sonnet"] == 23
    assert models["opus"] == 34
    assert models["haiku"] == 6
    assert not any(k.startswith("claude-") for k in models)
    c.close()


def test_partial_schema_dedupes_backfill_keys_before_unique_index(tmp_path: Path) -> None:
    trends = tmp_path / "trends.db"
    c = sqlite3.connect(str(trends))
    c.executescript(
        "CREATE TABLE savings_events (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,"
        " event_type TEXT NOT NULL, tokens_saved INTEGER DEFAULT 0, cost_saved_usd REAL DEFAULT 0.0,"
        " session_id TEXT, session_uuid TEXT, detail TEXT, model TEXT, unjoinable INTEGER DEFAULT 0,"
        " origin TEXT, pause_key TEXT, backfill_key TEXT);"
        "INSERT INTO savings_events (timestamp,event_type,backfill_key)"
        " VALUES ('t','e','dup'),('t','e','dup'),('t','e',NULL);"
    )
    c.commit()
    c.close()
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z", 100))
    assert _sync(tmp_path)["ok"] is True
    c = sqlite3.connect(str(trends))
    assert c.execute("SELECT COUNT(*) FROM savings_events WHERE backfill_key='dup'").fetchone()[0] == 1
    assert c.execute("SELECT 1 FROM sqlite_master WHERE name='idx_savings_events_backfill_key'").fetchone()
    c.close()


def test_session_cost_uses_recorded_cost_for_daily_rollup(tmp_path: Path) -> None:
    row = json.loads(_usage_row("tui:a", "2026-12-02T10:00:00Z", 100))
    row.update(model="unpriced-model-xyz", cost_usd=0.5)
    _write_usage(tmp_path / "tel", "2026-12-02", json.dumps(row))
    out = summarize_raven_costs(telemetry_dir=tmp_path / "tel", sessions_dir=tmp_path / "sess")
    assert out["sessions"][0]["cost_usd"] == pytest.approx(0.5)
    assert out["by_date"][0]["cost_usd"] == pytest.approx(0.5)
    assert out["totals"]["cost_usd"] == pytest.approx(0.5)


def test_mcp_prefix_ambiguity_passes_through_and_origin_is_authoritative() -> None:
    from raven.mcp.naming import MCPToolRef
    from raven_token_optimizer.gate import _is_readonly_mcp_tool

    srv = frozenset({"acme", "acme_delete"})
    name = "mcp_acme_delete_get_item"
    assert not _is_readonly_mcp_tool(name, servers=srv)  # two prefixes match: ambiguous
    # Origin says server=acme, tool=delete_get_item -> mutating verb, never suppressed.
    assert not _is_readonly_mcp_tool(
        name, servers=srv, origin=MCPToolRef(name=name, server="acme", tool="delete_get_item")
    )
    # Origin says server=acme_delete, tool=get_item -> read-only.
    assert _is_readonly_mcp_tool(name, servers=srv, origin=MCPToolRef(name=name, server="acme_delete", tool="get_item"))


@pytest.mark.asyncio
async def test_gate_reads_registry_origin(tmp_path: Path) -> None:
    from raven.mcp.naming import MCPToolRef

    tracker = SessionOptimizationTracker(ledger_db_path=tmp_path / "l.db", trends_db_path=tmp_path / "t.db")
    tracker.set_mcp_servers(["acme", "acme_delete"])
    registry = ToolRegistry(tool_gates=[TokenOptimizerToolGate(tracker)])
    name = "mcp_acme_delete_get_item"
    tool = _FakeMcpTool(name)
    registry.register(tool, origin=MCPToolRef(name=name, server="acme", tool="delete_get_item"))
    with usage_context.bind("tui:native"):
        await registry.execute(name, {"query": "a"})
        await registry.execute(name, {"query": "a"})
    assert tool.calls == 2


@pytest.mark.asyncio
async def test_session_overlay_tool_does_not_inherit_shadowed_global_origin(tmp_path: Path) -> None:
    from raven.mcp.naming import MCPToolRef

    tracker = SessionOptimizationTracker(ledger_db_path=tmp_path / "l.db", trends_db_path=tmp_path / "t.db")
    registry = ToolRegistry(tool_gates=[TokenOptimizerToolGate(tracker)])
    name = "mcp_acme_get_item"
    registry.register(_FakeMcpTool(name), origin=MCPToolRef(name=name, server="acme", tool="get_item"))
    overlay = _FakeMcpTool(name)
    registry.bind_session_tools("s1", {name: overlay})
    with registry.session_scope_for("s1"), usage_context.bind("tui:native"):
        assert registry.origin_of(name) is None
        await registry.execute(name, {"query": "a"})
        await registry.execute(name, {"query": "a"})
    assert overlay.calls == 2


def test_intermediate_tool_only_day_gets_metrics_and_rebuild(tmp_path: Path) -> None:
    trends = tmp_path / "trends.db"
    _aggregate_tables(trends)
    tel = tmp_path / "tel"
    _write_usage(tel, "2026-12-01", _usage_row("tui:a", "2026-12-01T10:00:00Z", 10))
    _write_usage(tel, "2026-12-03", _usage_row("tui:a", "2026-12-03T10:00:00Z", 10))
    from raven_token_optimizer.sync import _payload_days, _session_payload, _SessionRollup

    r = _SessionRollup(session_key="tui:a")
    r.daily_usage = {"2026-12-01": {}, "2026-12-03": {}}
    r.daily_tools = {"2026-12-02": {"read_file": 1}}
    p = _session_payload(r)
    assert "2026-12-02" in json.loads(p["daily_metrics_json"])
    assert {"2026-12-01", "2026-12-02", "2026-12-03"} <= _payload_days(p)


def test_stale_existing_aggregates_rebuilt_once_on_unchanged_session(tmp_path: Path) -> None:
    trends = tmp_path / "trends.db"
    _aggregate_tables(trends)
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z", 100))
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    c.execute("DELETE FROM model_daily")
    c.execute("INSERT INTO model_daily VALUES ('2026-12-02','claude-sonnet-4-6',1)")
    c.commit()
    c.close()
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    led.execute("DELETE FROM sync_state")  # pre-upgrade ledger
    led.commit()
    led.close()
    _sync(tmp_path)  # session unchanged, aggregates stale -> rebuilt
    c = sqlite3.connect(str(trends))
    models = {r[0] for r in c.execute("SELECT model FROM model_daily WHERE date='2026-12-02'")}
    assert "claude-sonnet-4-6" not in models and models
    c.execute("INSERT INTO model_daily VALUES ('2026-12-02','marker',1)")
    c.commit()
    c.close()
    _sync(tmp_path)  # clean now: incremental skip, no rebuild
    c = sqlite3.connect(str(trends))
    assert c.execute("SELECT 1 FROM model_daily WHERE model='marker'").fetchone()
    c.close()


@pytest.mark.asyncio
async def test_overlay_without_origin_never_inferred_from_configured_server(tmp_path: Path) -> None:
    from raven.mcp.naming import MCPToolRef

    tracker = SessionOptimizationTracker(ledger_db_path=tmp_path / "l.db", trends_db_path=tmp_path / "t.db")
    tracker.set_mcp_servers(["acme"])
    registry = ToolRegistry(tool_gates=[TokenOptimizerToolGate(tracker)])
    name = "mcp_acme_get_item"
    glob = _FakeMcpTool(name)
    registry.register(glob, origin=MCPToolRef(name=name, server="acme", tool="get_item"))
    overlay = _FakeMcpTool(name)
    registry.bind_session_tools("s1", {name: overlay})
    with registry.session_scope_for("s1"), usage_context.bind("tui:native"):
        for _ in range(3):
            await registry.execute(name, {"query": "a"})
    assert overlay.calls == 3
    with usage_context.bind("tui:native"):
        await registry.execute(name, {"query": "a"})
        await registry.execute(name, {"query": "a"})
    assert glob.calls == 1


def _seed_prefix_session(tmp_path: Path, day_a: str, day_c: str) -> Path:
    trends = tmp_path / "trends.db"
    _aggregate_tables(trends)
    tel = tmp_path / "tel"
    _write_usage(tel, day_a, _usage_row("tui:old", day_a + "T10:00:00Z", 10))
    _sync(tmp_path)
    return trends


def test_prefix_row_missing_intermediate_metrics_day_is_backfilled(tmp_path: Path, monkeypatch) -> None:
    import raven_token_optimizer.sync as sync_mod

    trends = _seed_prefix_session(tmp_path, "2026-12-01", "2026-12-03")
    real = sync_mod.collect_raven_sessions

    def with_tool_day(**kw):
        out = real(**kw)
        for r in out.values():
            r.daily_usage.setdefault("2026-12-03", {})
            r.daily_tools["2026-12-02"] = {"read_file": 1}
        return out

    c = sqlite3.connect(str(trends))
    c.execute("UPDATE session_log SET daily_metrics_json=NULL")  # pre-fix row
    c.commit()
    c.close()
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    led.execute("DELETE FROM sync_state")
    led.commit()
    led.close()
    monkeypatch.setattr(sync_mod, "collect_raven_sessions", with_tool_day)
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    row = c.execute("SELECT daily_metrics_json FROM session_log WHERE jsonl_path='raven:tui:old'").fetchone()[0]
    assert row is not None and "2026-12-02" in json.loads(row)
    assert c.execute("SELECT 1 FROM daily_stats WHERE date='2026-12-02'").fetchone()
    c.close()


def test_days_filtered_sync_does_not_persist_global_repair_marker(tmp_path: Path) -> None:
    trends = _seed_prefix_session(tmp_path, "2026-11-20", "")
    today = datetime.now().strftime("%Y-%m-%d")
    _write_usage(tmp_path / "tel", today, _usage_row("tui:new", today + "T10:00:00Z", 10))
    c = sqlite3.connect(str(trends))
    c.execute("DELETE FROM model_daily")
    c.execute("INSERT INTO model_daily VALUES ('2026-11-20','claude-sonnet-4-6',1)")
    c.commit()
    c.close()
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    led.execute("DELETE FROM sync_state")
    led.commit()
    led.close()
    _sync(tmp_path, days=1)
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    assert led.execute("SELECT 1 FROM sync_state WHERE key='aggregate_version'").fetchone() is None
    led.close()
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    models = {r[0] for r in c.execute("SELECT model FROM model_daily WHERE date='2026-11-20'")}
    assert "claude-sonnet-4-6" not in models
    c.close()


def _clear_marker(tmp_path: Path) -> None:
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    led.execute("DELETE FROM sync_state")
    led.commit()
    led.close()


def test_full_sync_repairs_stored_raven_rows_without_raw_telemetry(tmp_path: Path) -> None:
    trends = _seed_prefix_session(tmp_path, "2026-12-01", "")
    for f in (tmp_path / "tel").glob("usage-*.jsonl"):
        f.unlink()  # raw telemetry gone
    c = sqlite3.connect(str(trends))
    c.execute("DELETE FROM model_daily")
    c.execute("INSERT INTO model_daily VALUES ('2026-12-01','stale-model',1)")
    c.commit()
    c.close()
    _clear_marker(tmp_path)
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    assert not c.execute("SELECT 1 FROM model_daily WHERE model='stale-model'").fetchone()
    c.close()
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    assert led.execute("SELECT 1 FROM sync_state WHERE key='aggregate_version'").fetchone()
    led.close()


def test_marker_not_written_when_daily_stats_missing(tmp_path: Path) -> None:
    _write_usage(tmp_path / "tel", "2026-12-02", _usage_row("tui:a", "2026-12-02T10:00:00Z", 10))
    _sync(tmp_path)  # no aggregate tables in the minimal schema
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    assert led.execute("SELECT 1 FROM sync_state WHERE key='aggregate_version'").fetchone() is None
    led.close()


def test_full_sync_upgrades_v2_marker_and_repairs_stored_rows(tmp_path: Path) -> None:
    trends = _seed_prefix_session(tmp_path, "2026-12-01", "")
    for f in (tmp_path / "tel").glob("usage-*.jsonl"):
        f.unlink()
    c = sqlite3.connect(str(trends))
    c.execute("DELETE FROM model_daily")
    c.execute("INSERT INTO model_daily VALUES ('2026-12-01','stale-model',1)")
    c.execute("UPDATE daily_stats SET total_input=999999 WHERE date='2026-12-01'")
    c.commit()
    c.close()
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    led.execute("INSERT OR REPLACE INTO sync_state (key, value) VALUES ('aggregate_version', '2')")
    led.commit()
    led.close()
    _sync(tmp_path)
    c = sqlite3.connect(str(trends))
    assert not c.execute("SELECT 1 FROM model_daily WHERE model='stale-model'").fetchone()
    assert c.execute("SELECT total_input FROM daily_stats WHERE date='2026-12-01'").fetchone()[0] != 999999
    c.close()
    led = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
    assert led.execute("SELECT value FROM sync_state WHERE key='aggregate_version'").fetchone()[0] == "3"
    led.close()
