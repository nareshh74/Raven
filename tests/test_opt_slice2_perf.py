"""Regression and performance tests for Slice 2 optimizations (PERF-2, PERF-3, PERF-5)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from raven.agent.subagent.dag_graph import DagNodeSpec, SubAgentDagSpec
from raven.agent.subagent.dag_tool import DagValidationError, SubAgentDagTool
from raven.agent.subagent.instances import InstanceRegistry
from raven.agent.tools.registry import ToolRegistry
from raven.config import loader as config_loader
from raven.config.schema import Config, MCPServerConfig
from raven.mcp.manager import MCPConnection, MCPConnectionManager


@pytest.mark.asyncio
async def test_perf2_instance_registry_offloads_slow_io_and_preserves_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "subagent_instances.json"
    reg = InstanceRegistry(path=path)

    orig_replace = __import__("raven.agent.subagent.instances", fromlist=["atomic_replace"]).atomic_replace

    def slow_replace(target: Path, data: str, *args: Any, **kwargs: Any) -> None:
        time.sleep(0.03)
        orig_replace(target, data, *args, **kwargs)

    monkeypatch.setattr("raven.agent.subagent.instances.atomic_replace", slow_replace)

    max_gap = 0.0
    ticks = 0
    stop = asyncio.Event()

    async def heartbeat() -> None:
        nonlocal max_gap, ticks
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            max_gap = max(max_gap, now - last)
            last = now
            ticks += 1

    hb = asyncio.create_task(heartbeat())
    try:
        await asyncio.gather(
            *(
                reg.upsert_dag_node("tui:s1", "run1", f"n{i}", "codex", "running")
                for i in range(6)
            )
        )
        await reg.commit("tui:s1", "codex", "h1", "sess-1")
        assert await reg.lookup("tui:s1", "codex", "h1") == "sess-1"
        assert await reg.unbind("tui:s1", "codex", "h1") is True
        assert await reg.lookup("tui:s1", "codex", "h1") is None
        assert await reg.forget("tui:s1", "codex", "h1") is True
    finally:
        stop.set()
        await hb

    assert ticks >= 5
    assert max_gap < 0.08

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert isinstance(raw["instances"], list)
    node_ids = sorted(rec["nodeId"] for rec in raw["instances"] if rec.get("kind") == "dag-node")
    assert node_ids == [f"n{i}" for i in range(6)]


class _FakeRegistry:
    def __init__(self, rows: dict[str, Any]) -> None:
        self._rows = rows

    def names(self) -> list[str]:
        return [name for name, row in self._rows.items() if row.enabled]

    def roster_text(self) -> str:
        return "roster"

    def descriptions(self) -> dict[str, str]:
        return {name: "" for name in self._rows}

    def get(self, name: str) -> Any:
        return self._rows.get(name)


def _make_dag_tool(rows: dict[str, Any], backends: dict[str, Any]) -> SubAgentDagTool:
    tool = SubAgentDagTool.__new__(SubAgentDagTool)
    tool._registry = _FakeRegistry(rows)
    tool._active_decision_binding = lambda: object()
    tool._pinned_node_agent = lambda _conv, _inst: None
    tool._judge_node = lambda: object()
    tool._capability_map = lambda: {}
    tool._worker_table_for = lambda: None
    tool._resolve_node = lambda node: backends.get(node.subagent)
    return tool


@pytest.mark.asyncio
async def test_perf3_resolve_auto_subagents_parallel_and_ordered(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = {
        "worker-a": SimpleNamespace(enabled=True, injectable=SimpleNamespace(mcps=False)),
        "worker-b": SimpleNamespace(enabled=True, injectable=SimpleNamespace(mcps=False)),
    }
    tool = _make_dag_tool(rows, {})

    async def fake_select(_binding: Any, task_text: str, _candidates: list[tuple[str, str]], **_kw: Any) -> str:
        await asyncio.sleep(0.3)
        return "worker-a" if "even" in task_text else "worker-b"

    monkeypatch.setattr("raven.agent.subagent.assignment.select_specialist_with_decision_model", fake_select)

    nodes = [
        {"id": f"n{i}", "subagent": "auto", "node_summary": "even" if i % 2 == 0 else "odd"}
        for i in range(5)
    ]
    start = time.perf_counter()
    resolved = await tool._resolve_auto_subagents(nodes)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.9
    assert [n["id"] for n in resolved] == [f"n{i}" for i in range(5)]
    assert [n["subagent"] for n in resolved] == ["worker-a", "worker-b", "worker-a", "worker-b", "worker-a"]


@pytest.mark.asyncio
async def test_perf3_preflight_parallel_preserves_order_and_first_error() -> None:
    @dataclass
    class _Grant:
        note: str

        def note_text(self) -> str:
            return self.note

    class _SlowBackend:
        kind = "acp"

        def __init__(self, label: str, delay: float) -> None:
            self._label = label
            self._delay = delay

        def resolve_mcp_grant(self, mcps: Any) -> _Grant:
            return _Grant(f"grant-{self._label}")

        async def resolve_mcp_grant_async(self, mcps: Any) -> _Grant:
            await asyncio.sleep(self._delay)
            return _Grant(f"grant-{self._label}")

    rows = {
        f"a{i}": SimpleNamespace(enabled=True, injectable=SimpleNamespace(mcps=True))
        for i in range(5)
    }
    backends = {f"a{i}": _SlowBackend(f"a{i}", 0.3 - i * 0.02) for i in range(5)}
    tool = _make_dag_tool(rows, backends)

    spec = SubAgentDagSpec(
        task_summary="perf3",
        nodes=[DagNodeSpec(id=f"n{i}", subagent=f"a{i}", prompt_template="do work") for i in range(5)],
    )
    start = time.perf_counter()
    preflight = await tool._preflight(spec)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.9
    assert list(preflight.backends.keys()) == [f"n{i}" for i in range(5)]
    assert preflight.notices == [f"node 'n{i}': grant-a{i}" for i in range(5)]

    bad_spec = SubAgentDagSpec(
        task_summary="perf3-bad",
        nodes=[
            DagNodeSpec(id="n0", subagent="a0", prompt_template="ok"),
            DagNodeSpec(id="n1", subagent="missing-first", prompt_template="bad1"),
            DagNodeSpec(id="n2", subagent="missing-second", prompt_template="bad2"),
        ],
    )
    with pytest.raises(DagValidationError, match="node 'n1' names unknown subagent 'missing-first'"):
        await tool._preflight(bad_spec)


def test_perf5_load_config_cached_parses_once_and_reloads_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"acp": {"maxBackgroundHoldSeconds": 120}}), encoding="utf-8")
    config_loader._invalidate_config_cache(cfg_path)

    calls = 0
    orig_load = config_loader.load_config

    def counted_load(path: Path | None = None) -> Config:
        nonlocal calls
        calls += 1
        return orig_load(path)

    monkeypatch.setattr(config_loader, "load_config", counted_load)
    monkeypatch.setattr(config_loader, "_ORIG_LOAD_CONFIG", counted_load)

    first = config_loader.load_config_cached(cfg_path)
    assert first.acp.max_background_hold_seconds == 120
    for _ in range(9):
        again = config_loader.load_config_cached(cfg_path)
        assert again is first
    assert calls == 1

    cfg_path.write_text(json.dumps({"acp": {"maxBackgroundHoldSeconds": 222}}), encoding="utf-8")
    st = cfg_path.stat()
    os.utime(cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    reloaded = config_loader.load_config_cached(cfg_path)
    assert reloaded.acp.max_background_hold_seconds == 222
    assert calls == 2


def test_perf5_mcp_config_changed_skips_redundant_model_dump_and_detects_edit() -> None:
    class _CountingServerConfig(MCPServerConfig):
        dump_calls: int = 0

        def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            object.__setattr__(self, "dump_calls", self.dump_calls + 1)
            return super().model_dump(*args, **kwargs)

    mgr = MCPConnectionManager(ToolRegistry())
    srv = _CountingServerConfig(command="npx", args=["-y", "srv"])
    conn = MCPConnection(name="s1", config=srv, state="connected")
    mgr._conns["s1"] = conn

    assert srv.dump_calls == 1
    for _ in range(10):
        assert mgr.config_changed({"s1": srv}) is False
    assert srv.dump_calls == 1

    edited = _CountingServerConfig(command="npx", args=["-y", "srv-v2"])
    assert mgr.config_changed({"s1": edited}) is True
    assert srv.dump_calls == 1
    assert edited.dump_calls == 1


def test_perf5_save_config_invalidates_cached_snapshot(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"acp": {"maxBackgroundHoldSeconds": 120}}), encoding="utf-8")
    config_loader._invalidate_config_cache(cfg_path)

    first = config_loader.load_config_cached(cfg_path)
    updated = first.model_copy(deep=True)
    updated.acp.max_background_hold_seconds = 333
    config_loader.save_config(updated, cfg_path)

    assert config_loader.load_config_cached(cfg_path).acp.max_background_hold_seconds == 333


@pytest.mark.asyncio
async def test_perf2_list_instances_is_safe_against_worker_thread_writes(tmp_path: Path) -> None:
    reg = InstanceRegistry(tmp_path / "subagent_instances.json")
    errors: list[BaseException] = []
    stop = False

    async def reader() -> None:
        while not stop:
            try:
                for row in reg.list_instances():
                    assert "sessionKey" in row
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return
            await asyncio.sleep(0)

    task = asyncio.create_task(reader())
    for i in range(40):
        await reg.upsert_dag_node("tui:s1", "run1", f"n{i}", "codex", "running")
        if i % 3 == 0:
            await reg.forget("tui:s1", "codex", f"n{i}")
    stop = True
    await task
    assert errors == []


@pytest.mark.asyncio
async def test_perf3_preflight_fails_fast_and_propagates_cancellation() -> None:
    probes: list[str] = []

    class _Backend:
        kind = "acp"

        def resolve_mcp_grant(self, mcps: Any) -> Any:
            raise AssertionError("sync resolver unused")

        async def resolve_mcp_grant_async(self, mcps: Any) -> Any:
            probes.append("probe")
            await asyncio.sleep(10)

    rows = {"a0": SimpleNamespace(enabled=True, injectable=SimpleNamespace(mcps=True))}
    tool = _make_dag_tool(rows, {"a0": _Backend()})
    bad = SubAgentDagSpec(
        task_summary="x",
        nodes=[
            DagNodeSpec(id="n0", subagent="missing", prompt_template="p"),
            DagNodeSpec(id="n1", subagent="a0", prompt_template="p"),
        ],
    )
    with pytest.raises(DagValidationError, match="node 'n0'"):
        await tool._preflight(bad)
    assert probes == []

    good = SubAgentDagSpec(task_summary="x", nodes=[DagNodeSpec(id="n1", subagent="a0", prompt_template="p")])
    task = asyncio.create_task(tool._preflight(good))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_perf5_cache_bypassed_when_load_config_patched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}", encoding="utf-8")
    sentinel = Config()
    monkeypatch.setattr(config_loader, "load_config", lambda path=None: sentinel)
    assert config_loader.load_config_cached(cfg_path) is sentinel
    assert config_loader.load_config_cached(cfg_path) is sentinel


def test_perf5_same_length_back_to_back_writes_are_seen(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"acp": {"maxBackgroundHoldSeconds": 111}}), encoding="utf-8")
    config_loader._invalidate_config_cache(cfg_path)
    assert config_loader.load_config_cached(cfg_path).acp.max_background_hold_seconds == 111
    st = cfg_path.stat()
    cfg_path.write_text(json.dumps({"acp": {"maxBackgroundHoldSeconds": 222}}), encoding="utf-8")
    os.utime(cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns))  # identical stat tuple
    assert config_loader.load_config_cached(cfg_path).acp.max_background_hold_seconds == 222


def test_perf5_concurrent_modification_during_load_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"acp": {"maxBackgroundHoldSeconds": 111}}), encoding="utf-8")
    config_loader._invalidate_config_cache(cfg_path)
    orig = config_loader.load_config
    fired = False

    def racing(path: Path | None = None) -> Config:
        nonlocal fired
        cfg = orig(path)
        if not fired:
            fired = True
            cfg_path.write_text(json.dumps({"acp": {"maxBackgroundHoldSeconds": 222}}), encoding="utf-8")
        return cfg

    monkeypatch.setattr(config_loader, "load_config", racing)
    monkeypatch.setattr(config_loader, "_ORIG_LOAD_CONFIG", racing)
    assert config_loader.load_config_cached(cfg_path).acp.max_background_hold_seconds == 111
    assert config_loader.load_config_cached(cfg_path).acp.max_background_hold_seconds == 222
