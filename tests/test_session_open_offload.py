"""Session-open work must not hold the event loop, and must touch live state only on it."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Any

from raven.proactive_engine.sentinel.attention_updater import AttentionUpdater
from raven.rpc.methods import console as console_module
from raven.rpc.methods import subagents as subagents_module

BLOCK_S = 0.4


async def _ticks_while(coro) -> tuple[Any, int]:
    """Run ``coro`` beside a 10 ms ticker; return its result and the tick count."""
    ticks = 0
    stop = False

    async def ticker() -> None:
        nonlocal ticks
        while not stop:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        result = await coro
    finally:
        stop = True
        await task
    return result, ticks


class _SlowProducer:
    SECTION_HEADER = "## slow"

    def should_run(self, now: datetime) -> bool:
        return True

    def compute_body(self, now: datetime) -> str:  # blocking, sync
        time.sleep(BLOCK_S)
        return "body"


async def test_update_runs_a_blocking_producer_off_the_loop(monkeypatch) -> None:
    updater = AttentionUpdater(memory_store=object(), producers=[_SlowProducer()])
    seen: dict = {}
    monkeypatch.setattr(updater, "_splice_and_write", lambda bodies: seen.update(bodies) or {"## slow": True})

    result, ticks = await _ticks_while(updater.update())

    assert result == {"## slow": True}
    assert seen == {"## slow": "body"}
    assert ticks >= 10  # a blocked loop would tick ~0 times in 0.4 s


# -- ext.list: live state on the loop, slow disk work off it -----------------


def _fake_loop(main_thread: int, touched: list[tuple[str, bool]]):
    """A loop whose live structures record which thread reads them."""

    def mark(what: str) -> None:
        touched.append((what, threading.get_ident() == main_thread))

    class _Tools:
        @property
        def tool_names(self):
            mark("tool_names")
            return ["alpha"]

        def origin_of(self, name):
            mark("origin_of")
            return None

        def get(self, name):
            mark("get")
            return SimpleNamespace(description="d")

        def withheld_names(self):
            # Re-reads config files and probes for a browser in the real registry:
            # seconds of blocking, and the cause of the ~10 s boot stall when it ran on the loop.
            mark("withheld_names")
            time.sleep(BLOCK_S)
            return frozenset()

        def offers(self, tool, withheld=None):
            mark("offers")
            return True

    class _Mgr:
        def status(self):
            mark("mcp_status")
            return []

    return SimpleNamespace(
        context=SimpleNamespace(skills=None),
        tools=_Tools(),
        mcp_manager_if_started=_Mgr(),
    )


async def test_ext_list_reads_live_loop_state_on_the_loop_and_slow_work_off_it(monkeypatch) -> None:
    main = threading.get_ident()
    touched: list[tuple[str, bool]] = []
    disk: list[bool] = []

    from raven.config import loader as config_loader
    from raven.config import raven as raven_config

    def slow_load_config():
        disk.append(threading.get_ident() != main)
        time.sleep(BLOCK_S)
        return SimpleNamespace(tools=SimpleNamespace(mcp_servers={}), workspace_path=None)

    monkeypatch.setattr(config_loader, "load_config", slow_load_config)
    monkeypatch.setattr(
        raven_config,
        "load_raven_config",
        lambda: SimpleNamespace(skill_forge=None, plugins=SimpleNamespace(disabled=[])),
    )
    monkeypatch.setattr("raven.core.plugin_stack.discover_plugins", lambda ec: [])
    monkeypatch.setattr(console_module, "_hub_marker_name", lambda: None)
    loop = _fake_loop(main, touched)

    result, ticks = await _ticks_while(console_module.ext_list({}, agent_loop_factory=lambda: loop))

    assert touched, "the fake loop was never read"
    slow = {what for what, on_loop in touched if not on_loop}
    assert slow == {"withheld_names", "offers"}, touched  # the slow off-switch read runs on the worker
    assert all(on_loop for what, on_loop in touched if what not in slow), touched  # live structures stay on the loop
    assert disk and all(disk)  # the slow config read ran on a worker
    assert ticks >= 10
    assert [t["name"] for t in result["tools"]][:1] == ["alpha"]
    assert set(result) == {"skills", "plugins", "tools", "mcp"}


# -- subagents.list ----------------------------------------------------------


async def test_subagents_list_does_its_disk_work_on_a_worker_and_keeps_its_shape(monkeypatch, tmp_path) -> None:
    main = threading.get_ident()
    cfg = tmp_path / "config.json"
    cfg.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("raven.home._current_config_path", cfg)
    seen: list[bool] = []
    real_prepare = subagents_module._prepare_rows_sync

    def slow_prepare():
        seen.append(threading.get_ident() != main)
        time.sleep(BLOCK_S)
        return real_prepare()

    monkeypatch.setattr(subagents_module, "_prepare_rows_sync", slow_prepare)

    result, ticks = await _ticks_while(subagents_module.subagents_list({"probe": False}))

    assert seen == [True]
    assert ticks >= 10
    assert set(result) == {"rows"} and result["rows"]
    row = result["rows"][0]
    assert {"name", "configured", "enabled", "preset"} <= set(row)


# -- session.list & metadata peek -------------------------------------------


async def test_session_list_offloads_scan_off_event_loop(monkeypatch, tmp_path) -> None:
    from raven.rpc.methods import session as session_module
    from raven.session.manager import SessionManager

    main = threading.get_ident()
    mgr = SessionManager(tmp_path)
    s = mgr.get_or_create("tui:one")
    s.add_message("user", "hello")
    mgr.save(s)

    seen: list[bool] = []
    real_list = mgr.list_sessions

    def slow_list(*args, **kwargs):
        seen.append(threading.get_ident() != main)
        time.sleep(BLOCK_S)
        return real_list(*args, **kwargs)

    monkeypatch.setattr(mgr, "list_sessions", slow_list)
    monkeypatch.setattr(session_module, "manager_for", lambda loop, cfg: mgr)
    monkeypatch.setattr(session_module, "_auto_archive_stale", lambda m, e: None)

    result, ticks = await _ticks_while(session_module.session_list({"channels": ["tui"]}))

    assert seen == [True]
    assert ticks >= 10
    assert [row["id"] for row in result["sessions"]] == ["tui:one"]


def test_metadata_readers_use_peek_metadata_without_full_transcript_load(tmp_path, monkeypatch) -> None:
    from raven.agent import knowledge_scope, session_effort
    from raven.agent.workdir import WorkdirPolicy, WorkdirResolver
    from raven.session.manager import SessionManager

    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()

    mgr = SessionManager(home)
    sess = mgr.get_or_create("tui:readers")
    sess.add_message("user", "hello " + ("z" * 4000))
    sess.metadata[knowledge_scope.METADATA_KEY] = ["kb-alpha"]
    sess.metadata[session_effort.METADATA_KEY] = "high"
    sess.metadata["workdir"] = str(proj)
    mgr.save(sess)
    mgr.invalidate("tui:readers")

    def _forbid_load(*args, **kwargs):
        raise AssertionError("metadata readers must not trigger full transcript _load")

    monkeypatch.setattr(mgr, "_load", _forbid_load)

    assert knowledge_scope.read(mgr, "tui:readers") == ("kb-alpha",)
    assert session_effort.read(mgr, "tui:readers") == "high"
    resolver = WorkdirResolver(WorkdirPolicy.LAUNCH_DIR, agent_home=home, sessions=mgr)
    assert resolver._persisted("tui:readers") == proj.resolve()

