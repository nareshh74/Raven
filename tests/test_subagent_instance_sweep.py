"""Regression coverage for stale instance reconciliation at gateway startup."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

from raven.agent.subagent import instances as mod
from raven.agent.subagent.instances import InstanceRegistry


def _row(handle: str, status: str, updated_ms: int) -> dict[str, object]:
    return {
        "kind": "cli",
        "sessionKey": "s",
        "agent": "Raven-Research",
        "handle": handle,
        "status": status,
        "createdAtMs": 1,
        "updatedAtMs": updated_ms,
    }


def test_sweep_persists_interrupted_for_stale_running_only(tmp_path: Path) -> None:
    path = tmp_path / "reg.json"
    now_ms = int(time.time() * 1000)
    rows = [_row("old", "running", 1), _row("fresh", "running", now_ms), _row("done", "completed", 1)]
    path.write_text(json.dumps({"version": 1, "instances": rows}), encoding="utf-8")
    assert InstanceRegistry(path).sweep_stale_running() == 1
    on_disk = {r["handle"]: r["status"] for r in json.loads(path.read_text(encoding="utf-8"))["instances"]}
    assert on_disk == {"old": "interrupted", "fresh": "running", "done": "completed"}


def test_sweep_holds_write_transaction_across_load_and_flush(tmp_path, monkeypatch):
    path = tmp_path / "reg.json"
    path.write_text(json.dumps({"version": 1, "instances": [_row("old", "running", 1)]}), encoding="utf-8")
    registry = InstanceRegistry(path)
    transaction = mod.write_transaction
    active = False

    @contextmanager
    def tracked_transaction(target):
        nonlocal active
        assert target == path
        with transaction(target):
            active = True
            try:
                yield
            finally:
                active = False

    def guarded(operation):
        def run():
            assert active, "registry I/O must hold the cross-process write transaction"
            return operation()
        return run

    monkeypatch.setattr(mod, "write_transaction", tracked_transaction)
    monkeypatch.setattr(registry, "_load", guarded(registry._load))
    monkeypatch.setattr(registry, "_flush", guarded(registry._flush))
    assert registry.sweep_stale_running() == 1
    assert InstanceRegistry(path).list_instances()[0]["status"] == "interrupted"


def test_sweep_reports_failed_persistence(tmp_path, monkeypatch):
    path = tmp_path / "reg.json"
    path.write_text(json.dumps({"version": 1, "instances": [_row("old", "running", 1)]}), encoding="utf-8")
    registry = InstanceRegistry(path)
    warnings = []

    def fail():
        raise OSError("disk unavailable")

    monkeypatch.setattr(registry, "_flush", fail)
    monkeypatch.setattr(mod.logger, "warning", lambda *args: warnings.append(args))
    assert registry.sweep_stale_running() == 1
    assert warnings and "disk unavailable" in str(warnings[0])
    assert InstanceRegistry(path).list_instances()[0]["status"] == "running"
