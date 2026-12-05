"""Exercise bounded Windows process-tree teardown without launching taskkill."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from raven.sandbox import direct_executor as mod
from raven.sandbox.direct_executor import DirectExecutor


@pytest.mark.parametrize("first_failure", [1, PermissionError("locked")])
@pytest.mark.parametrize("second_code", [0, 128, 1])
def test_taskkill_backs_off_before_retry_and_warns_only_on_failure(monkeypatch, first_failure, second_code):
    events = []
    outcomes = iter((first_failure, second_code))

    def run(command, **kwargs):
        assert command == ["taskkill", "/PID", "4242", "/T", "/F"]
        assert kwargs["timeout"] == mod._WIN_TASKKILL_TIMEOUT_S
        events.append("taskkill")
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(returncode=outcome)

    monkeypatch.delattr(mod.os, "killpg", raising=False)
    monkeypatch.setattr(mod.sys, "platform", "win32")
    monkeypatch.setattr(mod.subprocess, "run", run)
    monkeypatch.setattr(mod, "time", SimpleNamespace(sleep=lambda delay: events.append(("sleep", delay))), raising=False)
    warning = Mock()
    monkeypatch.setattr(mod.logger, "warning", warning)
    process = SimpleNamespace(kill=lambda: events.append("kill"))

    DirectExecutor._kill_process_group(process, 4242)

    assert events == ["taskkill", ("sleep", 0.05), "taskkill", "kill"]
    assert warning.call_count == (1 if second_code == 1 else 0)
    if second_code == 1:
        assert warning.call_args.args[1] == 4242


def test_taskkill_timeout_warns_and_falls_back_without_retry(monkeypatch):
    run = Mock(side_effect=mod.subprocess.TimeoutExpired("taskkill", mod._WIN_TASKKILL_TIMEOUT_S))
    sleep, warning, kill = Mock(), Mock(), Mock()
    monkeypatch.delattr(mod.os, "killpg", raising=False)
    monkeypatch.setattr(mod.sys, "platform", "win32")
    monkeypatch.setattr(mod.subprocess, "run", run)
    monkeypatch.setattr(mod, "time", SimpleNamespace(sleep=sleep), raising=False)
    monkeypatch.setattr(mod.logger, "warning", warning)

    DirectExecutor._kill_process_group(SimpleNamespace(kill=kill), 4242)

    run.assert_called_once()
    sleep.assert_not_called()
    warning.assert_called_once()
    kill.assert_called_once()
