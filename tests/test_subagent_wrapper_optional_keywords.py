"""Regression tests for optional keyword forwarding through backend wrappers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from raven.agent.subagent.backends.base import filter_run_kwargs, optional_keyword
from raven.agent.subagent.backends.routing import RouteTarget, RoutingBackend
from raven.agent.subagent.dag_tool import _CharteredBackend, _DispatchBackend, _WorkerBackend


class _AcpLikeBackend:
    """Explicit signature matching AcpAgentBackend: no autopilot_policy, no **kwargs."""

    kind = "acp"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        task: str,
        *,
        task_id: str,
        workspace: Path,
        executor: Any,
        session_key: str | None = None,
        instance: str | None = None,
        mode: str | None = None,
        authored_task: str | None = None,
    ) -> str:
        self.calls.append(
            {
                "task": task,
                "task_id": task_id,
                "workspace": workspace,
                "executor": executor,
                "session_key": session_key,
                "instance": instance,
                "mode": mode,
                "authored_task": authored_task,
            }
        )
        return "acp-ok"


class _RavenLoopLikeBackend:
    """Explicit signature matching RavenLoopBackend: accepts autopilot_policy."""

    kind = "raven-loop"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        task: str,
        *,
        task_id: str,
        workspace: Path,
        executor: Any,
        session_key: str | None = None,
        instance: str | None = None,
        mode: str | None = None,
        authored_task: str | None = None,
        autopilot_policy: Any = None,
    ) -> str:
        self.calls.append(
            {
                "task": task,
                "task_id": task_id,
                "workspace": workspace,
                "executor": executor,
                "session_key": session_key,
                "instance": instance,
                "mode": mode,
                "authored_task": authored_task,
                "autopilot_policy": autopilot_policy,
            }
        )
        return "loop-ok"


class _Instances:
    def list_instances(self, session_key: str | None = None) -> list[dict[str, Any]]:
        return []


def _wrap(wrapper_kind: str, backend: Any) -> Any:
    if wrapper_kind == "dispatch":
        return _DispatchBackend(backend, drop_mcps=True)
    if wrapper_kind == "worker":
        return _WorkerBackend(backend, charter="BRIEF\n\n")
    if wrapper_kind == "chartered":
        return _CharteredBackend(backend, {})
    if wrapper_kind == "nested":
        return _CharteredBackend(_WorkerBackend(_DispatchBackend(backend, drop_mcps=True), charter="BRIEF\n\n"), {})
    raise AssertionError(wrapper_kind)


@pytest.mark.parametrize("wrapper_kind", ["dispatch", "worker", "chartered", "nested"])
async def test_wrappers_gate_autopilot_policy_for_acp_like_backend(wrapper_kind: str) -> None:
    inner = _AcpLikeBackend()
    wrapped = _wrap(wrapper_kind, inner)
    policy = object()

    assert optional_keyword(wrapped, "autopilot_policy", policy) == {}
    assert optional_keyword(wrapped, "authored_task", "prompt") == {"authored_task": "prompt"}
    assert filter_run_kwargs(wrapped, {"autopilot_policy": policy, "mode": "auto"}) == {"mode": "auto"}

    res = await wrapped.run(
        "do work",
        task_id="n1",
        workspace=Path("/tmp"),
        executor=None,
        mode="auto",
        authored_task="raw prompt",
        autopilot_policy=policy,
    )
    assert res == "acp-ok"
    assert len(inner.calls) == 1
    assert inner.calls[0]["authored_task"] == "raw prompt"
    assert inner.calls[0]["mode"] == "auto"


@pytest.mark.parametrize("wrapper_kind", ["dispatch", "worker", "chartered", "nested"])
async def test_wrappers_forward_autopilot_policy_for_raven_loop_like_backend(wrapper_kind: str) -> None:
    inner = _RavenLoopLikeBackend()
    wrapped = _wrap(wrapper_kind, inner)
    policy = object()

    assert optional_keyword(wrapped, "autopilot_policy", policy) == {"autopilot_policy": policy}
    assert filter_run_kwargs(wrapped, {"autopilot_policy": policy, "mode": "auto"}) == {
        "autopilot_policy": policy,
        "mode": "auto",
    }

    res = await wrapped.run(
        "do work",
        task_id="n1",
        workspace=Path("/tmp"),
        executor=None,
        mode="auto",
        authored_task="raw prompt",
        autopilot_policy=policy,
    )
    assert res == "loop-ok"
    assert len(inner.calls) == 1
    assert inner.calls[0]["autopilot_policy"] is policy
    assert inner.calls[0]["authored_task"] == "raw prompt"


async def test_routing_backend_drops_autopilot_policy_for_acp_target_and_forwards_to_raven_loop() -> None:
    acp_primary = _AcpLikeBackend()
    loop_target = _RavenLoopLikeBackend()
    policy = object()

    async def pick_primary(_menu: Any, _task: str, _default: str) -> str | None:
        return "Primary"

    async def pick_loop(_menu: Any, _task: str, _default: str) -> str | None:
        return "Loop"

    entry = RoutingBackend(
        "Primary",
        acp_primary,
        [RouteTarget("Loop", "in-process loop", loop_target, "", "", (), "", "")],
        instances=_Instances(),
    )

    entry.set_router(pick_primary)
    res_acp = await entry.run(
        "task a",
        task_id="t1",
        workspace=Path("/tmp"),
        executor=None,
        mode="auto",
        authored_task="raw a",
        autopilot_policy=policy,
    )
    assert res_acp == "acp-ok"
    assert len(acp_primary.calls) == 1
    assert acp_primary.calls[0]["authored_task"] == "raw a"
    assert acp_primary.calls[0]["mode"] == "auto"

    entry.set_router(pick_loop)
    res_loop = await entry.run(
        "task b",
        task_id="t2",
        workspace=Path("/tmp"),
        executor=None,
        mode="auto",
        authored_task="raw b",
        autopilot_policy=policy,
    )
    assert res_loop == "loop-ok"
    assert len(loop_target.calls) == 1
    assert loop_target.calls[0]["autopilot_policy"] is policy
    assert loop_target.calls[0]["authored_task"] == "raw b"
