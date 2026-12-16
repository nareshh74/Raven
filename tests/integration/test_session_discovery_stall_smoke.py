"""Replay a stalled discovery turn through the real AgentLoop without external LLMs."""

from __future__ import annotations

import pytest

from raven.agent.loop import AgentLoop
from raven.agent.loop.bundles import ToolWiring, TurnPolicy
from raven.agent.task_board.board import Board, TaskGroup
from raven.agent.task_board.recall import list_groups
from raven.contracts.tool import Tool
from raven.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from raven.spine.message import ChatType, Source
from raven.spine.turn import Origin, TurnRequest


class _Discovery(Tool):
    def __init__(self, name):
        self._name = name
        self._ticks = 0
        self._board = Board(
            groups=[
                TaskGroup(
                    id="g1",
                    title="Sync",
                    summary="Task sync is pending",
                    status="running",
                    created_at=0,
                    updated_at=0,
                )
            ],
            unassigned=[],
        )

    @property
    def name(self):
        return self._name

    @property
    def description(self):
        return "Replay a discovery answer."

    @property
    def parameters(self):
        return {"type": "object", "properties": {}, "additionalProperties": True}

    async def execute(self, **arguments):
        if self.name == "task_board":
            self._ticks += 1
            return list_groups(self._board, now_ms=self._ticks * 60_000)
        return {
            "read_skill": "The orchestration skill: delegate, verify, stop.",
            "read_file": "The same instructions already read.",
            "tool_search": "Available tools: task, read_file, read_skill.",
        }[self.name]


class _TurnTwoReplay(LLMProvider):
    def __init__(self):
        super().__init__(api_key="test")
        self.iterations = 0
        self.snapshots = []

    async def chat(self, messages, tools=None, **kwargs):
        self.snapshots.append([dict(message) for message in messages])
        if tools is None:
            return LLMResponse(content="Stopped repeated discovery; no work completed.", finish_reason="stop")
        self.iterations += 1
        tool = ("read_skill", "read_file", "tool_search", "task_board")[(self.iterations - 1) % 4]
        arguments = {
            "read_skill": {"name": "orchestration", "section": f"## quota {self.iterations}"},
            "read_file": {"path": "SKILL.md", "offset": self.iterations * 30},
            "tool_search": {"query": f"delegate task tools wording {self.iterations}"},
            "task_board": {"action": "recall", "query": f"sync status {self.iterations}"},
        }[tool]
        return LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(id=f"c{self.iterations}", name=tool, arguments=arguments)],
            finish_reason="tool_calls",
        )

    def get_default_model(self):
        return "stub"


@pytest.mark.asyncio
async def test_turn_two_replay_stops_with_append_only_history(tmp_path, monkeypatch):
    provider = _TurnTwoReplay()
    agent = AgentLoop(
        provider=provider,
        workspace=tmp_path,
        model="stub",
        policy=TurnPolicy(max_iterations=100),
        tools=ToolWiring(restrict_to_workspace=True),
    )
    for name in ("read_skill", "read_file", "tool_search", "task_board"):
        agent.tools.register(_Discovery(name))
    outcomes = []
    run = agent._run_agent_loop

    async def capture(*args, **kwargs):
        outcome = await run(*args, **kwargs)
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(agent, "_run_agent_loop", capture)
    await agent._process_message(
        TurnRequest(
            origin=Origin.USER,
            source=Source(channel="test", chat_id="c1", sender_id="user", chat_type=ChatType.DM),
            text="Replay Turn 2 discovery before starting work.",
        ),
        session_key="s1",
    )
    assert provider.iterations <= 20
    assert next(value for value in outcomes[-1] if hasattr(value, "stopped_by")).stopped_by == "stalled_tool"
    for before, after in zip(provider.snapshots, provider.snapshots[1:]):
        historical = [message for message in before if message["role"] in {"assistant", "tool"}]
        assert [message for message in after if message["role"] in {"assistant", "tool"}][: len(historical)] == historical
