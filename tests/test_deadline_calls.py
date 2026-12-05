"""Exercise configured LLM deadlines at production call sites."""

import asyncio

import pytest
from pydantic import ValidationError

from raven.agent.loop import AgentLoop
from raven.agent.loop.bundles import EngineWiring, TurnPolicy
from raven.agent.loop.recovery import RecoveryLimits
from raven.agent.subagent.backends.raven_loop import RavenLoopBackend
from raven.config.schema import AgentDefaults
from raven.providers.base import ErrorClassification, LLMProvider, LLMResponse
from raven.providers.deadline import LLMDeadlineExceeded


class Provider(LLMProvider):
    _CHAT_RETRY_DELAYS = ()

    def __init__(self, mode):
        super().__init__(api_key="test")
        self.mode = mode
        self.calls = 0

    def get_default_model(self):
        return "stub"

    async def chat(self, messages, tools=None, model=None, max_tokens=4096, temperature=0.7, **kwargs):
        self.calls += 1
        if self.mode == "wait":
            await asyncio.sleep(10)
        if self.mode == "timeout":
            raise TimeoutError("provider timeout")
        if self.mode == "error":
            return LLMResponse(content="error", finish_reason="error", error_classification=ErrorClassification("server", retryable=True))
        if self.mode == "empty":
            return LLMResponse(content="", finish_reason="stop")
        return LLMResponse(content="answer", finish_reason="stop")


def test_config():
    assert AgentDefaults().llm_deadline_seconds is None
    assert AgentDefaults.model_validate({"llmDeadlineSeconds": 0.1}).llm_deadline_seconds == 0.1
    for value in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            AgentDefaults(llm_deadline_seconds=value)


@pytest.mark.asyncio
async def test_main_deadline_covers_retry_wait(tmp_path):
    provider = Provider("error")
    loop = AgentLoop(provider=provider, workspace=tmp_path, model="stub", engine=EngineWiring(llm_deadline_seconds=0.05), policy=TurnPolicy(max_iterations=2, empty_recovery=RecoveryLimits(llm_error_retry_delays=(1.0,))))
    with pytest.raises(LLMDeadlineExceeded):
        await loop._run_agent_loop([{"role": "user", "content": "go"}])
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_empty_retry_wait_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr("raven.agent.loop.turn_path.empty_retry_delay", lambda _: 1.0)
    provider = Provider("empty")
    loop = AgentLoop(provider=provider, workspace=tmp_path, model="stub", engine=EngineWiring(llm_deadline_seconds=0.05))
    with pytest.raises(LLMDeadlineExceeded):
        await loop._run_agent_loop([{"role": "user", "content": "go"}])
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_exhaustion_synthesis_deadline_falls_back(tmp_path):
    provider = Provider("wait")
    loop = AgentLoop(provider=provider, workspace=tmp_path, model="stub", engine=EngineWiring(llm_deadline_seconds=0.05))
    result = await loop._synthesize_final_on_exhaustion([], "stub", [], fallback="fallback")
    assert result == "fallback"
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_subagent_timeout_and_default(tmp_path):
    provider = Provider("wait")
    backend = RavenLoopBackend(provider=provider, model="stub", agent_home=tmp_path, llm_deadline_seconds=0.05)
    with pytest.raises(LLMDeadlineExceeded):
        await backend.run("go", task_id="t1", workspace=tmp_path, executor=None)
    provider = Provider("answer")
    backend = RavenLoopBackend(provider=provider, model="stub", agent_home=tmp_path)
    result = await backend.run("go", task_id="t2", workspace=tmp_path, executor=None)
    assert "answer" in result


@pytest.mark.asyncio
async def test_litellm_requests_disable_sdk_retries(monkeypatch):
    from raven.providers import litellm_provider
    from raven.providers.litellm_provider import LiteLLMProvider

    seen: list[dict] = []

    async def fake(**kwargs):
        seen.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(litellm_provider, "acompletion", fake)
    provider = LiteLLMProvider(api_key="k", default_model="openai/gpt-4o")
    await provider.chat([{"role": "user", "content": "x"}])
    try:
        async for _ in provider.chat_stream([{"role": "user", "content": "x"}]):
            pass
    except RuntimeError:
        pass
    assert seen and all(kw.get("max_retries") == 0 for kw in seen)
