"""End-to-end deadlines for provider retry, routing and streaming."""

import asyncio
import time
import pytest

from raven.contracts.llm_provider import ChatDelta, ErrorClassification, GenerationSettings, LLMResponse
from raven.providers.base import LLMProvider
from raven.providers.deadline import LLMDeadlineExceeded, llm_deadline
from raven.providers.lazy import LazyProvider
from raven.providers.per_model_provider import PerModelProvider
from raven.providers.resolving_provider import ResolvingProvider
from raven.providers.streaming import stream_llm_call


class StallProvider(LLMProvider):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.closed = False

    def get_default_model(self):
        return "model"

    async def chat(self, messages, tools=None, model=None, max_tokens=None, temperature=None,
                   reasoning_effort=None, tool_choice=None):
        self.calls += 1
        await asyncio.Event().wait()

    async def chat_stream(self, messages, tools=None, model=None):
        self.calls += 1
        try:
            await asyncio.Event().wait()
            yield ChatDelta(content="unreachable")
        finally:
            self.closed = True


def soon():
    return time.monotonic() + 0.05


async def test_retry_expired_and_stalled():
    provider = StallProvider()
    with pytest.raises(LLMDeadlineExceeded):
        await provider.chat_with_retry([], deadline=time.monotonic() - 1)
    assert provider.calls == 0
    with pytest.raises(LLMDeadlineExceeded):
        await provider.chat_with_retry([], deadline=soon())
    assert provider.calls == 1


async def test_retry_wait_is_in_budget(monkeypatch):
    provider = StallProvider()
    provider._CHAT_RETRY_DELAYS = (10,)
    provider._jittered = lambda delay: delay
    waits = []
    sleep = asyncio.sleep

    async def record_sleep(delay):
        waits.append(delay)
        await sleep(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)

    async def failing_chat(**kwargs):
        provider.calls += 1
        return LLMResponse(content="temporary", finish_reason="error", error_classification=ErrorClassification("network", retryable=True))

    provider.chat = failing_chat
    with pytest.raises(LLMDeadlineExceeded):
        await provider.chat_with_retry([], deadline=soon())
    assert provider.calls == 1
    assert len(waits) == 1
    assert 0 < waits[0] <= 0.05


async def test_stream_expired_and_stalled_closes_generator():
    provider = StallProvider()
    with pytest.raises(LLMDeadlineExceeded):
        await stream_llm_call(provider, messages=[], tools=None, model=None, deadline=time.monotonic() - 1)
    assert provider.calls == 0
    with pytest.raises(LLMDeadlineExceeded):
        await stream_llm_call(provider, messages=[], tools=None, model=None, deadline=soon())
    assert provider.calls == 1
    assert provider.closed


async def test_stream_retry_wait_is_in_budget():
    provider = StallProvider()

    async def failing_stream(messages, tools=None, model=None):
        provider.calls += 1
        raise ConnectionError("upstream")
        yield

    provider.chat_stream = failing_stream
    provider.classify_error = lambda exc: ErrorClassification("network", retryable=True)
    with pytest.raises(LLMDeadlineExceeded):
        await stream_llm_call(provider, messages=[], tools=None, model=None, max_reconnects=1,
                              retry_delays=(10,), deadline=soon())
    assert provider.calls == 2


async def test_stream_callback_is_in_budget():
    provider = StallProvider()

    async def stream(messages, tools=None, model=None):
        yield ChatDelta(content="answer")

    async def callback(text):
        await asyncio.Event().wait()

    provider.chat_stream = stream
    with pytest.raises(LLMDeadlineExceeded):
        await stream_llm_call(provider, messages=[], tools=None, model=None, on_token_delta=callback, deadline=soon())


async def test_upstream_timeout_is_not_deadline_and_cancellation_propagates():
    with pytest.raises(TimeoutError) as caught:
        async with llm_deadline(soon()):
            raise TimeoutError("upstream")
    assert type(caught.value) is TimeoutError
    provider = StallProvider()
    task = asyncio.create_task(provider.chat_with_retry([], deadline=time.monotonic() + 10))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_strict_routed_providers_and_whole_fallback_budget():
    calls = []

    class Strict:
        generation = GenerationSettings()
        def get_default_model(self):
            return "first"
        def can_serve(self, model):
            return True
        async def chat_with_retry(self, messages, tools=None, model=None, fallback_models=None):
            calls.append(model)
            if model == "first":
                await asyncio.sleep(0)
                return LLMResponse(content="unavailable", finish_reason="error", error_classification=ErrorClassification("network", should_fallback=True))
            await asyncio.Event().wait()

    strict = Strict()
    routed = PerModelProvider([], fallback=strict)
    with pytest.raises(LLMDeadlineExceeded):
        await routed.chat_with_retry([], model="first", fallback_models=["second"], deadline=soon())
    assert calls == ["first", "second"]

    resolving = object.__new__(ResolvingProvider)
    resolving._pick = lambda model: strict
    lazy = LazyProvider(lambda: strict, "first", GenerationSettings())
    for wrapper in (resolving, lazy):
        with pytest.raises(LLMDeadlineExceeded):
            await wrapper.chat_with_retry([], model="second", deadline=soon())


async def test_deadline_reports_suppressed_cancellation():
    with pytest.raises(LLMDeadlineExceeded):
        async with llm_deadline(soon()):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass


async def test_without_deadline_keeps_success():
    provider = StallProvider()
    async def success(**kwargs):
        return LLMResponse(content="ok", finish_reason="stop")
    provider.chat = success
    assert (await provider.chat_with_retry([])).content == "ok"


async def test_nested_deadline_keeps_the_earliest_shared_budget():
    from raven.providers.deadline import Deadline, current_deadline

    outer = Deadline(time.monotonic() + 0.05)
    async with llm_deadline(outer):
        async with llm_deadline(time.monotonic() + 10):
            assert current_deadline() is outer
            assert 0 < outer.clamp(10) <= 0.05
        assert current_deadline() is outer
    assert current_deadline() is None
