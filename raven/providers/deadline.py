"""Cooperative end-to-end deadline for LLM operations.

The deadline is an absolute ``time.monotonic()`` timestamp. An absent
value leaves the operation unchanged. Asyncio cancellation is cooperative:
blocking synchronous code and cancellation-resistant cleanup can delay it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Awaitable, TypeVar

if TYPE_CHECKING:
    from raven.contracts.llm_provider import LLMResponse


class LLMDeadlineExceeded(TimeoutError):
    """The caller's end-to-end LLM deadline expired."""

    def __init__(self, message: str = "LLM deadline exceeded", *, partial_response: LLMResponse | None = None):
        super().__init__(message)
        self.partial_response = partial_response


@dataclass(frozen=True)
class Deadline:
    """One absolute monotonic budget shared by every nested retry."""

    expires_at: float

    def remaining(self) -> float:
        return max(0.0, self.expires_at - time.monotonic())

    def clamp(self, timeout: float) -> float:
        return min(timeout, self.remaining())

    def expired(self) -> bool:
        return self.remaining() <= 0

    def check(self) -> None:
        if self.expired():
            raise LLMDeadlineExceeded("LLM deadline exceeded")


_CURRENT: ContextVar[Deadline | None] = ContextVar("llm_deadline", default=None)
_T = TypeVar("_T")


def current_deadline() -> Deadline | None:
    """Read the budget without adding kwargs to third-party provider signatures."""
    return _CURRENT.get()


async def wait_for_deadline(awaitable: Awaitable[_T], timeout: float) -> _T:
    """Clamp a local wait while retaining the end-to-end timeout's identity."""
    deadline = current_deadline()
    try:
        result = await asyncio.wait_for(awaitable, deadline.clamp(timeout) if deadline else timeout)
    except TimeoutError:
        if deadline is not None:
            deadline.check()
        raise
    if deadline is not None:
        deadline.check()
    return result


async def deadline_sleep(delay: float) -> None:
    """Spend retry backoff from the same budget as the request."""
    deadline = current_deadline()
    if deadline is not None:
        deadline.check()
    await asyncio.sleep(deadline.clamp(delay) if deadline else delay)
    if deadline is not None:
        deadline.check()


@asynccontextmanager
async def llm_deadline(deadline: Deadline | float | None = None) -> AsyncIterator[None]:
    """Bound an awaitable operation to a monotonic end-to-end deadline."""
    inherited = current_deadline()
    if isinstance(deadline, (float, int)):
        deadline = Deadline(deadline)
    if inherited is not None and (deadline is None or inherited.expires_at <= deadline.expires_at):
        deadline = inherited
    if deadline is None:
        yield
        return
    deadline.check()
    timer = asyncio.timeout_at(asyncio.get_running_loop().time() + deadline.remaining())
    token = _CURRENT.set(deadline)
    try:
        try:
            async with timer:
                yield
        except LLMDeadlineExceeded:
            raise
        except TimeoutError as exc:
            if timer.expired():
                raise LLMDeadlineExceeded("LLM deadline exceeded") from exc
            raise
        if timer.expired():
            raise LLMDeadlineExceeded("LLM deadline exceeded")
        deadline.check()
    finally:
        _CURRENT.reset(token)
