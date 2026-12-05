"""Exercise source cooldown and ownership of detached router searches."""

from __future__ import annotations

import asyncio
import gc

import pytest

from raven.memory_engine.skill_forge import router as mod
from raven.memory_engine.skill_forge.router import SkillForgeRouter


class _Bad:
    name = "bad"
    weight = 1.0

    def __init__(self) -> None:
        self.calls = 0

    async def search(self, query, history, k):
        self.calls += 1
        raise RuntimeError("403")


@pytest.mark.asyncio
async def test_failed_source_is_skipped_during_cooldown(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
    src = _Bad()
    r = SkillForgeRouter([src])
    _, unavailable = await r.select_with_status("q", [])
    assert unavailable == ["bad"] and src.calls == 1
    await r.select_with_status("q", [])
    assert src.calls == 1
    now[0] += mod.SOURCE_COOLDOWN_S + 1
    await r.select_with_status("q", [])
    assert src.calls == 2


@pytest.mark.asyncio
async def test_cancelled_source_is_unavailable_instead_of_cancelling_selection():
    class Cancelled(_Bad):
        async def search(self, query, history, k):
            raise asyncio.CancelledError

    hits, unavailable = await SkillForgeRouter([Cancelled()]).select_with_status("q", [], timeout=0.1)
    assert hits == []
    assert unavailable == ["bad"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_caller", [False, True])
async def test_detached_cleanup_exception_is_retrieved_without_waiting(monkeypatch, cancel_caller):
    router = SkillForgeRouter([_Bad()])
    started, release, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()
    errors = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()

    async def search(*args):
        started.set()
        try:
            await asyncio.Future()
        finally:
            await release.wait()
            cleaned.set()
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(router, "_safe_search", search)
    loop.set_exception_handler(lambda _loop, context: errors.append(context))
    selection = asyncio.create_task(router.select_with_status("q", [], timeout=0.02))
    try:
        await asyncio.wait_for(started.wait(), 0.5)
        if cancel_caller:
            selection.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(selection, 0.5)
        else:
            assert await asyncio.wait_for(selection, 0.5) == ([], ["bad"])
        assert not cleaned.is_set()
    finally:
        release.set()
        await asyncio.wait_for(cleaned.wait(), 0.5)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        gc.collect()
        loop.set_exception_handler(previous_handler)
    assert errors == []
