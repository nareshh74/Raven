"""SkillForgeRouter — fans :meth:`select` out to every registered source and
fuses the per-source rankings via :func:`rrf_merge_weighted`.

Two policies the router enforces (not its sources):

- **Per-source over-fetch.** :meth:`select(k)` asks every source for
  ``k * over_fetch_factor`` hits. RRF then narrows to ``k`` overall.
  Over-fetching matters because a source's #3 hit might be a great
  cross-source merge candidate even if it would never be a top-3 by
  itself. Default factor is 2 — twice the requested ``k``.

- **Single-source failure isolation.** A source that raises (network
  blip on Mass HTTP, EverOS HTTP down) is caught inside
  :meth:`_safe_search` and turns into an empty list for that round.
  The other sources still feed RRF so the router never produces a
  whole-pipeline failure because of one transient.

The router's source list is fixed in its membership, not in its lifetime:
the sources are internal (Local, EverOS, Hub and Project) and a third-party skill
retrieval extension goes through :class:`MemoryBackend` rather than through
new ForgeSkillSource implementations. The one exception is the memory
backend's source, which a live switch adds or removes with
:meth:`add_source` / :meth:`remove_source` -- turning the backend on or off
must not rebuild the engine the page's socket is attached to.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Any

from raven.memory_engine.skill_forge.fusion import rrf_merge_weighted
from raven.memory_engine.skill_forge.types import ForgeSkillSource, RouterHit

logger = logging.getLogger(__name__)

# A memory-backend hit has no file behind it, so its body is the hit itself:
# read_skill finds it here by id after the menu or find_skill named it. Bounded
# because the router outlives every session of its agent.
_HELD_HITS = 256


# find_skill is the only caller on the hot path now; a stalled source costs only itself.
SOURCE_TIMEOUT_S = 2.5
# A source that timed out or failed is skipped this long (per router).
SOURCE_COOLDOWN_S = 60.0


def _consume_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        error = task.exception()
        if error is not None:
            logger.warning("skill search task cleanup failed: %s", error)


class SkillForgeRouter:
    """Compose N :class:`ForgeSkillSource` outputs into one top-K ranking."""

    def __init__(
        self,
        sources: list[ForgeSkillSource],
        *,
        over_fetch_factor: int = 2,
        dedup_by: str = "name",
        rrf_k: int | None = None,
    ) -> None:
        # The list is captured by reference; callers should pass an
        # already-frozen tuple if they want to forbid mutation. We
        # deliberately don't freeze for them — the host wires sources at
        # boot and a live memory switch is the one later writer, so
        # verbose immutable wrappers add nothing.
        self._sources = sources
        self._over_fetch_factor = max(1, over_fetch_factor)
        self._dedup_by = dedup_by
        self._rrf_k = rrf_k
        self._held: OrderedDict[str, RouterHit] = OrderedDict()
        self._source_cooldown: dict[str, float] = {}

    def add_source(self, source: ForgeSkillSource) -> None:
        """Wire one more source, for a switch that turns memory on.

        The memory backend's source is absent when the router was built with
        no backend, so there is nothing to update in place; recall has to
        start feeding or the newly selected backend never reaches skills.
        A rebuilt list rather than ``append``: the constructor accepts any
        sequence, and a caller that passed a tuple asked for a list it cannot
        mutate.
        """
        self._sources = [*self._sources, source]

    def remove_source(self, source: ForgeSkillSource) -> None:
        """Drop one source by identity, for a switch that turns memory off.

        Identity rather than equality: two backend sources can carry the same
        name and weight, and the one this router holds is the one to drop.
        """
        self._sources = [s for s in self._sources if s is not source]
        self.forget(source)

    def forget(self, source: ForgeSkillSource) -> None:
        """Drop the held hits a source returned, by its current name.

        A memory switched off must stop serving bodies, and so must one rebound
        in place to another backend or agent: call this before the source's name
        changes, or the old prefix's hits stay readable.
        """
        prefix = f"{source.name}/"
        for qualified_id in [q for q in self._held if q.startswith(prefix)]:
            del self._held[qualified_id]

    def held_hit(self, qualified_id: str) -> RouterHit | None:
        """A hit one of the latest selections returned, by its qualified id."""
        return self._held.get(qualified_id)

    async def select(
        self,
        query: str,
        history: list[dict[str, Any]],
        k: int = 5,
        *,
        timeout: float | None = None,
    ) -> list[RouterHit]:
        """Fan out to every source concurrently, fuse to top-K."""
        hits, _ = await self.select_with_status(query, history, k, timeout=timeout)
        return hits

    async def select_with_status(
        self,
        query: str,
        history: list[dict[str, Any]],
        k: int = 5,
        *,
        timeout: float | None = None,
    ) -> tuple[list[RouterHit], list[str]]:
        """Like :meth:`select`, plus the names of sources that timed out or failed."""
        per_source_k = k * self._over_fetch_factor
        # One snapshot for both sides: a live switch may add or remove the
        # memory source while the gather is out, and zipping a second read of
        # ``self._sources`` would pair one source's hits with another's name
        # and weight.
        sources = tuple(self._sources)
        searches = [self._safe_search(source, query, history, per_source_k) for source in sources]
        if timeout is None or not searches:
            results = await asyncio.gather(*searches)
        else:
            tasks = [asyncio.create_task(search) for search in searches]
            try:
                done, pending = await asyncio.wait(tasks, timeout=timeout)
            finally:
                for task in tasks:
                    task.add_done_callback(_consume_exception)
                    if not task.done():
                        task.cancel()
            for source, task in zip(sources, tasks):
                if task in pending:
                    self._source_cooldown[source.name] = time.monotonic() + SOURCE_COOLDOWN_S
            results = [task.result() if task in done and not task.cancelled() else ([], False) for task in tasks]
        per_source = [hits for hits, _ in results]
        unavailable = [s.name for s, (_, ok) in zip(sources, results) if not ok]
        fused = rrf_merge_weighted(
            [(s.name, s.weight, hits) for s, hits in zip(sources, per_source)],
            k=k,
            dedup_by=self._dedup_by,
            rrf_k=self._rrf_k,
        )
        for hit in fused:
            self._held[hit.qualified_id] = hit
            self._held.move_to_end(hit.qualified_id)
        while len(self._held) > _HELD_HITS:
            self._held.popitem(last=False)
        return fused, unavailable

    async def _safe_search(
        self,
        source: ForgeSkillSource,
        query: str,
        history: list[dict[str, Any]],
        k: int,
    ) -> tuple[list[RouterHit], bool]:
        cooled = self._source_cooldown
        if time.monotonic() < cooled.get(source.name, 0.0):
            return [], False
        try:
            return await asyncio.wait_for(source.search(query, history, k), timeout=SOURCE_TIMEOUT_S), True
        except TimeoutError:
            cooled[source.name] = time.monotonic() + SOURCE_COOLDOWN_S
            # One slow (remote hub) source must not hold the fast local ones
            # past the caller's budget: it counts as empty, the rest still flow.
            logger.warning("skill source %r timed out after %ss; treating as empty", source.name, SOURCE_TIMEOUT_S)
            return [], False
        except Exception as e:
            cooled[source.name] = time.monotonic() + SOURCE_COOLDOWN_S
            # ``exception()`` writes the traceback; warning-level so a
            # transient blip doesn't spam ``error`` logs but still
            # shows up in normal aggregations.
            logger.warning(
                "skill source %r failed; treating as empty: %s",
                source.name,
                e,
            )
            return [], False


__all__ = ["SkillForgeRouter"]
