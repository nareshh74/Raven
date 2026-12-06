"""Telegram channel — long-polling adapter on python-telegram-bot (22.x)."""

from __future__ import annotations

import asyncio
import contextlib
import html
import os
import re
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Any

from loguru import logger
from telegram import BotCommand, Update
from telegram.error import BadRequest, Forbidden, InvalidToken, NetworkError, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from telegram.request import HTTPXRequest

from raven.channels.base import ChannelBase
from raven.channels.contract import Capabilities, RetryDeliveryError
from raven.channels.errors import retryable_http, transient_network
from raven.channels.transcribe import transcribe_audio, transcription_marker
from raven.config.paths import get_media_dir
from raven.gateway.leases import CredentialLease, TelegramOffsetStore
from raven.home import get_lane_dir
from raven.spine import TurnFailed
from raven.spine.scheduler import SchedulerDrainingError
from raven.utils.messages import split_message

MAX_MESSAGE_LEN = 4000
_ALBUM_WINDOW_S = 0.6


class _TelegramRequest(HTTPXRequest):
    async def do_request(self, *args, **kwargs) -> tuple[int, bytes]:
        code, payload = await super().do_request(*args, **kwargs)
        # PTB otherwise discards the status in favor of an arbitrary JSON description.
        if 400 <= code < 500 and code not in {400, 401, 403, 404, 409, 429}:
            raise TelegramError(f"Permanent Telegram HTTP failure ({code})")
        return code, payload


def _retryable_send_error(exc: Exception) -> bool:
    if isinstance(exc, BadRequest):
        return False
    return isinstance(exc, (NetworkError, RetryAfter)) or transient_network(exc) or retryable_http(exc)


# Telegram media APIs keyed by the kind we resolve from a file extension.
_EXT_KIND = {
    "jpg": "photo",
    "jpeg": "photo",
    "png": "photo",
    "gif": "photo",
    "webp": "photo",
    "ogg": "voice",
    "mp3": "audio",
    "m4a": "audio",
    "wav": "audio",
    "aac": "audio",
}
# Inbound: map a Telegram media object kind to the saved-file extension.
_INBOUND_MIME_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
}
_INBOUND_KIND_EXT = {"image": ".jpg", "voice": ".ogg", "audio": ".mp3"}


def _outbound_kind(path: str) -> str:
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return _EXT_KIND.get(ext, "document")


def _inbound_ext(kind: str, mime: str | None, filename: str | None) -> str:
    if mime and mime in _INBOUND_MIME_EXT:
        return _INBOUND_MIME_EXT[mime]
    if kind in _INBOUND_KIND_EXT:
        return _INBOUND_KIND_EXT[kind]
    return "".join(Path(filename).suffixes) if filename else ""


def _display_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def _plain(s: str) -> str:
    """Drop inline markdown emphasis so table cells render cleanly."""
    for pat in (r"\*\*(.+?)\*\*", r"__(.+?)__", r"~~(.+?)~~", r"`([^`]+)`"):
        s = re.sub(pat, r"\1", s)
    return s.strip()


def _table_to_text(rows_src: list[str]) -> str | None:
    """Render a markdown pipe-table as a width-aligned monospace block.

    Returns ``None`` when the lines aren't a real table (no separator row),
    so the caller can leave them untouched.
    """
    rows: list[list[str]] = []
    saw_separator = False
    for line in rows_src:
        cells = [_plain(c) for c in line.strip().strip("|").split("|")]
        if cells and all(re.match(r"^:?-+:?$", c) for c in cells if c):
            saw_separator = True
            continue
        rows.append(cells)
    if not rows or not saw_separator:
        return None

    ncols = max(len(r) for r in rows)
    for r in rows:
        r += [""] * (ncols - len(r))
    widths = [max(_display_width(r[c]) for r in rows) for c in range(ncols)]

    def fmt(cells: list[str]) -> str:
        return "  ".join(c + " " * (w - _display_width(c)) for c, w in zip(cells, widths))

    out = [fmt(rows[0]), "  ".join("─" * w for w in widths)]
    out += [fmt(r) for r in rows[1:]]
    return "\n".join(out)


def _markdown_to_html(text: str) -> str:
    """Render a markdown subset to the HTML flavour Telegram accepts.

    Code spans/blocks and tables are pulled out first so their contents
    survive escaping and inline-emphasis passes, then re-inserted last.
    """
    if not text:
        return ""

    vault: list[str] = []

    def stash(payload: str) -> str:
        vault.append(payload)
        return f"\x00{len(vault) - 1}\x00"

    # Fenced code blocks -> <pre><code>; tables -> monospace <pre>.
    text = re.sub(
        r"```[\w]*\n?([\s\S]*?)```",
        lambda m: stash(f"<pre><code>{html.escape(m.group(1))}</code></pre>"),
        text,
    )
    lines, merged = text.split("\n"), []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*\|.+\|", lines[i]):
            block = []
            while i < len(lines) and re.match(r"^\s*\|.+\|", lines[i]):
                block.append(lines[i])
                i += 1
            rendered = _table_to_text(block)
            merged.append(stash(f"<pre>{html.escape(rendered)}</pre>") if rendered else "\n".join(block))
        else:
            merged.append(lines[i])
            i += 1
    text = "\n".join(merged)

    # Inline code -> <code>.
    text = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"), text)

    # Strip block markers Telegram has no tag for.
    text = re.sub(r"^#{1,6}\s+(.+)$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"^>\s*(.*)$", r"\1", text, flags=re.MULTILINE)

    text = html.escape(text)

    # Links before emphasis so bracket/paren content isn't mangled.
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)
    text = re.sub(r"(?<![a-zA-Z0-9])_([^_]+)_(?![a-zA-Z0-9])", r"<i>\1</i>", text)
    text = re.sub(r"~~(.+?)~~", r"<s>\1</s>", text)
    text = re.sub(r"^[-*]\s+", "• ", text, flags=re.MULTILINE)

    for idx, payload in enumerate(vault):
        text = text.replace(f"\x00{idx}\x00", payload)
    return text


class _DrainStop(Exception):
    """Scheduler rejected an inbound update while draining; stop polling cleanly."""


class TelegramChannel(ChannelBase):
    """Telegram bot over long polling — no webhook / public IP needed."""

    capabilities = Capabilities(file_attachments=True)

    config: Any
    name = "telegram"
    display_name = "Telegram"

    BOT_COMMANDS = [
        BotCommand("start", "Start the bot"),
        BotCommand("new", "Start a new conversation"),
        BotCommand("stop", "Stop the current task"),
        BotCommand("help", "Show available commands"),
        BotCommand("restart", "Restart the bot"),
    ]

    def __init__(self, config: Any):
        super().__init__(config)
        self._stop_event = asyncio.Event()
        self._app: Application | None = None
        self._typing: dict[str, asyncio.Task] = {}
        self._group_buffers: dict[str, dict] = {}
        self._group_tasks: dict[str, asyncio.Task] = {}
        self._thread_of: dict[tuple[str, int], int] = {}
        self._bot_id: int | None = None
        self._bot_username: str | None = None
        self._credential_lease: CredentialLease | None = None
        self._offset_store: TelegramOffsetStore | None = None
        self._polling_task: asyncio.Task | None = None
        self._get_updates_task: asyncio.Task | None = None
        self._app_stopped = False
        self._app_shutdown = False
        self._resume_gen = 0
        self._stop_deadline: float | None = None
        self._stop_deadline_event = asyncio.Event()
        self._teardown_incomplete = False
        self._dangling_tasks: set[asyncio.Task] = set()
        self._poll_error: BaseException | None = None
        self._group_deliveries: set[asyncio.Task] = set()
        self._deferred_update = False
        self._drain_rejected = False
        self._completions: set[asyncio.Task] = set()
        self._write_tasks: set[asyncio.Task] = set()
        self._completion_errors: list[BaseException] = []
        self._inflight_update_ids: set[int] = set()
        self._state_lock = asyncio.Lock()  # guards inflight set vs durable completion

    # ── access ────────────────────────────────────────────────────────

    def is_allowed(self, sender_id: str) -> bool:
        """Default allowlist check, plus the ``<id>|<username>`` form so an
        allow_from list of either the numeric id or the @username matches.
        Overrides ChannelBase.is_allowed; the injected Intake picks it up."""
        from raven.auth.allowlist import is_allowed as _base

        allow = getattr(self.config, "allow_from", []) or []
        if _base(self.name, sender_id, allow):
            return True
        if not allow or "*" in allow:
            return False
        sid, sep, username = str(sender_id).partition("|")
        if not sep or not sid.isdigit() or not username:
            return False
        return sid in allow or username in allow

    # ── lifecycle ─────────────────────────────────────────────────────

    async def start(self) -> None:
        if os.environ.get("RAVEN_GATEWAY_ROLE", "active") != "active":
            raise RuntimeError("Only an active gateway may poll Telegram")
        if not self.config.token:
            logger.error("Telegram bot token not configured")
            return
        if self._credential_lease is not None:
            if self._polling_task is not None and not self._polling_task.done() and not self._teardown_incomplete:
                raise RuntimeError("Telegram is already started")
            await self.resume_ingress()
            await asyncio.shield(self._polling_task)
            return
        lease = CredentialLease("telegram", self.config.token)
        lease.acquire()
        self._credential_lease = lease
        self._offset_store = TelegramOffsetStore(get_lane_dir(), self.config.token)
        try:
            await self._start_owned()
        except BaseException:
            await self.stop()
            raise

    async def _start_owned(self) -> None:
        self._running = True
        self._stop_event = asyncio.Event()  # fresh per start (restart-safe)
        self._stop_deadline = None
        self._stop_deadline_event = asyncio.Event()

        request = _TelegramRequest(
            connection_pool_size=16,
            pool_timeout=5.0,
            connect_timeout=30.0,
            read_timeout=30.0,
            proxy=self.config.proxy or None,
        )
        self._app = Application.builder().token(self.config.token).request(request).get_updates_request(request).build()
        self._app.add_error_handler(self._polling_error)
        self._app.add_handler(CommandHandler("start", self._on_start))
        self._app.add_handler(CommandHandler("help", self._on_help))
        for cmd in ("new", "stop", "restart"):
            self._app.add_handler(CommandHandler(cmd, self._on_command))
        self._app.add_handler(
            MessageHandler(
                (filters.TEXT | filters.PHOTO | filters.VOICE | filters.AUDIO | filters.Document.ALL)
                & ~filters.COMMAND,
                self._on_message,
            )
        )

        logger.info("Starting Telegram bot (polling mode)...")
        await self._app.initialize()
        await self._app.start()

        me = await self._app.bot.get_me()
        self._bot_id, self._bot_username = me.id, me.username
        logger.info("Telegram bot @{} connected", me.username)
        try:
            await self._app.bot.set_my_commands(self.BOT_COMMANDS)
        except Exception as e:
            logger.warning("Failed to register bot commands: {}", e)

        self._polling_task = asyncio.create_task(self._poll_updates(self._resume_gen))
        await asyncio.shield(self._polling_task)

    async def _polling_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        self._poll_error = context.error
        await self._on_error(update, context)

    async def _poll_updates(self, generation: int | None = None) -> None:
        if generation is None:
            generation = self._resume_gen
        # PTB's Updater acknowledges on enqueue, before handlers finish. Own the
        # cursor so the next request only acknowledges a checkpointed batch.
        offset = await asyncio.to_thread(self._offset_store.read)
        # Replay work acknowledged by a previous run/slot that never reached a drained state.
        self._poll_failed = False
        try:
            await self._replay_and_poll(offset, generation)
        except _DrainStop:
            # Orderly drain: rejected + unconfirmed updates stay staged for the next owner.
            self._poll_failed = True
            logger.info("Telegram polling stopped: scheduler draining; updates left staged")
        except Exception:
            self._poll_failed = True  # unconfirmed staged updates must survive demotion
            raise
        finally:
            # A stopping live poller runs the bounded album drain itself, so stop()/rollback
            # never wait on a poller wedged in an unbounded drain.
            if self._stop_deadline is not None:
                with contextlib.suppress(TimeoutError, RuntimeError):
                    await self._drain_groups(self._stop_deadline)

    async def _process_durably(self, update: Update, store) -> None:
        """Run one update; mark it complete only once its work was actually accepted.

        Album items are only buffered by the handler, so their completion is deferred to
        the flush that publishes them (see ``_flush_group``).
        """
        self._poll_error = None
        self._deferred_update = False
        self._drain_rejected = False
        await self._app.process_update(update)
        if self._drain_rejected:
            raise _DrainStop
        if self._poll_error is not None:
            raise RuntimeError("Telegram update failed; kept staged") from self._poll_error
        if not self._deferred_update:
            await asyncio.to_thread(store.complete, update.update_id)

    def _complete_when_done(self, update_ids: list[int], handle) -> None:
        """Remove staged copies only once the submitted turn finished successfully."""
        self._inflight_update_ids.update(update_ids)

        async def _wait() -> None:
            ok = False
            try:
                outcome = await handle.result()
                ok = not (outcome is None or isinstance(outcome, TurnFailed))
            finally:
                # cancelled/failed turns stay staged; successful ones complete in ONE
                # shielded atomic write, atomically with leaving the in-flight set.
                write = self._schedule_write(update_ids, complete=ok)
                await asyncio.shield(write)

        task = asyncio.create_task(_wait())
        self._completions.add(task)
        task.add_done_callback(lambda t: self._completion_finished(t, self._completions))

    def _completion_finished(self, task: asyncio.Task, tasks: set[asyncio.Task]) -> None:
        if task.cancelled():
            self._completion_errors.append(asyncio.CancelledError())
        elif (error := task.exception()) is not None:
            self._completion_errors.append(error)
        tasks.discard(task)

    def _schedule_write(self, update_ids: list[int], *, complete: bool = True) -> asyncio.Task:
        async def finish() -> None:
            async with self._state_lock:
                try:
                    if complete:
                        await asyncio.to_thread(self._offset_store.complete_many, update_ids)
                finally:
                    self._inflight_update_ids.difference_update(update_ids)

        task = asyncio.create_task(finish())
        self._write_tasks.add(task)
        task.add_done_callback(lambda t: self._completion_finished(t, self._write_tasks))
        return task

    async def _drain_groups(self, deadline: float | None = None) -> None:
        errors: list[BaseException] = []
        loop = asyncio.get_running_loop()
        while self._group_deliveries:
            tasks = set(self._group_deliveries)
            effective = deadline if deadline is not None else self._stop_deadline
            if effective is None:
                # No deadline yet: wake the instant stop() assigns one.
                wake = asyncio.create_task(self._stop_deadline_event.wait())
                try:
                    done, _ = await asyncio.wait(tasks | {wake}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    wake.cancel()
                    with contextlib.suppress(BaseException):
                        await wake
                done &= tasks
                pending = set() if done else None
                if pending is None:
                    continue  # woken by stop(): re-read the deadline
            else:
                done, pending = await asyncio.wait(tasks, timeout=max(0.0, effective - loop.time()))
            if pending:
                # Timed-out victims leave the live sets, so a later replacement poller
                # never mistakes their cancellation for an album failure.
                self._group_deliveries.difference_update(pending)
                for key, task in list(self._group_tasks.items()):
                    if task in pending:
                        del self._group_tasks[key]
                        # Un-popped buffer would be duplicated by rollback replay.
                        self._group_buffers.pop(key, None)
                self._track_dangling(pending)
                raise TimeoutError("Telegram stop exceeded shared demote deadline")
            self._group_deliveries.difference_update(done)
            errors.extend(
                asyncio.CancelledError() if t.cancelled() else t.exception()
                for t in done if t.cancelled() or t.exception() is not None
            )
        if errors:
            self._completion_errors.extend(errors)
            raise RuntimeError("Telegram album delivery failed") from errors[0]

    def _is_promotion_superseded(self, generation: int) -> bool:
        """True after a failed promotion/suspend bumped the generation (not on orderly stop)."""
        return generation != self._resume_gen

    def _poll_current(self, generation: int) -> bool:
        return (generation == self._resume_gen
                and os.environ.get("RAVEN_GATEWAY_ROLE", "active") == "active")

    def _poll_valid(self, generation: int) -> bool:
        return not self._stop_event.is_set() and self._poll_current(generation)

    async def _replay_and_poll(self, offset: int | None, generation: int) -> None:
        store = self._offset_store
        done = await asyncio.to_thread(store.completed)
        replayed_max = None
        for update_id, payload in await asyncio.to_thread(store.staged):
            if self._is_promotion_superseded(generation):
                return
            replayed_max = update_id
            if update_id in done:
                await asyncio.to_thread(store.unstage, update_id)
                continue
            async with self._state_lock:
                if update_id in self._inflight_update_ids:
                    continue  # same adapter resumed after a refused demote: turn still running
                # Fresh durable state: a turn may have completed since the snapshot.
                if (await asyncio.to_thread(store.is_completed, update_id)
                        or not await asyncio.to_thread(store.is_staged, update_id)):
                    await asyncio.to_thread(store.unstage, update_id)
                    continue
                replayed = Update.de_json(payload, self._app.bot)
                if replayed is None:
                    await asyncio.to_thread(store.complete, update_id)
                elif self._is_promotion_superseded(generation):
                    return
                else:
                    await self._process_durably(replayed, store)
        await self._drain_groups(self._stop_deadline)
        if replayed_max is not None:
            offset = max(offset or 0, replayed_max + 1)
            await asyncio.to_thread(store.write, offset)
        while self._poll_valid(generation):
            poll = asyncio.create_task(self._app.bot.get_updates(
                offset=offset, timeout=10, allowed_updates=["message"],
            ))
            self._get_updates_task = poll
            try:
                updates = await poll
            except asyncio.CancelledError:
                if not self._poll_valid(generation):
                    break
                raise
            except NetworkError as exc:
                logger.warning("Telegram polling network error: {}", exc)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=1)
                except asyncio.TimeoutError:
                    pass
                continue
            finally:
                if self._get_updates_task is poll:
                    self._get_updates_task = None
                if not poll.done():
                    poll.cancel()
                    with contextlib.suppress(BaseException):
                        await poll
            if generation != self._resume_gen:
                break  # superseded/suspended: unprocessed updates stay unacknowledged
            done = await asyncio.to_thread(store.completed)
            for update in updates:
                if self._is_promotion_superseded(generation):
                    break
                if offset is not None and update.update_id < offset:
                    continue
                if update.update_id in done:
                    offset = update.update_id + 1  # finished before a mid-batch failure
                    continue
                # Durable before the cursor may advance past it.
                await asyncio.to_thread(store.stage, update.update_id, update.to_dict())
                if self._is_promotion_superseded(generation):
                    break  # failed promotion bumped the generation while staging
                await self._process_durably(update, store)
                offset = update.update_id + 1
            await self._drain_groups(self._stop_deadline)
            if updates and offset is not None:
                await asyncio.to_thread(store.write, offset)

    def _cancel_idle_poll(self) -> None:
        poll = self._get_updates_task
        if poll is not None and not poll.done():
            poll.cancel()

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("Telegram stop exceeded shared demote deadline")
        return remaining

    async def _await_bounded(self, awaitable, deadline: float) -> None:
        task = asyncio.ensure_future(awaitable)
        try:
            done, pending = await asyncio.wait({task}, timeout=max(0, deadline - asyncio.get_running_loop().time()))
        except BaseException:
            pending = {task} if not task.done() else set()
            self._track_dangling(pending)
            raise
        if pending:
            self._track_dangling(pending)
            raise TimeoutError("Telegram stop exceeded shared demote deadline")
        await task

    def _track_dangling(self, tasks) -> None:
        for task in tasks:
            self._dangling_tasks.add(task)
            task.add_done_callback(self._dangling_finished)
            task.cancel()
        if tasks and self._credential_lease is not None:
            self._teardown_incomplete = True

    def _dangling_finished(self, task) -> None:
        self._dangling_tasks.discard(task)
        if not task.cancelled():
            task.exception()

    def _resume_still_valid(self, generation: int) -> None:
        """Abort a stale/late resume: superseded, or the gateway left the active role.

        Raises CancelledError (not an error) so the manager's failed-start cleanup,
        which would stop the adapter and release the held lease, does not run."""
        if generation != self._resume_gen or os.environ.get("RAVEN_GATEWAY_ROLE", "active") != "active":
            raise asyncio.CancelledError("Telegram resume aborted: gateway is no longer active")

    async def resume_ingress(self) -> None:
        if self._credential_lease is None or self._app is None:
            raise RuntimeError("Telegram has no owned application to resume")
        self._resume_gen += 1
        generation = self._resume_gen
        if self._dangling_tasks:
            # asyncio.wait never cancels/awaits-through: a cancelled resume returns at once.
            await asyncio.wait(tuple(self._dangling_tasks))
        self._stop_deadline = None
        self._stop_deadline_event = asyncio.Event()
        if self._polling_task is not None and not self._polling_task.done():
            await asyncio.shield(self._polling_task)
        self._resume_still_valid(generation)
        if self._app_stopped or self._app_shutdown or not getattr(self._app, "running", False):
            await self._app.initialize()
            self._app_shutdown = False
            self._resume_still_valid(generation)
            await self._app.start()
        self._resume_still_valid(generation)
        self._running = True
        self._stop_event = asyncio.Event()
        self._polling_task = asyncio.create_task(self._poll_updates(generation))
        self._app_stopped = False
        self._teardown_incomplete = False

    async def pause_ingress(self, *, deadline: float | None = None) -> None:
        """Finish the current batch without closing the bot used for outbound replies."""
        if deadline is not None:
            self._stop_deadline = deadline
            self._stop_deadline_event.set()
        self._stop_event.set()
        self._cancel_idle_poll()
        polling = self._polling_task
        if polling is not None:
            # Keep the reference until the poller exits: a cancelled demote must not let
            # retry cleanup release the lease while the poller still runs.
            if deadline is None:
                await asyncio.shield(polling)
            else:
                await self._await_bounded(asyncio.shield(polling), deadline)
            self._polling_task = None

    async def flush_completions(self, grace: float = 5.0, *, deadline: float | None = None) -> None:
        """Join all owed acknowledgments within one deadline; refuse release on failure."""
        loop = asyncio.get_running_loop()
        if deadline is None:
            deadline = loop.time() + grace
        while True:
            tasks = {*self._completions, *self._write_tasks, *self._group_deliveries}
            if self._polling_task is not None:
                tasks.add(self._polling_task)
            failed = [t for t in tasks if t.done() and (
                t.cancelled() or t.exception() is not None)]
            waiting = {t for t in tasks if not t.done()}
            if not waiting:
                break
            if loop.time() >= deadline:
                raise RuntimeError(
                    "failed to flush Telegram durable acknowledgments before lease release")
            await asyncio.wait(waiting, timeout=max(0, deadline - loop.time()),
                               return_when=asyncio.FIRST_COMPLETED)
        if failed or self._completion_errors:
            raise RuntimeError(
                "failed to flush Telegram durable acknowledgments before lease release")

    async def stop(self, *, flush_deadline: float | None = None) -> None:
        self._running = False
        loop = asyncio.get_running_loop()
        deadline = flush_deadline if flush_deadline is not None else loop.time() + 5.0
        self._stop_deadline = deadline
        self._stop_deadline_event.set()
        self._stop_event.set()
        self._cancel_idle_poll()
        try:
            if self._dangling_tasks:
                await self._await_bounded(asyncio.gather(*tuple(self._dangling_tasks), return_exceptions=True), deadline)
            if self._polling_task is not None and not (
                self._polling_task.done()
                and (self._polling_task.cancelled() or self._polling_task.exception() is not None)
            ):
                await self._await_bounded(self.pause_ingress(), deadline)
            await self._drain_groups(deadline)
            await self.flush_completions(deadline=deadline)
            pending = list(self._typing.values())
            pending += list(self._group_tasks.values())
            pending += list(self._completions)
            for task in pending:
                task.cancel()
            if pending:
                await self._await_bounded(asyncio.gather(*pending, return_exceptions=True), deadline)
            self._typing.clear()
            self._group_tasks.clear()
            self._group_buffers.clear()
            if self._app:
                logger.info("Stopping Telegram bot...")
                if self._app.updater.running:
                    await self._await_bounded(self._app.updater.stop(), deadline)
                if self._app.running:
                    await self._await_bounded(self._app.stop(), deadline)
                    self._app_stopped = True
                await self._await_bounded(self._app.shutdown(), deadline)
                self._app_shutdown = True  # keep _app: rollback re-initializes it under the held lease
            if loop.time() > deadline:
                raise TimeoutError("Telegram stop exceeded shared demote deadline")
            self._app = None
            self._app_shutdown = False
            if self._credential_lease is not None:
                self._credential_lease.release()
                self._credential_lease = None
            self._app_stopped = False
            self._teardown_incomplete = False
        except BaseException:
            if self._credential_lease is not None:
                self._teardown_incomplete = True
            raise

    # ── outbound ──────────────────────────────────────────────────────

    async def send(self, chat_id: str, content: str, media: list[str] | None = None) -> None:
        if not self._app:
            logger.error("Telegram bot not running")
            return
        self._stop_typing(chat_id)
        try:
            chat_id_int = int(chat_id)
        except ValueError:
            logger.error("Invalid Telegram chat_id")
            return

        pending = deque(("media", path) for path in media or [])
        if content and content != "[empty message]":
            pending.extend(("text", chunk) for chunk in split_message(content, MAX_MESSAGE_LEN))

        async def resume() -> None:
            while pending:
                kind, value = pending[0]
                try:
                    if kind == "media":
                        await self._send_media(chat_id_int, value)
                    elif kind == "text":
                        await self._send_streamed(chat_id_int, value)
                    else:
                        await self._send_text(chat_id_int, value)
                except Exception as exc:
                    if _retryable_send_error(exc):
                        raise RetryDeliveryError(
                            f"Telegram {kind} delivery failed ({type(exc).__name__})", resume
                        ) from None
                    logger.error("Telegram {} delivery failed ({})", kind, type(exc).__name__)
                    pending.popleft()
                    if isinstance(exc, Forbidden | InvalidToken):
                        return
                    if kind == "media":
                        pending.appendleft(("notice", f"[Failed to send: {Path(value).name}]"))
                else:
                    pending.popleft()

        await resume()

    async def _send_media(self, chat_id, path) -> None:
        kind = _outbound_kind(path)
        senders = {
            "photo": self._app.bot.send_photo,
            "voice": self._app.bot.send_voice,
            "audio": self._app.bot.send_audio,
        }
        send = senders.get(kind, self._app.bot.send_document)
        arg = kind if kind in ("photo", "voice", "audio") else "document"
        with open(path, "rb") as fh:
            receipt = await send(chat_id=chat_id, **{arg: fh})
        logger.info("Telegram delivered chat_id={} message_id={}", chat_id, receipt.message_id)

    async def _send_text(self, chat_id, text) -> None:
        try:
            receipt = await self._app.bot.send_message(
                chat_id=chat_id,
                text=_markdown_to_html(text),
                parse_mode="HTML",
            )
        except BadRequest:
            receipt = await self._app.bot.send_message(chat_id=chat_id, text=text)
        logger.info("Telegram delivered chat_id={} message_id={}", chat_id, receipt.message_id)

    async def _send_streamed(self, chat_id, text) -> None:
        """Animate the reply via the draft API, then persist the final text."""
        draft_id = int(time.time() * 1000) % (2**31)
        try:
            step = max(len(text) // 8, 40)
            for cut in range(step, len(text), step):
                await self._app.bot.send_message_draft(chat_id=chat_id, draft_id=draft_id, text=text[:cut])
                await asyncio.sleep(0.04)
            await self._app.bot.send_message_draft(chat_id=chat_id, draft_id=draft_id, text=text)
            await asyncio.sleep(0.15)
        except Exception:
            pass
        await self._send_text(chat_id, text)

    # ── commands ──────────────────────────────────────────────────────

    async def _on_start(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message and update.effective_user:
            await update.message.reply_text(
                f"👋 Hi {update.effective_user.first_name}! I'm raven.\n\n"
                "Send me a message and I'll respond!\n"
                "Type /help to see available commands."
            )

    async def _on_help(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            await update.message.reply_text(
                "🐦‍⬛ Raven commands:\n"
                "/new — Start a new conversation\n"
                "/stop — Stop the current task\n"
                "/help — Show available commands"
            )

    async def _on_command(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Forward /new /stop /restart through intake for AgentLoop to handle."""
        if not update.message or not update.effective_user:
            return
        self._remember_thread(update.message)
        try:
            handle = await self.intake.publish(
                sender_id=self._sender_id(update.effective_user),
                chat_id=str(update.message.chat_id),
                content=update.message.text,
                metadata=self._metadata(update.message, update.effective_user),
                session_key=self._topic_session_key(update.message),
            )
        except SchedulerDrainingError:
            self._drain_rejected = True  # stays staged for the promoted owner
            return
        if handle is not None and self._offset_store is not None:
            self._deferred_update = True
            self._complete_when_done([update.update_id], handle)

    # ── inbound ───────────────────────────────────────────────────────

    async def _on_message(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.effective_user:
            return
        message, user = update.message, update.effective_user
        self._remember_thread(message)
        if not await self._addressed_to_bot(message):
            return
        if not self.is_allowed(self._sender_id(user)):  # reject before media download / typing
            return

        parts: list[str] = []
        if message.text:
            parts.append(message.text)
        if message.caption:
            parts.append(message.caption)

        media_paths: list[str] = []
        media_obj, kind = self._pick_media(message)
        if media_obj and self._app:
            saved = await self._download(media_obj, kind)
            if saved is None:
                parts.append(f"[{kind}: download failed]")
            else:
                media_paths.append(saved)
                if kind in ("voice", "audio"):
                    result = await transcribe_audio(saved, self.transcription_api_key, channel=self.name)
                    parts.append(transcription_marker(result) or f"[{kind}: {saved}]")
                else:
                    parts.append(f"[{kind}: {saved}]")

        content = "\n".join(parts) if parts else "[empty message]"
        chat_id = str(message.chat_id)
        metadata = self._metadata(message, user)
        session_key = self._topic_session_key(message)

        group_id = getattr(message, "media_group_id", None)
        if group_id:
            self._deferred_update = True  # completes when the album flush publishes
            self._buffer_group(group_id, chat_id, user, content, media_paths, metadata, session_key,
                               update.update_id)
            return

        self._start_typing(chat_id)
        try:
            handle = await self.intake.publish(
                sender_id=self._sender_id(user),
                chat_id=chat_id,
                content=content,
                media=media_paths,
                metadata=metadata,
                session_key=session_key,
            )
        except SchedulerDrainingError:
            self._drain_rejected = True  # swallow: poll loop stops cleanly, update stays staged
            return
        if handle is not None and self._offset_store is not None:
            self._deferred_update = True
            self._complete_when_done([update.update_id], handle)

    @staticmethod
    def _pick_media(message):
        if message.photo:
            return message.photo[-1], "image"
        if message.voice:
            return message.voice, "voice"
        if message.audio:
            return message.audio, "audio"
        if message.document:
            return message.document, "file"
        return None, None

    async def _download(self, media_obj, kind: str) -> str | None:
        try:
            tg_file = await self._app.bot.get_file(media_obj.file_id)
            ext = _inbound_ext(
                kind,
                getattr(media_obj, "mime_type", None),
                getattr(media_obj, "file_name", None),
            )
            dest = get_media_dir("telegram") / f"{media_obj.file_id[:16]}{ext}"
            await tg_file.download_to_drive(str(dest))
            return str(dest)
        except Exception as e:
            logger.error("Failed to download media: {}", e)
            return None

    def _buffer_group(self, group_id, chat_id, user, content, media, metadata, session_key,
                      update_id=None) -> None:
        """Telegram splits an album into one update per item; collect them
        for a short window and forward as a single turn."""
        key = f"{chat_id}:{group_id}"
        buf = self._group_buffers.get(key)
        if buf is not None and update_id is not None and update_id in buf["updates"]:
            return  # replayed item already buffered
        if buf is None:
            buf = self._group_buffers[key] = {
                "sender_id": self._sender_id(user),
                "chat_id": chat_id,
                "contents": [],
                "media": [],
                "metadata": metadata,
                "session_key": session_key,
                "updates": [],
            }
            self._start_typing(chat_id)
        if update_id is not None:
            buf["updates"].append(update_id)
        if content and content != "[empty message]":
            buf["contents"].append(content)
        buf["media"].extend(media)
        if key not in self._group_tasks:
            task = asyncio.create_task(self._flush_group(key))
            self._group_tasks[key] = task
            self._group_deliveries.add(task)

    async def _flush_group(self, key: str) -> None:
        await asyncio.sleep(_ALBUM_WINDOW_S)
        buf = self._group_buffers.pop(key, None)
        if not buf:
            self._group_tasks.pop(key, None)
            return
        try:
            try:
                handle = await self.intake.publish(
                    sender_id=buf["sender_id"],
                    chat_id=buf["chat_id"],
                    content="\n".join(buf["contents"]) or "[empty message]",
                    media=list(dict.fromkeys(buf["media"])),
                    metadata=buf["metadata"],
                    session_key=buf["session_key"],
                )
            except SchedulerDrainingError:
                # Album stays staged for the promoted owner; stop polling cleanly.
                logger.info("Telegram album flush rejected: scheduler draining; updates left staged")
                self._stop_event.set()
                return
            if self._offset_store is None:
                return
            if handle is None:
                await asyncio.shield(self._schedule_write(buf["updates"]))
            else:
                self._complete_when_done(buf["updates"], handle)
        finally:
            self._group_tasks.pop(key, None)
            # Stragglers buffered during publish need their own tracked delivery.
            if key in self._group_buffers:
                task = asyncio.create_task(self._flush_group(key))
                self._group_tasks[key] = task
                self._group_deliveries.add(task)

    # ── group addressing / metadata ───────────────────────────────────

    async def _addressed_to_bot(self, message) -> bool:
        """In groups, only respond when policy is open, the bot is @mentioned,
        or the message replies to one of the bot's own messages."""
        if message.chat.type == "private" or self.config.group_policy == "open":
            return True
        if self._bot_username:
            if self._mentions_bot(message.text or "", getattr(message, "entities", None)):
                return True
            if self._mentions_bot(message.caption or "", getattr(message, "caption_entities", None)):
                return True
        replied = getattr(getattr(message, "reply_to_message", None), "from_user", None)
        return bool(self._bot_id and replied and replied.id == self._bot_id)

    def _mentions_bot(self, text: str, entities) -> bool:
        handle = f"@{self._bot_username}".lower()
        for entity in entities or []:
            etype = getattr(entity, "type", None)
            if etype == "text_mention":
                u = getattr(entity, "user", None)
                if u and self._bot_id and getattr(u, "id", None) == self._bot_id:
                    return True
            elif etype == "mention":
                off, length = getattr(entity, "offset", None), getattr(entity, "length", None)
                if off is not None and length is not None and text[off : off + length].lower() == handle:
                    return True
        return handle in text.lower()

    def _remember_thread(self, message) -> None:
        thread_id = getattr(message, "message_thread_id", None)
        if thread_id is None:
            return
        self._thread_of[(str(message.chat_id), message.message_id)] = thread_id
        if len(self._thread_of) > 1000:
            self._thread_of.pop(next(iter(self._thread_of)))

    @staticmethod
    def _sender_id(user) -> str:
        return f"{user.id}|{user.username}" if user.username else str(user.id)

    @staticmethod
    def _topic_session_key(message) -> str | None:
        thread_id = getattr(message, "message_thread_id", None)
        if message.chat.type == "private" or thread_id is None:
            return None
        return f"telegram:{message.chat_id}:topic:{thread_id}"

    @staticmethod
    def _metadata(message, user) -> dict:
        return {
            "message_id": message.message_id,
            "user_id": user.id,
            "username": user.username,
            "first_name": user.first_name,
            "is_group": message.chat.type != "private",
            "message_thread_id": getattr(message, "message_thread_id", None),
            "is_forum": bool(getattr(message.chat, "is_forum", False)),
        }

    # ── typing indicator ──────────────────────────────────────────────

    def _start_typing(self, chat_id: str) -> None:
        self._stop_typing(chat_id)
        self._typing[chat_id] = asyncio.create_task(self._typing_loop(chat_id))

    async def end_turn(self, chat_id: str) -> None:
        self._stop_typing(chat_id)

    def _stop_typing(self, chat_id: str) -> None:
        task = self._typing.pop(chat_id, None)
        if task and not task.done():
            task.cancel()

    async def _typing_loop(self, chat_id: str) -> None:
        try:
            while self._app:
                await self._app.bot.send_chat_action(chat_id=int(chat_id), action="typing")
                await asyncio.sleep(4)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.debug("Typing indicator stopped for {}: {}", chat_id, e)

    async def _on_error(self, _update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        logger.error("Telegram error: {}", ctx.error)
