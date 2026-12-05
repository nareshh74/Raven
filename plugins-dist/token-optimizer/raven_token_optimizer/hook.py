"""Native Raven AgentHook for Token Optimizer lifecycle tracking & trends.db sync."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from raven.contracts.loop_hooks import AgentHook, AgentHookContext, HookDecision

from raven_token_optimizer.gate import SessionOptimizationTracker
from raven_token_optimizer.sync import (
    resolve_ledger_db_path,
    resolve_sessions_dir,
    resolve_telemetry_dir,
    resolve_trends_db_path,
    sync_raven_to_trends,
)


class TokenOptimizerHook(AgentHook):
    """Lifecycle hook: manages dedup cache epochs, compaction invalidation, and trends.db sync."""

    def __init__(
        self,
        tracker: SessionOptimizationTracker,
        *,
        trends_db_path: Path | None = None,
        ledger_db_path: Path | None = None,
        telemetry_dir: Path | None = None,
        sessions_dir: Path | None = None,
        sync_on_send: bool = True,
        sync_interval_seconds: float = 30.0,
        include_topic: bool = False,
    ) -> None:
        self._include_topic = bool(include_topic)
        self._tracker = tracker
        self._trends_db_path = trends_db_path
        self._ledger_db_path = ledger_db_path
        self._telemetry_dir = telemetry_dir
        self._sessions_dir = sessions_dir
        self._sync_on_send = bool(sync_on_send)
        self._sync_interval_seconds = max(0.0, float(sync_interval_seconds))
        self._last_msg_count: dict[str, int] = {}
        self._last_sync_ts: float = 0.0

    @property
    def name(self) -> str:
        return "token_optimizer_hook"

    async def before_user_inbound(self, ctx: AgentHookContext) -> HookDecision:
        try:
            self._tracker.set_active_session(ctx.session_key)
            # Detect compaction/history shrinkage between turns
            if isinstance(ctx.session_history, list):
                cur_len = len(ctx.session_history)
                prev_len = self._last_msg_count.get(ctx.session_key, 0)
                if prev_len > 0 and cur_len < prev_len:
                    self._tracker.bump_epoch(ctx.session_key, clear_files=True)
                self._last_msg_count[ctx.session_key] = cur_len
        except Exception:
            pass
        return HookDecision()

    async def before_iteration(self, ctx: AgentHookContext) -> HookDecision:
        try:
            self._tracker.set_active_session(ctx.session_key)
            if isinstance(ctx.messages, list):
                cur_len = len(ctx.messages)
                prev_len = self._last_msg_count.get(ctx.session_key, 0)
                # Window compaction / trimming removes earlier read_file content from context -> reset cache!
                if prev_len > 0 and cur_len < prev_len:
                    self._tracker.bump_epoch(ctx.session_key, clear_files=True)
                self._last_msg_count[ctx.session_key] = cur_len
        except Exception:
            pass
        return HookDecision()

    async def after_iteration(self, ctx: AgentHookContext) -> HookDecision:
        try:
            self._tracker.set_active_session(ctx.session_key)
            # Scan tool calls in the latest assistant message/response for mutations
            if isinstance(ctx.messages, list):
                self._scan_recent_mutations(ctx.session_key, ctx.messages)
                self._last_msg_count[ctx.session_key] = len(ctx.messages)
            await asyncio.to_thread(self._tracker.flush_savings)
        except Exception:
            pass
        return HookDecision()

    async def after_send(self, ctx: AgentHookContext) -> HookDecision:
        try:
            self._tracker.set_active_session(ctx.session_key)
            await asyncio.to_thread(self._tracker.flush_savings)
            if self._sync_on_send:
                now = time.monotonic()
                if (now - self._last_sync_ts) >= self._sync_interval_seconds:
                    self._last_sync_ts = now
                    await asyncio.to_thread(self._sync_once)
        except Exception:
            pass
        return HookDecision()

    def _scan_recent_mutations(self, session_key: str, messages: list[dict[str, Any]]) -> None:
        """Invalidate cached files if the latest iteration invoked mutating tools."""
        if not messages:
            return
        # Inspect tail messages from the current iteration
        for msg in messages[-4:]:
            if not isinstance(msg, dict):
                continue
            tool_calls = msg.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                tname = str(fn.get("name") or "").strip()
                if tname in {"exec", "run_shell", "shell"}:
                    self._tracker.bump_epoch(session_key, clear_files=True)
                    return
                if tname in {"write_file", "edit_file"}:
                    raw_args = fn.get("arguments")
                    args_dict: dict[str, Any] = {}
                    if isinstance(raw_args, dict):
                        args_dict = raw_args
                    elif isinstance(raw_args, str) and raw_args.strip():
                        import json

                        try:
                            parsed = json.loads(raw_args)
                            if isinstance(parsed, dict):
                                args_dict = parsed
                        except ValueError:
                            pass
                    path = args_dict.get("path") or args_dict.get("file_path")
                    if isinstance(path, str) and path.strip():
                        self._tracker.invalidate_path(path, session_key=session_key)

    def _sync_once(self) -> dict[str, Any]:
        return sync_raven_to_trends(
            telemetry_dir=self._telemetry_dir or resolve_telemetry_dir(),
            sessions_dir=self._sessions_dir or resolve_sessions_dir(),
            trends_db_path=self._trends_db_path or resolve_trends_db_path(),
            ledger_db_path=self._ledger_db_path or resolve_ledger_db_path(),
            create_trends_if_missing=True,
            include_topic=self._include_topic,
        )
