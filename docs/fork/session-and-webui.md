# Session Store, RPC Paging & WebUI Transcript Caching (As-Built)

Live architecture for sub-2s conversation loading, session tail caching, cursor paging, and WebUI eager earlier-message prefetch with bounded LRU eviction.

## Backend Session Tail Cache & Paging (`raven/session/manager.py`, `raven/rpc/methods/session.py`)

Configured under `sessions` (`raven/config/raven.py::SessionsConfig`):

| Config Key | Default | Bounds | Role |
|---|---|---|---|
| `sessions.warmRecent` | `10` | `0..200` | Number of recent idle conversations kept in the warm tail LRU (`SessionManager._tails`). Running sessions stay pinned in the full cache. |
| `sessions.resumeTail` | `50` | `0..5000` | Trailing messages cached and served first on `session.resume` (`0` serves full history). |
| `sessions.autoResume` | `false` | Strict boolean | Opt-in recovery of unfinished non-Telegram user turns after active boot/promotion. |

## Interrupted Turn Recovery

The lane-local `active_turns/` directory indexes only open turns; JSONL remains the source of truth. Recovery checks the transcript before admission, never adds a duplicate user prompt, and uses a transient system continuation for the model. Orphan tool results say the outcome is unknown and require user approval before retrying.

### Interrupted Subagent / DAG Recovery

With `sessions.autoResume` on, boot, promotion and reload also reconcile `<session>/subagents/nodes.json`: local spawns left `running` (hard kill) or cancelled with `ending.cause="gateway_restart"` (graceful stop/reload), plus the unfinished nodes of their DAG runs. Each session gets one `Origin.SUBAGENT` wake listing terminal-completed nodes and their `.out.md` paths, interrupted nodes (agent, instance handle, cwd, task) and never-dispatched nodes, with an instruction to verify workspace/git/remote state before redispatching. User-cancelled work, spawns owned by remote pickup, standalone remote runs and sessions held by manual autonomy/open questions are skipped. ACP `agentId` is committed as soon as `session/new` succeeds so a restart can attempt `session/load`; a rejected reopen falls back to a fresh session. A definitive first-turn failure clears the new binding, while interruption preserves it unless cancellation fails to settle.

Recovery reconciles run-wide claims against durable node status, dispatch artifacts, the manifest and graph. Only terminal completion in `nodes.json` belongs to **Completed**; provisional `.out.md` files do not prove completion. Execution evidence identifies **Interrupted**; never-started downstream nodes belong to **Pending**, not unknown-agent interruptions. Hard-killed DAG claims are persisted as restart-cancelled or never-dispatched skipped claims rather than left `running`. Before queueing, recovery persists an attempt receipt with `done=false` and the wake's content digest. It marks the receipt done only after finding the matching inbound `Origin.SUBAGENT` message followed by its own durable assistant reply in the parent's saved JSONL. Queue admission, saved input alone, an in-memory reply, or turn completion without that saved reply is not an acknowledgement. A crash before the parent saves its reply retries within the TTL and attempt limits; after the reply, restarts reconcile the receipt without sending another wake.

Existing transcript `turn_ended.status` carries quiet resumed, parked, quarantined and `interrupted_restart` notices; resumed, parked and quarantined notices are persisted first and then also ride the existing live `notice` event (`kind: session_resume`); `notice_id` (session, turn, status) is stored on the row and deduplicates history against the live frame and a short per-session replay on subscribe. `interrupted_restart` is a stored row only and is never published live. A gateway stop is non-terminal, unlike explicit user cancellation. Unsafe tools, manual autonomy, unresolved questions, stale work and irreducible context overflow park visibly. Three failed recovery attempts quarantine; a manual next turn replaces the marker. Disabling auto-resume preserves markers without replay. With `sessions.autoResume=false` the marker directory is never created, probed or written: recovery is a true no-op, so an unwritable marker path cannot fail startup or turns. The 10-starts/5-minute cap is persisted in `active_turns/starts.rate`; excess candidates are deferred, not dropped. Shutdown and demotion drain turns and marker I/O before releasing `gateway.lock`; a failed drain keeps the lock.

Queued follow-ups and durable interactive waits are not recovered. Local subagent graph frontiers are reported to the parent, never automatically redispatched. Verification: `tests/test_session_auto_resume.py`, `tests/test_session_child_resume.py` and adjacent session-persistence/transcript-store tests.

Key invariants:
- **`TailView` & `read_session_tail`:** Reads trailing messages with O(1) tail seek for trailing metadata records and repairs dangling tool calls (`repair_dangling_tool_calls(..., mark_synthetic=True)`).
- **Stat-stamped metadata scan cache:** `SessionManager` caches listing scans keyed by `(mtime_ns, size)` (`_SCAN_CACHE_LIMIT = 2048`) and bounds unloaded full sessions at `_CACHE_LIMIT = 64` (never evicting sessions with unsaved state or active callers).
- **Single-writer safety:** `SessionWriterConflictError` refuses concurrent saves if the underlying session file changed on disk since load.
- **Cursor paging (`session.resume`):** Serves the last `sessions.resumeTail` rows immediately alongside cursor metadata (`before` paging) so large transcripts never block first paint.

## RPC `<2s` p99.999 Conversation Load Guarantees (PR #84)

To eliminate event-loop stalls during WebUI conversation loads:
- **Off-loop execution:** `session.list`, `session.resume`, `tasks.boards`, `config.get`, `instances`, `page_behind_sources`, and `CronService._process_due` (offloading `_prepare_due_job_ids`, `_claim_due_job`, and `_writeback_locked`) run blocking disk reads/writes off the asyncio event loop (`asyncio.to_thread`).
- **Deduplication & stat-stamp reuse:**
  - `raven/rpc/methods/tasks.py` deduplicates concurrent `tasks.boards` builds per workspace.
  - `raven/agent/task_board/overview.py` and `raven/agent/subagent/instances.py` reuse cached payloads when directory mtimes are unchanged.
  - `raven/agent/tools/background_exec.py` uses Windows `ctypes` `OpenProcess` for fast `pid_alive` checks, retires dead records automatically, and caches `live_records` by directory stat stamp.
- **Transport hygiene (`raven/rpc/transports/ws.py`):** Per-message deflate is disabled (`compress=False`) and port-scoped session cookies (`raven_session_<port>`) prevent multi-gateway auth collisions.
- **WebUI polling guard (`ui-web/src/features/tasks/boards.ts`):** Background `pageTimer` and `badgeTimer` polls share an in-flight counter so slow polls never stack while manual refreshes remain responsive.

## WebUI Eager Earlier-Message Prefetch & LRU Eviction (`ui-web/src/state/session/earlier.ts`, `registry.ts`)

Shipped in PR #97 to eliminate manual "Load earlier messages" waits while keeping browser memory bounded:

- **Paging & lookahead:** Fetches older pages of `PAGE = 100` rows in the background with `LOOKAHEAD = 2`, prepending earlier history (`prependHistory`) with scroll anchoring.
- **Live-turn guard:** Prefetching and repainting are refused while a turn is actively streaming (`turn`) so streaming rows are never dropped.
- **Bounded LRU memory budget:**
  - Global ceiling: `BUDGET = 1000` memory units across cached rows + parked rendered segments (`registerWeight`, `registerParkedIds`).
  - Per-conversation retention floor on trim: `TAIL = 50` rows.
  - **Eviction order (`evict(active)`):** Least-recently-viewed non-active, unguarded (`registerEvictionGuard`) conversations drop oldest rows/segments first down to `TAIL = 50` (and can drop cached rows completely while preserving `has: true` reload metadata so revisits cleanly reload from tail and resume background prefetch).
  - **Active protection:** The active conversation is never evicted.

## Verification Gates
- Backend: `tests/test_session_manager.py`, `tests/test_session_open_offload.py`, `tests/test_rpc_tasks.py`, `tests/test_rpc_tasks_board.py`, `tests/test_rpc_transport.py`, `tests/test_shell_background.py`, `tests/test_subagent_instance_registry_reload.py`, `tests/test_task_board_overview.py`.
- Frontend: `ui-web/src/state/session/earlier.test.ts`, `ui-web/src/state/session/registry.test.ts`, `ui-web/src/features/tasks/boards.test.ts`, `ui-web/src/features/transcript/store.lane.test.ts`, `ui-web/src/features/transcript/TranscriptPage.test.tsx`.
