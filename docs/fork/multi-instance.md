# Multi-Instance & Zero-Downtime Control Plane (As-Built Phase 1 & 2)

Live contract for concurrent Raven instances, lane isolation, and blue/green upgrades. Covers shipped Phase 1 (PR #71) and Phase 2 (PR #77).

## Directory & Ownership Model

| Boundary | Env / Resolver | Owned State |
|---|---|---|
| **Slot home** | `RAVEN_HOME` (`raven/home.py::get_slot_dir`) | Process-local config/runtime files, OAuth home (`oauth_home()`), per-slot logs. |
| **Lane home** | `RAVEN_LANE_DIR` (`raven/home.py::get_lane_dir`, defaults to slot home) | Shared lane state across blue/green slots: `cron/ticks.sqlite3`, `telegram_offset.json`, `skillpack/` (`get_skillpack_dir()`), `serve.json`. |
| **Host locks** | `RAVEN_HOST_LOCKS_DIR` (`raven/gateway/leases.py::get_host_locks_dir`) | Host-wide exclusive credential locks (`<sha256(channel\0credential)>.lock`) independent of slot/lane paths. |
| **Control root** | `RAVEN_CTL_HOME` (or `%LOCALAPPDATA%/raven-ctl`) | `current.json`, `releases/<version>/manifest.json`, supervisor state, lane registry. |

## Core Runtime Contracts (Python)

### Active Turn Recovery (`raven/gateway/session_resume.py`)

Each active boot or promotion mints a fresh activation token, including retained-epoch SafeAbort rollback. Recovery starts asynchronously after readiness admission opens, under both that token and the lane ownership lock. Standby never scans. Demotion/detachment cancels recovery and drains outstanding marker I/O before lock release; a 5-second drain timeout refuses handoff.

`active_turns/` is shared lane state, not slot configuration or drain-idle work. All marker I/O is off-loop and uses the existing NTFS-safe atomic replacement helper. Ephemeral `RAVEN_LANE_CLASS=ephemeral` or `RAVEN_STATE_MODE=fork-prod` lanes scrub copied markers and refuse recovery. `scrub_active_turns(lane_dir)` is the clone scrub hook; this branch has no `fork-prod` clone implementation in `raven-ctl`.

The same worker also runs the subagent/DAG parent-wake pass (`recover_children`) under the same token, session gate, rate window and drain barrier. Receipts live in `nodes.json` and survive reload/demote; an attempt remains `done=false` until the wake's digest matches an inbound `Origin.SUBAGENT` message followed by its own durable assistant reply in the parent's saved JSONL. Queue admission, saved input alone and turn completion alone never acknowledge it. The next active boot retries unconsumed wakes within the TTL and attempt limits, or reconciles a replied wake without resubmitting even if its receipt update was interrupted. DAG recovery reports completed (durable terminal status only; `.out.md` is not proof), interrupted and never-dispatched pending nodes separately; run-wide claims are not dispatch evidence, hard-killed `running` DAG claims are persisted as cancelled/skipped, and spawns owned by remote pickup are excluded. `_flush_completed` keeps the registry `index_guard` until its writer finishes, even on timeout. A stopped or revoked store never wakes. Reload and shutdown cancel children with `restart=True` so the next active boot can tell them from a user's stop.

Verification: `tests/integration/test_session_resume_smoke.py` exercises real lock handoff and retained-epoch SafeAbort recovery without a duplicate user prompt.

### Config Write Gate (`raven/config/write_gate.py`, `raven/config/readonly.py`)
- `RAVEN_CONFIG_READONLY=1` or `RAVEN_GATEWAY_ROLE=standby` blocks all shared config/secret writes via `require_config_writable` (`ConfigReadOnlyError`).
- `set_config_readonly(True | False | None)` overrides in-process without mutating env; `set_gateway_role("active" | "standby" | "draining")` updates both `RAVEN_GATEWAY_ROLE` and the write gate.
- Reads are never gated.

### Credential Leases & Telegram Cursors (`raven/gateway/leases.py`, `raven/channels/adapters/telegram/channel.py`)
- `CredentialLease` holds a nonblocking OS file lock (`portalocker` `LOCK_EX | LOCK_NB`) for the handle's lifetime and **never unlinks** the lock file. Contention raises `CredentialLeaseUnavailable`.
- `TelegramOffsetStore` persists monotonic update offsets plus bounded completed IDs (`_MAX_DONE = 1000`, preserving staged IDs) scoped by bot token SHA-256 fingerprint using atomic file updates.

### Autonomous Schedule Tick Ledger (`raven/proactive_engine/schedulers/tick_ledger.py`)
- `TickLedger` stores claims in `<lane>/cron/ticks.sqlite3` (`WITHOUT ROWID`, primary key `(schedule_id, nominal_tick_utc)`, mandatory `PRAGMA journal_mode=WAL`, `busy_timeout=5000`).
- Statuses: `CLAIMED`, `SUCCEEDED`, `FAILED`, `INCOMPLETE_CRASH`, `MISSED_HIBERNATION`.
- Process claim gate: `autonomous_schedules_enabled()` requires not paused and `RAVEN_SCHEDULE_MODE == "live"`. `pause_claims()` stops new claims while letting in-flight ticks call `finish()`. `resume_claims(epoch=...)` rejects older epochs.

### Gateway Lifecycle & Control RPC (`raven/gateway/lifecycle.py`, `raven/rpc/control.py`)
Control-plane charter (`raven/rpc/control.py::CHARTER`, loopback WebSocket + per-boot token):
- Runtime queries: `gateway.status`, `gateway.channels.live`, `gateway.channels.qr`, `gateway.drain_status`.
- Lifecycle commands: `gateway.channels.start`, `gateway.reload`, `gateway.shutdown`, `gateway.demote`, `gateway.promote`.

`GatewayLifecycle` invariants:
- Only an `active` gateway may hold the lane lock (`raven/gateway/lock.py`). A `standby` starts with `tick_ledger.pause_claims()`.
- **`demote(grace=30.0)` order:**
  1. `tick_ledger.pause_claims()` + role `draining` (flips config read-only).
  2. Deactivate ingress (returns `{"ok": False, "reason": "busy"}` on timeout).
  3. `leave_agents_running()` (remote ACP agents stay alive across cutover) + detach.
  4. Quiesce active turns/DAGs/work (`max(30.0, grace)`).
  5. Verify `persisted_work(roots)` is readable (`watch_work`, `remote_runs`, `dag_store`—never mutating or claiming records).
  6. `checkpoint_wals(roots)` executes `PRAGMA wal_checkpoint(TRUNCATE)` on every lane `-wal`; refuses handoff if any WAL reports `busy`.
  7. Release ingress, flip role to `standby`, close lane lock.
- **`promote(epoch=...)` order:** acquires lane lock (off-loop), sets `active` + `staying()`, calls `tick_ledger.resume_claims(epoch=...)` *before* activating ingress. Failed promotion pauses claims, restores read-only, and keeps the lane lock in `draining` until `demote` quiesces it.

### EverOS Ownership Gate (`plugins-dist/everos-memory/raven_everos/config.py`, `server.py`)
- `RAVEN_EVEROS_MODE` accepts `managed` (default), `attach-only`, or `disabled`.
- Under `raven-ctl`, `tools/raven-ctl/src/everos.rs` coordinates shared EverOS lifecycle; Python `server.py` skips duplicate spawns when `<root>/.index/sqlite/ome.db.lock` is held (`ome_lock_held`).

### TUI Relay (`raven/cli/_tui_relay.py`)
- When `serve.json` points at a live `raven-serve` gateway, `raven tui` avoids spinning up a second `AgentLoop` and proxies newline-JSON to the gateway's `/rpc` WebSocket.
- Injects launch `workdir` into `session.create` and `surface: "tui"` into `system.hello`.
- `_RestartingWebSocket` survives proxy cutover (`1012` close) within a `10.0s` budget by replaying **only** `system.hello` and active subscriptions; mutating requests are never replayed.

## Rust Control-Plane Crates (`tools/`)

### `tools/raven-ctl`
- Supervisor daemon owning `State` (`src/state.rs`), release verification (`src/release.rs`), EverOS coordination (`src/everos.rs`), sleep/wake (`src/sleep.rs`), HTTP control API (`src/api.rs`, `src/http.rs`), and real slot driver (`src/real.rs`).
- **Blue/Green Cutover FSM (`src/fsm.rs`, `src/ctl.rs`):**
  `Prepare -> SpawnStandby -> ReadyCheck -> HoldProxy -> DemoteActive -> PromoteStandby -> FlipProxy -> DisconnectStreams -> DrainOld -> Complete` (with `SafeAbort` / `Rollback`).
- **Strict identity gates:** Before any proxy flip, `verify_active` checks recorded `boot_id`, fresh `/health` (`pid`, `boot_id`, `role == "active"`, `epoch >= min_epoch`), and `/readyz == 200`. Crash-recovery `reconcile_cutover` probes all recorded slots and fails closed if any live PID cannot be verified.

### `tools/raven-proxy`
- Loopback ingress (`127.0.0.1:18792`, `RAVEN_PROXY_PORT`), bearer-authenticated admin API (`127.0.0.1:18796`, `RAVEN_PROXY_ADMIN`, `RAVEN_PROXY_ADMIN_TOKEN`), and OAuth callback router (`127.0.0.1:18860`).
- Maps `localhost`/loopback IPs to `prod` and `<lane>.localhost` to `<lane>`, forwarding original `Host` and `Origin`.
- Supports lane states `active`, `cutover-hold` (`--cutover-hold-ms` `1000..5000`, bounded `--queue-capacity`, HTTP `503` on timeout/full), `sleeping` (coalesced `POST /v1/lanes/{lane_id}/wake` to `raven-ctl`), and `unavailable`.
- `POST /routes/lane/{lane_id}/disconnect-streams` retires only prior upstream generations (WebSocket `1012`, SSE EOF) while preserving connections on the new upstream.
- **OAuth callback isolation (`src/oauth.rs`, `raven/mcp/oauth.py`):** Slots register private callback listeners with `RAVEN_SLOT_ID` + `RAVEN_OAUTH_STATE_SECRET`. Signed state `<slot>.<nonce>.<hmac>` (HMAC-SHA256, 300s TTL) routes callbacks straight to the originating slot regardless of active lane cutover.

### `tools/raven-shim`
- Stable launcher binary resolving `RAVEN_RELEASE_DIR` -> `current.json` (verified) -> `RAVEN_LEGACY_EXE` (only when `current.json` absent).
- `verify_managed` validates version pattern, rejects symlinks and Windows reparse points on every path component, enforces canonical containment inside `ctl_root`, and verifies the SHA-256 hash of `venv/Scripts/raven.exe` against `releases/<version>/manifest.json`.

## Verification Gates
- Python: `tests/test_phase1_paths_storage.py`, `tests/test_phase1_tick_ledger.py`, `tests/test_phase1_gateway_drain.py`, `tests/test_phase1_drain_everos.py`, `tests/test_phase1_everos_gates.py`, `tests/test_phase2_leases_tui_oauth.py`.
- Rust: `cargo test` in `tools/raven-ctl`, `tools/raven-proxy`, and `tools/raven-shim`.
