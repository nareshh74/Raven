# Decision Routing, Coding Pool Balancer & ACP Subagents (As-Built)

Live contract for provider-independent decision routing, two-stage coding pool dispatch, ACP connection pooling/leases, and external harness presets.

## Decision Model Wire Registry (`raven/agent/decision_model.py`, `raven/providers/decision_protocols.py`)

Configured live under `decisionModel` (`raven/config/raven.py::DecisionModelConfig`, read via `raven/config/live.py::decision_settings`):
- Fields: `model`, `provider`, `useForSkills`, `useForSpecialists`, `protocol`, `endpointPath`, `timeoutSeconds` (`0.5..15.0s`).
- **Zero model-name hardcoding:** `resolve_decision_capability` merges declared metadata (`spec -> section -> served -> overlay`) into `DecisionCapability` (`protocol_id`, `endpoint_path`, `auth_header`, `structured_output`, `is_reasoning`). `validate_endpoint_path` rejects origins, queries, backslashes, control chars, and `..` traversal.
- **Bounded, fail-open circuit breaker (`decision_model.py`):**
  - `_FAILURE_THRESHOLD = 3`, `_TRANSIENT_COOLDOWN_S = 30.0`.
  - HTTP `401`/`403` (`_AUTH_STATUS_CODES`) immediately opens `_AUTH_COOLDOWN_S = 900.0` (PR #89).
  - HTTP bodies are scrubbed before logging (`_redact_obj`, `_scrub_text` fail-closed on sensitive keys/tokens).
  - Keepalive httpx pooling avoids cold TCP/TLS stalls; binding resolution is offloaded from the event loop.

## Specialist Assignment & Two-Stage Coding Pool Balancer

### Stage 1: Semantic Role Selection (`raven/agent/subagent/assignment.py`)
- Shared by `spawn` (`raven/agent/subagent/spawn_tool.py`) and DAG nodes (`raven/agent/subagent/dag_tool.py`, `dag_runner.py`).
- Pinned instances or explicit harness names bypass the decision model (`selection_mode = "pinned" | "explicit"`).
- Automatic requests (`AUTO_SUBAGENTS = (None, "", "auto", "Coding Pool")`) consult the decision model. When `>= 2` coding pool members are configured, Stage 1 collapses pool harnesses into one virtual `"Coding Pool"` candidate (`_collapse_roster_text`) so the decision model picks semantic role (`Coding Pool` vs. non-coding specialists) rather than guessing which coding harness is least busy. Score-based routing overrides were removed (PR #90).
- Every dispatch emits one structured `subagent.assignment` log line and appends one row to `usage-YYYY-MM-DD.jsonl`.

### Stage 2: Capacity & Cooldown Balancing (`raven/agent/subagent/pool_balancer.py`)
Configured under `subagents.codingPool` (`raven/config/schema.py::SubagentsConfig.coding_pool` -> `CodingPoolConfig` via `Base` camelCase alias: `enabled`, `members`, `providerGroups` / `provider_groups`, `exclude`; `"Coding Pool"` is reserved and rejected as a literal agent name):

- **`CodingPoolBalancer`** persists cooldowns and recency timestamps atomically to `<RAVEN_HOME>/pool_balancer_state.json`.
- **Selection order (`reserve`):** Filters out harnesses in group or harness cooldown, then picks minimum `(in_flight_group_leases, in_flight_harness_leases, last_group_ns, last_harness_ns)`. If every member is cooled, picks earliest cooldown expiry (`panic_fallback=True`). Explicit picks reserve via `reserve_pinned` (honoring user choice even during cooldown, logging `cooled_override=True`).
- **Lease lifecycle:** `pending` (`pending_ttl_s = 120`) -> `activate` (`active_ttl_s = 7200`) -> `release(outcome)`.
- **Outcome classification (`classify_outcome`):** Inspects typed provider/transport signals (never status codes embedded in task text):
  - `OK`: clears group failure streak.
  - `TASK_FAIL`: releases lease with no cooldown.
  - `GROUP_LIMIT` (402/429/quota/rate_limit): exponential group backoff `min(600, 30 * 2**(streak-1))` capped at `1800s`, respecting `Retry-After` + `1.0..1.2x` jitter.
  - `HARNESS_FAULT` (auth 403/auth error -> `180s`; transport/timeout/5xx/short infra failure -> `20s`): cools only that harness.

## ACP Pool, Prompt Lease & Semantic Handover

### Connection Pool (`raven/acp_client/pool.py`)
- Module singleton shared by `SubagentManager` and `SubAgentDagTool` (survives hot config rebuilds without leaking processes).
- **Slot isolation key (`LAUNCH_PARAMS`):** `(agent_name, command, normalized cwd, env, binding, machine, event_loop)`. `_cwd_key` normalizes local paths (`abspath` + `normcase`) and remote POSIX paths (`normpath`). Editing pinned config `cwd` folds into `config_key` and retires old processes.
- **Liveness & scaling caps:**
  - Stale probe threshold: `_STALE_AFTER_S = 300.0`, `_PROBE_TIMEOUT_S = 5.0`, `_PROBE_CACHE_TTL_S = 3.0`.
  - Handshake budget: `_HANDSHAKE_TIMEOUT_S = 120.0` (overridden by `readyTimeoutMs`).
  - Cold starts gated by per-harness semaphore `_COLD_START_CONCURRENCY = 2`; excess idle connections evicted above `_MAX_IDLE_CONNECTIONS = 16` (closed in parallel).

### Activity-Aware Prompt Lease & Cancel Retirement (`raven/acp_client/client.py`, `acp_agent.py`, `protocol.py`)
- **`AcpClient._await_prompt`** enforces three coordinated bounds:
  - `_PROMPT_IDLE_TIMEOUT_S = 180.0` (no activity, no open tool calls);
  - `_PROMPT_TOOL_GRACE_S = 540.0` (while tool calls remain open);
  - `_PROMPT_HARD_MAX_S = 1800.0` (`protocol.DEFAULT_PROMPT_BUDGET_S`, or explicit caller timeout).
- While Raven is answering an agent-initiated request (`_session_answering > 0`, e.g., permission/ask_user), the idle clock stays refreshed. Terminal tool updates wake the wait loop immediately so shortened leases take effect without waiting out the old tool grace.
- **Cancel retirement & session quarantine:** When `session/prompt` times out and `session/cancel` does not settle cleanly, `AcpAgentBackend` retires the connection (`pool.retire`) and quarantines the stateful session so subsequent tasks spawn a fresh server/session instead of hanging on a wedged pipe.
- **Teardown & framing:** `_READER_LIMIT = 8 MiB` on stdio pipes; `STDIN_DRAIN_TIMEOUT_S = 10.0`; POSIX `killpg` / Windows kill-on-close Job Object (`raven/acp_client/windows.py`) + `taskkill /T /F` fallback.
- **DAG registry persistence (`raven/agent/subagent/dag_store.py`, `instances.py`):** Compact JSON + async write-queue group commit / batched flushes prevent write amplification and write timeouts (PR #76, #81).

### Semantic Handover (`raven/agent/subagent/dag_handover.py`)
- Reassigned DAG nodes receive bounded handover context (`_PARTIAL_SUMMARY_CAP = 16000` chars) preserving assistant narration and ordered tool-call statuses even when a prior turn failed before producing a final answer.
- Carried subagent text is role/tag-escaped (`escape_handover_text`) and wrapped in nonce-tagged untrusted data fences (`wrap_untrusted(..., source="subagent")`).

## External Harness Presets (`raven/agent/subagent/presets.py`, `acp_registry_presets.py`, `mirasim_presets.py`)

- Every preset specifies one measured transport (no silent transport fallback): native ACP (`Hermes Agent`, `OpenCode`, `OpenClaw`, `MiniMax Code`, `DSH`), pinned ACP adapter shims (`Claude Code`, `Codex`), bundled Mirasim shim (`raven/acp/mirasim`), or OpenAI-compatible remote (`MiroThinker`).
- Shims are version-pinned; the underlying user-installed agent executables are never silently fetched so local logins and versions stay authoritative.
- Capabilities (`session/load`, `session/resume`, `session/fork`) are negotiated at `initialize` handshake rather than hardcoded.

## Verification Gates
- `tests/test_decision_protocols.py`, `tests/test_decision_routing_fixes.py`, `tests/test_assignment_decision_model.py`, `tests/test_pool_balancer.py`.
- `tests/test_acp_pool_cwd_isolation.py`, `tests/test_acp_pool_loops.py`, `tests/test_acp_pool_idle_close.py`, `tests/test_acp_timeout_resilience.py`, `tests/test_acp_client_resume.py`, `tests/test_subagent_dag_handover.py`.
