# Autopilot Modes & Fork-Bundled Plugins (As-Built)

Live architecture for conversation autopilot policies, hard action gates, fork-bundled plugins (`plugins-dist/`), and specialist/tool extensions.

## Autopilot Modes (`raven/agent/autopilot.py`, `ui-web/src/state/autopilot.ts`)

### Policy & Persistence
- Modes: `manual`, `balanced` (default), `auto`. Configured globally at `agents.defaults.autopilotMode` (`raven/config/schema.py`, legacy alias `autonomyMode`) and overridden per session via `config.set` (`scope: "session"`, `ui-web/src/state/autopilot.ts`).
- **Typed policy rule:** Prompt renderers, subagent announcers, `ask_user`, and the turn loop read `AutopilotPolicy` rather than branching on raw mode strings.
- **Turn-snapshot & subagent ceiling:** Each turn snapshots its `AutopilotPolicy` at start (UI changes take effect on the next turn). Subagents inherit `policy.for_subagent()` as a ceiling; in `auto`, subagents are instructed not to call `ask_user` and instead terminate with `BLOCKED: <reason> | <target>`.

### Hard Gates (Enforced in Every Mode)
`check_command(command, cwd)` runs in `manual`, `balanced`, and `auto` alike; unparseable commands fail closed. Hard-gated classes:
- **Destructive commands:** `git reset --hard`, `git push --force` / `-f` / `+ref`, recursive forced deletes (`rm -rf`, PowerShell `Remove-Item`/`ri -Recurse -Force`, Windows `del`/`erase`/`rd`/`rmdir /s`).
- **Shared-branch writes:** `git commit` or `git push` (or remote branch delete) targeting `main`, `master`, `develop`, or `release*`.
- Nested shell invocations (`bash -c`, `pwsh -Command`, `cmd /c`) are recursively unpacked and checked.

### `auto` Continuation, Preemption & One-Shot Finalizer
- **Gate reasons (`GateReason`):** `hard_gate`, `missing_required_input`, `operational_blocker`.
- **Non-gate `ask_user` preemption:** Routine confirmation prompts in `auto` are intercepted (`ASK_PREEMPT_BUDGET = 2`, `ASK_LIMIT_STOP = 2`) with `AUTO_ASK_PREEMPT` / `AUTO_ASK_LIMIT_MESSAGE` instead of interrupting the user.
- **One-shot closing-tail bounce (`has_permission_tail`, `TAIL_BOUNCE_BUDGET = 1`):** Strips fenced/quoted blocks, inspects the trailing `TAIL_CHARS = 500` chars for permission prompts (`want me to`, `should I proceed`, option menus with `reply with`, self-imposed hold trailers), and bounces once with `AUTO_CONTINUE_DIRECTIVE` when no hard gate is pending.
- **Circuit breaker (`FAILURE_LIMIT = 2`):** Two identical consecutive tool call failures trigger `CIRCUIT_BREAKER_MESSAGE`, forcing a strategy change or blocker report.
- **Metadata freshness (`raven/session/manager.py`, PR #87):** Session metadata patches (e.g., autopilot mode switch) persist without rewriting message timestamps.

## Fork-Bundled Plugins (`plugins-dist/`)

### `plugins-dist/token-optimizer` (`raven_token_optimizer`)
Native integration of `alexgreensh/token-optimizer` across three surfaces:
- **Tool (`plugin.py`):** Exposes `measure.py` CLI actions (`report`, `scan`, `quick`, `doctor`, `health`, `trends`, `coach`, `drift`, `codex-doctor`, `copilot-doctor`, `hermes-doctor`, `hermes-summary`) plus Raven-native actions (`sync-raven`, `session-cost`, `dashboard`).
- **`TokenOptimizerToolGate` (`gate.py`):** Session-scoped read-deduplication and non-mutating MCP refetch guard. Uses O(1) stat fingerprints on the event loop, hashes files off-loop, respects mutating verb exclusions, and records savings events.
- **`TokenOptimizerHook` (`hook.py`, `sync.py`):** `AgentHook` that detects history shrinkage/compaction (`before_user_inbound`, `before_iteration`) to bump dedup epochs, invalidates cached file reads after mutating tool calls (`after_iteration`), flushes savings off-loop, and periodically syncs Raven telemetry/ledger data into `trends.db` (`after_send`, throttled by `sync_interval_seconds = 30.0`).

### `plugins-dist/obsidian-wiki` (`raven_obsidian_wiki`)
- `ParticipantHook` / `AgentParticipant` injecting session-routed wiki context (`personal` vs. `work` vaults) based on repository git origin (`github.com` -> `personal`; Azure DevOps `dev.azure.com`/`*.visualstudio.com` and configured GitHub Enterprise hosts from `gh` `hosts.yml` -> `work`).
- Ambiguous or missing origins fall back to `personal` with an explicit warning; respects user "no tools" phrasing (`NO_TOOLS_RE`) and never reads credentials from `hosts.yml`.

### `plugins-dist/everos-tools` (`raven_everos_tools`)
- Registers unified long-term EverOS memory tools `everos_recall` (`POST /api/v2/memory/search`, hybrid with keyword fallback) and `everos_retain` (`POST /api/v2/memory/add`) for cross-harness memory access.

## Fork Tool & Specialist Extensions

- **Custom Media Providers (`raven/agent/tools/media_gen.py`, `raven/config/schema.py`, PR #31):** Extends `image_generate`, `text_to_speech` (`/audio/speech` on `provider: custom`, plus OpenRouter streaming PCM16 -> WAV), and `video_generate` to support `provider: custom` endpoints alongside OpenRouter and MiniMax.
- **Keyless Self-Hosted Firecrawl & Research MCP Ledger (`raven/agent/tools/web.py`, `agents/raven-research/run.py`, `agents/raven-research/plugins/research-flow/`, PR #22, #56):** Setting `FIRECRAWL_API_BASE_URL` / `FIRECRAWL_API_URL` or `tools.web.providers.firecrawl.baseUrl` enables keyless self-hosted Firecrawl (`_keyless("firecrawl")`). Research flow expands Firecrawl MCP env placeholders and harvests MCP-visited URLs into the trail ledger.
- **`raven-code` Discipline Gates (`agents/raven-code/plugins/code-flow/prompts/CODE_DISCIPLINE.md`, `agents/raven-code/soul.md`, PR #7, #34):** Enforces pre-write `ConsequenceMatrix` (Owner, Delivery, ConsequenceMatrix, Proof) and repo-relative external-reviewer PR evidence standards.

## Verification Gates
- `tests/test_autopilot_policy.py`, `tests/test_autopilot_hardening.py`.
- `plugins-dist/token-optimizer/tests/test_token_optimizer_plugin.py`.
- `tests/test_media_gen_custom.py`, `tests/test_web_firecrawl_base_url.py`, `tests/test_agents_research_tools.py`, `tests/test_agents_code_discipline_gates.py`.
