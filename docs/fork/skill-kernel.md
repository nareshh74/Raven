# Skill Kernel V2 & `raven-skillpack` (As-Built)

Live architecture for skill discovery, routing, activation, compaction survival, pre-tool gates, and external-harness skillpacks.

## Engine Modes & Configuration (`raven/config/raven.py`)

Configured under `skillForge` (`SkillForgeConfig`):

| Config Key | Default | Role |
|---|---|---|
| `skillForge.engine` | `"legacy"` (`"legacy" \| "shadow" \| "v2"`) | Selects skill activation engine. |
| `skillForge.shadowTimeoutMs` | `25` | Timeout box for read-only shadow runs beside legacy. |
| `skillForge.shadowLogPath` | `"~/.raven/telemetry/skill_shadow_diffs.jsonl"` | Hash-only shadow diff JSONL log. |
| `skillForge.budgets.startupMetadataMaxPct` | `0.02` | Startup catalog share of context window (fallback `8000` chars, max `10000` tokens). |
| `skillForge.budgets.explicitStackMax` | `5` | Max explicit `/skill` or `$skill` refs stacked in one turn. |
| `skillForge.budgets.sessionStartSkills` | `[]` | Skills pre-activated at session start (warn above `24000` tokens). |
| `skillForge.budgets.autoInjectMaxPerTurn` | `3` | Auto-injected full bodies per turn. |
| `skillForge.safety.strictPluginNegotiation` | `true` | Enforces `SKILL_ENGINE_API_VERSION` match on V2 plugin. |
| `skillForge.safety.stripUntrustedExecutionControls` | `true` | Strips execution-control frontmatter from untrusted external skills. |
| `skillForge.blocklist` | `[]` | Live-read per-turn denylist across all sources and `read_skill`/`use_skill`. |

Note: `skillForge.blocklist` is read live per turn (`raven/config/live.py`); startup-captured fields (`enabled`, `alwaysMax`, `autoInstall`) require reload (`raven/config/self_surface.py`).

## Thin Core Seams (`raven/skills/`)

- **`raven/skills/protocol.py` (`SKILL_ENGINE_API_VERSION = 1`):** Defines `SkillActivation` protocol (`resolve_input`, `build_startup_catalog`, `plan_turn_fast`, `plan_turn_semantic`, `plan_spawn`), wire helpers (`resolution_to_wire`, `resolution_from_wire`), `SkillDescriptor`, `InputResolution`, `ActivationLedgerEntry`, `SkillDeltaItem`, `SkillActivationPlan`, `LegacySkillEngine`, and `RecoveryClass` (`A`..`D`) fail-open recovery (`recover_activation`).
- **`raven/skills/shadow_hook.py`:** Runs V2 `plan_turn_fast` read-only beside legacy on at most `MAX_INFLIGHT = 2` daemon threads (recording `ShadowSaturated` on saturation) and logs hash-only diffs via a single background writer thread (`_WRITE_Q`, `maxsize=64`, drop on full). Never raises into or mutates the turn.
- **`raven/skills/telemetry.py`:** Emits zero-PII `skill.turn` and `skill.gate` rows to `{telemetry_dir}/skill-events-YYYY-MM-DD.jsonl` via a bounded background queue (`_QUEUE_MAX = 256`), separate from LLM billing `usage-*.jsonl`.

## V2 Plugin (`plugins-dist/raven-skill-kernel/`)

- **`raven_skill_kernel/engine.py` & `bm25.py`:** Standalone pure-Python BM25F index cached by catalog fingerprint (independent of core `SkillRouter` so shadow parity compares two independent plans).
- **Startup Catalog (`StartupCatalogSnapshot`):** Built once at session start and frozen for KV-cache prefix stability (`INV-KV-02`). Startup budget calculations skip uncompacted raw history (PR #74).
- **Turn Planning:**
  - `plan_turn_fast`: deterministic explicit `/skill`/`$skill` parsing, path/glob cues, BM25F lexical scoring (`MIN_SCORE = 1.25`, `MAX_AUTO = 3`, `MAX_SHORTLIST = 6`), anchor reminders (`ANCHOR_MIN_RAW = 2.5`, `ANCHOR_MIN_HITS = 2`, `MAX_ANCHOR_REMINDERS = 3`), and body ceilings (`SINGLE_BODY_MAX = 8192`, `TURN_BODY_MAX = 16384`).
  - `plan_turn_semantic`: optional bounded semantic rerank honoring `decisionModel.timeoutSeconds` (never clamped to 1.95s, PR #78) and failing open cleanly without synthetic `RuntimeError` (PR #92).
- **Unified `/skill` Ingress (`raven_skill_kernel/slash.py`, `raven/rpc/methods/slash_routing.py`, `raven/rpc/methods/command_dispatch.py`):** One resolution path across RPC, ACP, WebUI, and TUI (`slash.exec`, `complete.slash`, `command.dispatch`). Builtin commands (`new`, `help`, host-declared builtins) remain reserved; ambiguous multi-scope slugs return disambiguation choices (`scope/slug`).

## Legacy Hybrid Router & Tool-Surface Normalization

- **`raven/agent/skills/router.py` (`SkillRouter`, `build_session_snapshot`):** Stdlib-only BM25F + path-cue router (`MatchTier`: `EXPLICIT > TRIGGER_OR_NAME_AUTO > PATH_AND_LEXICAL_AUTO > PATH_SHORTLIST > LEXICAL_SHORTLIST`). Appends `<raven-skill-context source="harness">` at user-message tail, neutralizes forged closing tags inside untrusted `SKILL.md` bodies, guards UNC realpath stalls, and runs snapshot diffs off-loop (PR #82).
- **`raven/agent/tools/skill_hub.py` (`read_skill`):** Accepts qualified IDs (`local/<slug>`, `hub/<slug>`), bare on-disk directory keys when display name differs, cross-prefix normalization with ambiguity detection, and `'## '` section headings (PR #83, #91).
- **Read budgets:** `skillForge.budgets.read_skill_max_per_session` bounds skill-body deliveries. Repeating a resident canonical skill/section within a turn returns a short reminder instead of another full body; an evicted body can be loaded again if the session `read_skill` budget has not been exhausted.

## Activation Ledger, Residency & Compaction Survival

- **`raven/agent/tools/skill_gates.py` (`SkillReadTracker`, `SkillResidencyRecord`):** Thread-safe, session-scoped ledger recording `canonical_id`, `content_digest`, `delivered_in_session`, `resident_in_context`, `last_used_seq`, `loaded_sections`, and recent `touched_paths` (capped at `32`).
- **Compaction survival (`raven/context_engine/history/compacting/retention.py`, `runtime.py`, `raven/context_engine/segments/render.py`, `raven/context_engine/assembler.py`):** When history compacts, resident skills in the Activation Ledger are restored via `<raven-restored-skills source="harness">` / `compaction_restore` deltas rather than silently lost.
- **Pruning is eviction:** Replacing a `read_skill` tool body with a reference records its canonical skill ID in pruning metadata and clears its ledger residency, including prune-only passes. An "already loaded" anchor must never stand for a pruned body. Restoration remains a turn-tail delta, not a change to the startup catalog.
- **Summary budget:** The compaction writer requests `reasoning_effort="low"` and the default `context.history.compacting.summary.maxTokens` is `12000`, leaving room for summary prose on reasoning models.
- **Declarative Pre-Tool Gates (`raven/agent/tools/skill_gates.py`):** Enforces built-in gates (e.g., `ship` before `gh pr create|edit|merge`, verifying required PR headings, non-empty evidence fences, and absence of local home paths) plus `require_before_tool` rules declared in `SKILL.md` YAML frontmatter. Bypassed only when `RAVEN_DISABLE_SKILL_GATES=1`.

## External-Harness Skillpack CLI (`tools/raven-skillpack`)

Rust crate building immutable skill-pack releases and wiring native hooks for Claude Code, Codex, Copilot CLI, DSH, and Hermes:

- **Startup tiers (`src/catalog.rs`, `src/router.rs`, PR #95):** Full bodies at session start only for `caveman`, `i-have-adhd`, and `verify-and-stop`; other universal/coding skills remain Tier-1 directives loaded on demand. Retired `archify`, `archify-review`, and `archify-tuning` are excluded from manifests, catalogs, and cached turn responses.
- **Approved roots (`reindex`):** `.raven/skills`, `~/.raven/workspace/skills`, `~/.claude/skills`, `~/.codex/skills`, `~/.copilot/skills`, `~/.hermes/skills`, `~/.agents/skills` (+ explicit `--extra-dir`). Links escaping an approved root are rejected.
- **Hook safety & fail-open:** Hooks use read-only SQLite queries and `50 ms` busy timeouts on residency/cache/telemetry writes; on error or contention hooks exit `0` with empty stdout/stderr. Only successful post-tool events record verified reads (never pre-tool hooks).
- **Atomic pointer deployment (`src/install.rs`):** Hook commands target `releases\current` backed by atomic `release_pointer.json` (no Windows symlink privilege required). `sync` is dry-run unless `--apply` is passed, preserves unowned third-party hooks, and tracks owned entries in `install_manifest.json`. Codex trust hashes require explicit `--trust-codex-hooks`.

## Verification Gates
- Python: `tests/test_skill_kernel_phase1_shadow.py`, `tests/test_skill_kernel_phase2_ingress.py`, `tests/test_skill_kernel_phase3_routing.py`, `tests/test_skill_kernel_phase3_tools_compaction.py`, `tests/test_skill_kernel_v2_hardening.py`, `tests/test_skill_invocation_hardening.py`.
- Rust: `cargo test` in `tools/raven-skillpack`.
- ARM64 characterization baselines: `docs/design/phase0a-arm64-baselines.md`.
