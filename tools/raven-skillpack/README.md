# raven-skillpack

Build immutable skill-pack releases and install native hooks for Claude Code,
Codex, Copilot CLI, DSH, and Hermes. Sync is a dry-run unless `--apply` is passed.

## Catalog and routing

Startup blocks include full bodies only for `caveman`, `i-have-adhd`,
`ponytail`, and `verify-and-stop`. Other universal and coding skills remain
Tier-1 directives and load their bodies on demand. Diagram routing and export
gates support `diagram-design` and `visual-explainer`.
Retired `archify`, `archify-review`, and `archify-tuning` skills are excluded from
manifest and catalog routing, including previously cached turn responses.

`reindex --db <state.sqlite3> --home <home> --workspace <workspace> --runtime copilot`
indexes workspace `.raven/skills`, Raven workspace skills (`~/.raven/workspace/skills`),
`~/.claude/skills`, `~/.codex/skills`, `~/.copilot/skills`, `~/.hermes/skills`,
and `~/.agents/skills` (the 7 approved default roots).
Repeat `--extra-dir <directory>` to explicitly approve additional roots. Pass the
same extra directories to `sync`; they are included in installed hook commands.
Sync also reindexes on apply. Reindex after adding, removing, or editing skills.

The FTS5 index and metadata update together in per-root transactions. Unreadable
roots retain their last snapshot. Hidden, archive, dependency, and cache
directories are skipped; links escaping an approved root are not indexed.
Scope filtering precedes exact-byte deduplication. Precedence is explicit roots,
workspace, Raven workspace, active harness, `.agents`, then other harnesses.
Different versions sharing an ID receive deterministic qualified IDs, usable
with `$qualified-root/skill-id`.

Hooks do not rebuild or migrate the catalog. Initialize an old or missing
database with `reindex` or `sync --apply` first. Catalog queries use read-only
SQLite connections. Residency, turn-cache, and telemetry writes use short
50 ms busy timeouts. Hook errors and contention fail open: exit zero, empty
stdout, no stderr. `skill_telemetry` records hook execution, route selections,
cache hits, and verified reads; it does not store prompts or tool output.

## Verified invocation

Only successful post-tool events record reads. Pre-tool hooks never do.
Native `Skill`, `skill`, `read_skill`, and Hermes `skill_view` calls also record
`verified_read` for installed Claude Code, Copilot, Codex, DSH, and Hermes hooks
when the returned directory or skill ID resolves unambiguously. A verified read proves loading,
not that the model followed the instructions; full-body injection alone is
not invocation evidence.
Structured file arguments and a conservative literal shell-read parser support
manuals and `references` files. Shell commands are never executed by the parser.
Paths must resolve within an approved skill directory; remote shares, ambiguous
commands, unknown variables, wildcards, substitutions, and link escapes do not
produce read evidence. Missing or failed tool results produce no evidence.
Exact verified-read replays within a turn are idempotent. Distinct host call
IDs record distinct reads; without a call ID, identical reads coalesce. The `decision` is
`read` for direct `SKILL.md` reads, `read_ref` for direct reference reads, and
`skill_tool` for native skill-tool calls. `ref_path` stores the relative path
(for example, `references/guide.md`). Different paths or delivery kinds remain
distinct. Run `reindex` or `sync --apply` before using updated hooks against an
existing database: initialization adds missing `ref_path` and `call_id` columns with empty defaults without
changing existing rows or the schema version. The post-tool observer does not migrate it.

OpenCode is not installed by `sync`. To enable verified reads, manually wire an
OpenCode plugin's `tool.execute.after` callback to invoke
`raven-skillpack hook opencode tool.execute.after --release <release> --db <db>`.
Send JSON on stdin containing `sessionID`, `turn_id`, `callID`, `cwd`, `tool`, and `args`
from the tool input, plus the callback's `output` object, including its `output`
text and `metadata`. Native skill metadata must provide `dir` or `directory`,
or the input skill ID must resolve unambiguously. The existing CLI handler
supports this payload; there is no OpenCode plugin installer.

Explicit turn IDs take precedence, including Hermes `extra.turn_id`. Otherwise,
IDs derive from session, normalized prompt, and a host timestamp or conversation
history length. Hosts providing neither use a 30-second retry bucket: identical
prompts without distinguishing metadata inside that bucket cannot be
distinguished from retries.

## Installation, trust, and deployment

`sync --release <release> --db <db> --home <home> --apply` preserves unowned hook
entries and records owned entries in `install_manifest.json` beside the database.
Changed files receive `.bak` backups and same-directory atomic replacements.
Unexpected edits to previously owned entries abort sync rather than repairing
them silently. Shared groups retain their matcher to avoid changing other hooks.
Hooks have explicit five-second timeouts.

Codex hooks remain pending unless `--trust-codex-hooks` is explicitly supplied.
This option patches only Raven-owned `trusted_hash` values with `toml_edit`;
unrelated trust entries, comments, and formatting remain intact. Trust hashes use
sorted compact UTF-8 JSON, the effective Windows command, the normalized event,
and Codex's default timeout of 600 seconds when omitted. Sync itself always emits
an explicit timeout of five seconds. It does not enable Codex's hooks feature
flag; that remains a user decision.

Hook commands use the stable `releases\current` directory. Its atomic
`release_pointer.json` identifies the immutable release; the CLI resolves it
without requiring Windows junction or symlink privileges. Existing junctions are
accepted when already targeting the requested release; changing an existing
junction requires explicit migration. Upgrading a release through this pointer
does not change Codex commands or trust hashes.

Hermes YAML is parsed only for validation, never serialized wholesale. The
preserving hooks-section patcher refuses aliases, merges, duplicate keys,
unsupported structures, and invalid YAML. It wires `pre_llm_call`,
`pre_tool_call`, `post_tool_call`, and `post_compaction`. Compaction is
observer-only: restoration is deferred to the next LLM call, including when
Hermes changes the live session ID.

`deploy-bin --source <built.exe> --dest <installed.exe>` stages and flushes the
new binary, renames the active binary aside, installs the replacement, and
restores the original on replacement failure. Old binaries still in use on
Windows may remain until a subsequent deployment can remove them.

`doctor --release <release> --targets <targets.json> --db <db> --home <home>`
also checks FTS5, catalog row count, Codex trust drift, Copilot camelCase events,
Hermes wiring, and the stable release pointer. These checks inspect configuration;
they do not prove a particular host version actually fires every registered
event, including Copilot `preCompact`.

## Verification

Run `cargo test` and `cargo build --release` from this directory. Tests use
temporary homes, databases, skill roots, and releases; they never install into
live harness directories. Windows tests exercise real junction escape rejection.
