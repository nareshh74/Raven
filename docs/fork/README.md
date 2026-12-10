# Raven Fork Architecture Docs

Living as-built architecture and invariant contracts for the `nareshh74/Raven` fork. Upstream-owned docs (`docs/*.md`, `docs/specs/`, `docs/plans/`, `docs-site/`) stay untouched so `upstream/main` merges stay conflict-free. Historical HLD drafts live in `docs/design/`.

## Document Index

| Document | Scope |
|---|---|
| [`CORE-INVARIANTS.md`](CORE-INVARIANTS.md) | Cross-cutting runtime invariants (`INV-*`), enforcing paths, and verification gates. |
| [`multi-instance.md`](multi-instance.md) | Phase 1 & 2 multi-instance isolation, leases, tick ledger, drain/promote lifecycle, `raven-ctl`, `raven-proxy`, `raven-shim`, TUI relay, OAuth isolation. |
| [`skill-kernel.md`](skill-kernel.md) | Skill Kernel V2 (`skillForge.engine`), thin core seams, `raven-skill-kernel`, hybrid BM25F router, `skill_gates.py`, Activation Ledger / compaction survival, unified `/skill` ingress, `raven-skillpack`. |
| [`routing-and-subagents.md`](routing-and-subagents.md) | Decision model wire registry, specialist assignment, 2-stage coding pool balancer, ACP prompt lease / CWD isolation / cancel retirement / handover, external harness presets. |
| [`autopilot-and-plugins.md`](autopilot-and-plugins.md) | Autopilot policy (`manual`/`balanced`/`auto`), hard gates, one-shot finalizer, turn snapshot, fork-bundled plugins (`token-optimizer`, `obsidian-wiki`, `everos-tools`), custom media/Firecrawl/code-flow extensions. |
| [`session-and-webui.md`](session-and-webui.md) | Session tail cache, RPC `<2s` p99.999 load path, WebUI eager earlier-message prefetch and 1,000-row LRU eviction. |

## HLD Docs-First Compatibility Check

Every new HLD checks compatibility against **`docs/fork/CORE-INVARIANTS.md`** plus each affected **`docs/fork/<subsystem>.md`**—never by auditing historical PR lists or commit logs.

Include a short compatibility table in every HLD:

| Invariant / Contract | Status (`preserved` / `extended` / `superseded`) | Notes / Verification |
|---|---|---|
| `INV-LOOP-01` | `preserved` | New RPC scan offloaded via `asyncio.to_thread(...)`. |
| `INV-WIN-01` | `preserved` | Subprocess spawn uses `windows_no_window_kwargs()`. |

Rules for that check:

1. **Read `CORE-INVARIANTS.md` first.** Flag every invariant whose plane the design touches.
2. **Read affected subsystem doc(s).** Confirm boundary contracts, config keys, and state ownership match current code.
3. **Justify any `superseded` row.** State the migration path, rollback safety, and replacement verification test.
4. **Never rely on stale HLD drafts.** Treat `docs/design/` as historical design archive; live contracts live here in `docs/fork/`.

## When to Update `docs/fork/`

Update `docs/fork/` in the same PR **only when** a change:

- adds, changes, or retires a cross-cutting invariant (`CORE-INVARIANTS.md`);
- alters a subsystem boundary, wire/RPC contract, config schema key, or state layout;
- adds or removes a fork-bundled plugin, Rust crate under `tools/`, or external harness contract.

Do **not** turn `docs/fork/` into a per-PR changelog. Routine bug fixes that preserve existing invariants require no doc edits.
