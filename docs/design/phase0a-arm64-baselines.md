# Phase 0a baselines and §8.1 audits (Windows ARM64)

Measured 2026-12-04 in worktree `C:\learn\raven.feat-skill-kernel-phase0a-characterization`
(branch `feat/skill-kernel-phase0a-characterization`, base `b653a2131`).

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 Enterprise 10.0.28000, ARM64-based PC |
| Python | 3.12.16 (`C:\learn\raven\.venv\Scripts\python.exe`), `platform.machine()` = `ARM64` |
| Home | fresh empty temp dir, so only the 4 builtin skills exist |

## Reproduce

```powershell
$w='C:\learn\raven.feat-skill-kernel-phase0a-characterization'
$env:PYTHONUTF8='1'; $env:PYTHONPATH="$w;$w\plugins-dist\everos-memory"
C:\learn\raven\.venv\Scripts\python.exe -c "import raven;print(raven.__file__)"   # must resolve inside $w
C:\learn\raven\.venv\Scripts\python.exe bench.py   # the snippet below, saved outside the repo
```

```python
import os, time, statistics as st, tempfile, pathlib, json
import raven.home
from raven.memory_engine import LocalSkillCatalog
from raven.agent.skills.router import build_session_snapshot, SkillRouter
from raven.agent.subagent.backends.raven_loop import build_subagent_prompt
from raven.agent.context import ContextBuilder
home = pathlib.Path(tempfile.mkdtemp()); work = home / "w"; work.mkdir()
os.environ["RAVEN_HOME"] = str(home); raven.home._current_config_path = None
t = time.perf_counter(); cat = LocalSkillCatalog(home, start_watcher=False); metas = cat.registry.list_all()
cold_ms = (time.perf_counter() - t) * 1000
t = time.perf_counter(); r = SkillRouter(build_session_snapshot(metas, session_key="s")); build_ms = (time.perf_counter() - t) * 1000
msgs = ["fix the failing pytest in tests/test_x.py", "write a pptx deck about sales", "/weather in Paris",
        "review my pull request", "summarize this pdf"]
lat = []
for i in range(60):
    t = time.perf_counter(); r.route(msgs[i % 5]); lat.append((time.perf_counter() - t) * 1000)
lat.sort()
menu = cat.build_skills_summary(only=metas)
sub = []
for _ in range(10):
    t = time.perf_counter(); p = build_subagent_prompt(home, work, frozenset({"read_skill"}), catalog=cat)
    sub.append((time.perf_counter() - t) * 1000)
sp = ContextBuilder(home, start_watcher=False).build_system_prompt()
print(json.dumps(dict(cold_ms=cold_ms, skills=len(metas), build_ms=build_ms, route_median=st.median(lat),
      route_p95=lat[56], menu_bytes=len(menu.encode()), sub_bytes=len(p.encode()), sub_median=st.median(sub),
      main_prompt_bytes=len(sp.encode()), main_prompt_tok=len(sp) // 4)))
```

## Results

| Metric | Value |
|---|---|
| Cold import of memory_engine + router + raven_loop | 9291.6 ms (one-off; likely includes Defender scan of site-packages) |
| Cold catalog discovery (`LocalSkillCatalog` + `list_all`) | 29.1 ms (58.6 ms initial cold), 4 skills |
| Snapshot + `SkillRouter` build | 1.4 ms (5.8 ms initial cold) |
| Warm `SkillRouter.route()` (n=60) | median 0.191 ms, p95 1.295 ms (initial run: median 0.143 ms, p95 4.567 ms) |
| Skills menu (`build_skills_summary`) | 2499 bytes, ~624 tokens (chars/4) |
| `build_subagent_prompt` | 985 bytes; median 43.5 ms (initial run: 80.0 ms, first call 66.1 ms), 10 runs |
| Main-loop startup system prompt (`ContextBuilder.build_system_prompt()`, isolated `RAVEN_HOME` empty home) | 9217 bytes, 9196 chars, ~2299 tokens (chars/4; includes 3 builtin `always` skills rendered under `# Active Skills`) |

Caveats: only 4 skills, so catalog and menu size will grow with a real home. The subagent-prompt time is dominated
by a throwaway `ContextBuilder` plus a fresh `LocalSkillCatalog` per call when no `catalog=` is passed (inferred from
the code, not profiled). The route p95 is a single slow outlier among 60 samples; the NFR-2 15 ms budget is not
threatened at this skill count.

## §8.1 audit 1: SG-P12 config hot-reload

Verdict: **no generic config hot-reload listener exists. Config is re-read on demand, not pushed.**

- `LiveConfig` (`raven/config/live.py:128`) re-reads the file bytes and compares content, not mtime
  (docstring at `live.py:135`). `skill_blocklist` (`live.py:816`) is read on every ask.
- `skill_forge_config` (`live.py:800`) re-reads `live.raw()` per call, but each consumer decides when to call it:
  - subagent prompt: `raven/agent/subagent/backends/raven_loop.py:228` (per prompt build, live).
  - DAG catalog: `raven/agent/subagent/dag_tool.py:1685` (per catalog build).
  - main loop: `raven/agent/loop/main.py:345-353` builds `ContextBuilder` once at startup with
    `skill_forge_config=` captured; only the blocklist reader (`main.py:353`, `:480`) is live.
- Declared timing lives in `raven/config/self_surface.py` (`Effect`, line 54; note the path is `raven/config/`, not
  `raven/agent/`): `skillForge.blocklist` NEXT_TURN (`:631`); `skillForge.router.hub.enabled` IMMEDIATE (`:648`);
  `skillForge.enabled` RELOAD (`:639`); `skillForge.alwaysMax` RELOAD (`:641`); `skillForge.autoInstall` RELOAD (`:658`);
  `context.pinnedSkillIds` RELOAD (`:670`). I did not trace what RELOAD triggers; no file watcher for config was found.
- A grep for a config-change listener or subscriber found none. The "hot-reload" hits are unrelated
  (`raven/a2a/gate.py:70`; `raven/rpc/methods/_stubs.py:28-30`, where `skills.reload` is a stub).
- Consequence for V2: do not mark startup-captured keys (`enabled`, `alwaysMax`, `autoInstall`, the typed block the main
  `ContextBuilder` holds) hot-reloadable without an explicit reload hook. Only keys read through `LiveConfig`
  per ask (blocklist) are per-turn.

## §8.1 audit 2: Hub / EverOS `[BEGIN UNTRUSTED]` wrapping

Verdict: **Hub, local and EverOS-held bodies are all fenced by the generic tool-result wrapper in the main and subagent
loops. `skill_hub.py` does not wrap itself, and there is a gap to close in Phase 0c.**

- `raven/agent/tools/skill_hub.py` contains no `wrap_untrusted` call. `ReadSkillTool` (`:174`) fetches a Hub body via
  `self._client.get(native)` (`:310`), applies `refusal_for_read` (`:318`); the comment at `:313` says it "returns the
  body as untrusted data". It returns plain text.
- The fence is applied by the caller, unconditionally: `raven/agent/context/builder.py:225-233` calls
  `wrap_untrusted(result, source=tool_name)` (block form at `:229`) for every tool result; implemented in
  `raven/security/trust.py:23-43` (`[BEGIN UNTRUSTED {source} #nonce ...]`). `agent_output=True` does NOT skip the
  fence (`builder.py:214-215`: "The untrusted fence applies to it just as it does to local tool results"). It only skips
  secret scrubbing (`scrub_held_secrets` / `scrub_tool_blocks`, `builder.py:225-227`; `scrub_tool_output` in the subagent
  loop).
- Subagent loop: `raven/agent/subagent/backends/raven_loop.py:997-1002` wraps every tool result in `wrap_untrusted`,
  with `scrub_tool_output` skipped only when `result.agent_output` is true.
- EverOS / held-source path: for a `source` other than `hub`, `ReadSkillTool` first tries disk, then falls to
  `_read_held` (`skill_hub.py:282-298` dispatch, `:362-368` body). It returns `f"## {hit.name}\n\n{hit.content}"`,
  after the blocklist check, as a plain tool-result string. It is then fenced by `builder.py:233` (main loop) or
  `raven_loop.py:997` (subagent loop). So EverOS-held skill bodies are covered by the same caller-side fence.
- Gaps for Phase 0c: (a) the protection depends on the caller. Any V2 path that puts skill bodies somewhere other than a
  tool result (a preload into the system or user message, or `dag_skills` `quote_bodies=True`, `_quoted` in
  `raven/agent/subagent/dag_skills.py`) is NOT fenced. (b) the EverOS path above is fenced only because it is returned as a tool result.

## Pre-Existing Windows ARM64 Test Environment Notes

- Run pytest with `-o addopts=""`. The repo's default `addopts` passes `-n` (pytest-xdist), which is not installed in
  `C:\learn\raven\.venv`, so a plain `pytest` exits with "unrecognized arguments: -n".
- Set `PYTHONUTF8=1` (`tests/conftest.py:30` refuses to start otherwise) and
  `PYTHONPATH=<worktree>;<worktree>\plugins-dist\everos-memory`, or every test errors with
  `ModuleNotFoundError: No module named 'raven_everos'`. Under Git Bash the `;` path did not take effect; use PowerShell.
- Pre-existing, not caused by Phase 0a: `tests/test_skill_router_and_lifecycle.py::test_scale_and_warm_latency_p95_under_10ms`
  was observed on this ARM64 machine at 15.48 ms (100 skills) and 23.69 ms (220 skills) against its 10 ms threshold
  (figures from the Phase 0a test report; I did not re-run it). Phase 3 should treat these as the honest router baseline,
  not as a regression.
