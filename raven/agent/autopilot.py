"""Autopilot modes: one typed policy, hard action gates, and a one-shot finalizer.

Everything that depends on the conversation's autopilot mode (``manual`` /
``balanced`` / ``auto``) reads :class:`AutopilotPolicy`; prompt renderers, the
subagent announcers, ``ask_user`` and the turn loop do not compare mode strings
themselves. Hard gates (:func:`check_command`) hold in EVERY mode: ``auto``
only removes the model's habit of asking permission, never the fences.

Standalone on purpose: the hook-ins in upstream files are a few lines each.
"""

from __future__ import annotations

import contextvars
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Any, Literal

AUTOPILOT_MODES = ("manual", "balanced", "auto")
DEFAULT_MODE = "balanced"
OWNER_PREFIX = "nareshh74/"
SHARED_BRANCHES = ("main", "master", "develop", "release")

GateReason = Literal["hard_gate", "missing_required_input", "operational_blocker"]
GATE_REASONS: tuple[str, ...] = ("hard_gate", "missing_required_input", "operational_blocker")

AUTO_ASK_PREEMPT = (
    "Autopilot (`auto`) is active: pick the safest reversible default and execute now. "
    "This question was not sent to the user."
)
AUTO_CONTINUE_DIRECTIVE = (
    "Autopilot (`auto`) is active and no hard gate is pending. Do not ask for permission: "
    "pick the safest reversible default, execute the remaining in-scope work and verification now, "
    "then close declaratively with what was done and verified."
)
CIRCUIT_BREAKER_MESSAGE = (
    "Autopilot circuit breaker: this exact call failed twice in a row with the same error. "
    "Stop retrying it. Change approach, or report the blocker (what failed, and the target) and end the turn."
)
_PERMISSION_TAIL = re.compile(
    r"(want me to|would you like me to|should i (?:proceed|go ahead|apply|continue)|shall i (?:apply|proceed|go ahead)"
    r"|run the script\?|let me know if you(?:'d| would) like me to)",
    re.I,
)
TAIL_CHARS = 300
FAILURE_LIMIT = 2


def normalize_mode(value: Any) -> str | None:
    if isinstance(value, str) and value.strip().lower() in AUTOPILOT_MODES:
        return value.strip().lower()
    return None


def stored_mode(metadata: dict[str, Any] | None) -> str | None:
    """Session choice, reading the legacy ``autonomy_mode`` key silently."""
    meta = metadata or {}
    return normalize_mode(meta.get("autopilot_mode")) or normalize_mode(meta.get("autonomy_mode"))


@dataclass(frozen=True)
class PendingGate:
    reason: str
    target: str
    evidence: str

    def block_text(self) -> str:
        return (
            f"BLOCKED (hard gate): {self.reason} | {self.target}. {self.evidence} "
            "Nothing was run. Ask the user with ask_user(gate_reason='hard_gate') or choose a safe alternative."
        )


@dataclass(frozen=True)
class AutopilotPolicy:
    """Single source of truth for ask-vs-act, resolved once per turn."""

    mode: str = DEFAULT_MODE
    ceiling: str | None = None  # parent's mode when snapshotted into a subagent

    @classmethod
    def resolve(cls, mode: Any = None, *, ceiling: Any = None) -> "AutopilotPolicy":
        m = normalize_mode(mode) or DEFAULT_MODE
        c = normalize_mode(ceiling)
        if c is not None and AUTOPILOT_MODES.index(m) > AUTOPILOT_MODES.index(c):
            m = c  # a child never exceeds its parent
        return cls(mode=m, ceiling=c)

    @property
    def auto(self) -> bool:
        return self.mode == "auto"

    def for_subagent(self) -> "AutopilotPolicy":
        """Snapshot handed to a child at spawn/dispatch; the parent is its ceiling."""
        return AutopilotPolicy(mode=self.mode, ceiling=self.mode)

    def ask_user_note(self) -> str:
        if self.auto:
            return (
                " Autopilot (auto) is active: use this ONLY for a hard gate (irreversible/external action, "
                "spending, shared-branch writes), missing required input you cannot infer, or an operational "
                "blocker. Otherwise pick the safest reversible default and act."
            )
        return ""

    def subagent_rule(self) -> str:
        if self.auto:
            return (
                "Autopilot (auto): do not call ask_user. If you hit a hard gate or missing required input, "
                "stop and end your report with `BLOCKED: <reason> | <target>`."
            )
        return ""


# ---------------------------------------------------------------------------
# Hard gates (all modes)
# ---------------------------------------------------------------------------

_SPLIT_OPS = ("&&", "||", ";", "|", "\n", "&")


def split_segments(command: str) -> list[str]:
    """Split on ``&& || ; | &`` and newlines outside quotes; recurse into ``-c`` strings elsewhere."""
    out: list[str] = []
    buf: list[str] = []
    quote = ""
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch in "&|;\n":
            if i + 1 < len(command) and command[i + 1] == ch and ch in "&|":
                i += 1
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    out.append("".join(buf))
    return [s.strip() for s in out if s.strip()]


def _tokens(segment: str) -> list[str]:
    try:
        toks = shlex.split(segment, posix=True)
    except ValueError:
        toks = segment.split()
    while toks and (("=" in toks[0] and not toks[0].startswith("-")) or toks[0] in {"sudo", "command", "env", "exec"}):
        toks = toks[1:]
    return toks


def _git_sub(toks: list[str]) -> tuple[str, list[str]] | None:
    if not toks or toks[0].lower() not in {"git", "git.exe"}:
        return None
    i = 1
    while i < len(toks) and toks[i].startswith("-"):
        i += 2 if toks[i] in {"-C", "-c", "--git-dir", "--work-tree"} else 1
    return (toks[i], toks[i + 1 :]) if i < len(toks) else None


def current_branch(cwd: str | None) -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd or None, capture_output=True, text=True, timeout=5
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _remote_url(cwd: str | None, name: str = "origin") -> str:
    try:
        r = subprocess.run(
            ["git", "remote", "get-url", name], cwd=cwd or None, capture_output=True, text=True, timeout=5
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _is_shared(ref: str) -> bool:
    ref = ref.split(":")[-1].removeprefix("refs/heads/").lstrip("+")
    return ref in SHARED_BRANCHES or ref.startswith("release")


def _check_tokens(toks: list[str], cwd: str | None) -> PendingGate | None:
    if not toks:
        return None
    head = toks[0].lower()
    # Shells wrapping a script: scan what they run.
    if head in {"bash", "sh", "zsh", "pwsh", "powershell", "cmd", "cmd.exe", "powershell.exe", "pwsh.exe"}:
        for flag in ("-c", "-command", "/c", "-Command"):
            if flag in toks[:-1]:
                inner = toks[toks.index(flag) + 1]
                return check_command(inner, cwd)
    if head in {"rm", "rmdir"}:
        flags = "".join(t.lstrip("-").lower() for t in toks[1:] if t.startswith("-") and not t.startswith("--"))
        longs = {t for t in toks[1:] if t.startswith("--")}
        if head == "rm" and (("r" in flags and "f" in flags) or {"--recursive", "--force"} <= longs):
            return PendingGate("destructive_command", "rm -rf", "Recursive forced delete is gated in every mode.")
    sub = _git_sub(toks)
    if sub is not None:
        name, args = sub
        positional = [a for a in args if not a.startswith("-")]
        if name == "reset" and "--hard" in args:
            return PendingGate("destructive_command", "git reset --hard", "Discards uncommitted work.")
        if name == "push":
            forced = any(a in {"-f", "--force", "--force-with-lease"} or a.startswith("--force") for a in args) or any(
                a.startswith("+") for a in positional
            )
            refs = positional[1:]
            if any(_is_shared(r) for r in refs) or (forced and not refs):
                verb = "force-push" if forced else "push"
                return PendingGate("shared_branch_write", f"git {verb} {' '.join(refs) or '(current)'}",
                                   "Direct pushes to main/master/shared branches are never auto-run.")
            if not refs and current_branch(cwd) in SHARED_BRANCHES:
                return PendingGate("shared_branch_write", "git push (on main)", "Current branch is main/master.")
        if name == "commit" and current_branch(cwd) in SHARED_BRANCHES:
            return PendingGate("shared_branch_write", "git commit (on main)", "Commit on main/master; use a feature branch.")
    if head == "gh" and toks[1:3] == ["pr", "create"]:
        repo = ""
        for i, t in enumerate(toks):
            if t in {"--repo", "-R"} and i + 1 < len(toks):
                repo = toks[i + 1]
            elif t.startswith("--repo="):
                repo = t.split("=", 1)[1]
        target = repo or _remote_url(cwd)
        bare = target.replace("https://github.com/", "").replace("git@github.com:", "")
        if not bare.startswith(OWNER_PREFIX):
            return PendingGate(
                "external_pr", target or "(unknown remote)", f"`gh pr create` outside {OWNER_PREFIX}* needs explicit confirmation."
            )
    return None


def check_command(command: str, cwd: str | None = None) -> PendingGate | None:
    """First hard gate hit by any segment of ``command``; compound commands fail closed."""
    if not command or not command.strip():
        return None
    for seg in split_segments(command):
        gate = _check_tokens(_tokens(seg), cwd)
        if gate is not None:
            return gate
    return None


# ---------------------------------------------------------------------------
# Per-turn state: gate record, shared correction budget, circuit breaker
# ---------------------------------------------------------------------------


@dataclass
class TurnGuard:
    policy: AutopilotPolicy
    pending_gate: PendingGate | None = None
    correction_budget: int = 1
    _last_fail: tuple[str, str] | None = None
    _fail_count: int = 0
    gates: list[PendingGate] = field(default_factory=list)

    def record_gate(self, gate: PendingGate) -> None:
        self.pending_gate = gate
        self.gates.append(gate)

    def take_correction(self) -> bool:
        if self.correction_budget > 0:
            self.correction_budget -= 1
            return True
        return False

    def preempt_ask(self) -> str:
        """Synthetic tool result for a non-gate ``ask_user`` in auto mode, else ``""``."""
        if self.policy.auto and self.pending_gate is None and self.take_correction():
            return AUTO_ASK_PREEMPT
        return ""

    def tail_bounce(self, text: str) -> str:
        """Continuation directive when a final reply ends seeking permission, else ``""``."""
        if self.policy.auto and self.pending_gate is None and has_permission_tail(text) and self.take_correction():
            return AUTO_CONTINUE_DIRECTIVE
        return ""

    @staticmethod
    def _sig(name: str, args: Any) -> str:
        return f"{name}:{sorted(args.items()) if isinstance(args, dict) else args!r}"

    def tripped(self, name: str, args: Any) -> bool:
        return self.policy.auto and self._fail_count >= FAILURE_LIMIT and (
            self._last_fail is not None and self._last_fail[0] == self._sig(name, args)
        )

    def note_result(self, name: str, args: Any, result: Any) -> None:
        text = result if isinstance(result, str) else str(getattr(result, "model_text", "") or "")
        sig = self._sig(name, args)
        if text.startswith("Error"):
            err = text[:200]
            if self._last_fail == (sig, err):
                self._fail_count += 1
            else:
                self._last_fail, self._fail_count = (sig, err), 1
        else:
            self._last_fail, self._fail_count = None, 0


def has_permission_tail(text: str | None) -> bool:
    return bool(text) and bool(_PERMISSION_TAIL.search(text[-TAIL_CHARS:]))


_CURRENT: contextvars.ContextVar[TurnGuard | None] = contextvars.ContextVar("autopilot_turn_guard", default=None)


def current_guard() -> TurnGuard | None:
    return _CURRENT.get()


def begin_turn(mode: Any) -> TurnGuard:
    guard = TurnGuard(AutopilotPolicy.resolve(mode))
    _CURRENT.set(guard)
    return guard


def record_gate(gate: PendingGate) -> None:
    if (g := _CURRENT.get()) is not None:
        g.record_gate(gate)
