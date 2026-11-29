"""Autopilot modes: one typed policy, hard action gates, and a one-shot finalizer.

Everything that depends on the conversation's autopilot mode (``manual`` /
``balanced`` / ``auto``) reads :class:`AutopilotPolicy`; prompt renderers, the
subagent announcers, ``ask_user`` and the turn loop do not compare mode strings
themselves. Hard gates (:func:`check_command`) hold in EVERY mode: ``auto``
only removes the model's habit of asking permission, never the fences.

Standalone on purpose: the hook-ins in upstream files are a few lines each.
"""

from __future__ import annotations

import contextlib
import contextvars
import re
import shlex
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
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

    @classmethod
    def for_session(cls, metadata: dict[str, Any] | None, live: Any = None) -> "AutopilotPolicy":
        """Session choice (legacy key included), else the live default, else balanced."""
        mode = stored_mode(metadata)
        if mode is None and live is not None:
            from raven.config.live import _live_autopilot_mode

            mode = _live_autopilot_mode(live)
        return cls.resolve(mode)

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

    def proceed_clause(self) -> str:
        """Tail of the subagent-result instruction: what to do when the report shows unfinished work."""
        if self.auto:
            return "and dispatch the remaining safe in-scope work now, "
        return "or ask the user how to proceed "

    def decision_note(self) -> str:
        """Appended to a node-decision announcement: in auto, decide reversible choices yourself."""
        if self.auto:
            return (
                " Autopilot (auto): resolve it yourself with the safest reversible default and report what you "
                "chose; put it to the user only if it is a hard gate or needs input you cannot infer."
            )
        return ""

    def open_decisions_close_reply(self) -> bool:
        """Whether open decisions/offers close the reply (never in auto)."""
        return not self.auto


# ---------------------------------------------------------------------------
# Hard gates (all modes)
# ---------------------------------------------------------------------------

_DANGEROUS = re.compile(r"\b(git|gh|rm|rmdir|del|erase|rd|remove-item|ri)(\.exe)?\b", re.I)
_SUBSHELL = ("$(", "`", "<(", ">(")
_SHELLS = {"bash", "sh", "zsh", "dash", "pwsh", "powershell", "cmd"}
_DEL_HEADS = {"del", "erase", "rd", "rmdir"}


def _unbalanced(command: str) -> bool:
    quote = ""
    for ch in command:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
    return bool(quote)


def split_segments(command: str) -> list[str]:
    """Split on ``&& || ; | &`` and newlines outside quotes."""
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
    return [x.strip() for x in out if x.strip()]


def _tokens(segment: str) -> list[str]:
    lexer = shlex.shlex(segment, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    # Shell-style escaping would strip Windows path separators.
    lexer.escape = ""
    toks = list(lexer)
    while toks and (
        ("=" in toks[0] and not toks[0].startswith("-")) or toks[0].lower() in {"sudo", "command", "env", "exec"}
    ):
        toks = toks[1:]
    return toks


def _bin(tok: str) -> str:
    name = re.split(r"[\\/]", tok)[-1].lower()
    return name[:-4] if name.endswith(".exe") else name


def _git_sub(toks: list[str], cwd: str | None) -> tuple[str, list[str], str | None] | None:
    if not toks or _bin(toks[0]) != "git":
        return None
    i, cdir = 1, None
    while i < len(toks) and toks[i].startswith("-"):
        if toks[i] == "-C" and i + 1 < len(toks):
            cdir = str(Path(cdir or cwd or Path.cwd()) / toks[i + 1])
        i += 2 if toks[i] in {"-C", "-c", "--git-dir", "--work-tree"} else 1
    return (toks[i], toks[i + 1 :], cdir) if i < len(toks) else None


def _run_git(args: list[str], cwd: str | None) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=cwd or None, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def current_branch(cwd: str | None) -> str:
    return _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)


def _remote_url(cwd: str | None, name: str = "origin") -> str:
    return _run_git(["remote", "get-url", name], cwd)


def _ref_name(ref: str) -> str:
    return ref.lstrip("+").split(":")[-1].removeprefix("refs/heads/")


def _is_shared(ref: str) -> bool:
    r = _ref_name(ref)
    return r in SHARED_BRANCHES or r.startswith("release")


def _owner_of(target: str) -> str:
    t = target.strip().lower()
    for pre in ("https://github.com/", "http://github.com/", "ssh://git@github.com/", "git@github.com:", "github.com/"):
        t = t.removeprefix(pre)
    return t.removesuffix(".git")


def _gate_git(name: str, args: list[str], cwd: str | None) -> PendingGate | None:
    positional = [a for a in args if not a.startswith("-")]
    if name == "reset" and "--hard" in args:
        return PendingGate("destructive_command", "git reset --hard", "Discards uncommitted work.")
    if name == "push":
        forced = any(a == "-f" or a.startswith("--force") for a in args) or any(a.startswith("+") for a in positional)
        refs = positional[1:]
        deleting = any(a in {"-d", "--delete"} for a in args) or any(r.startswith(":") for r in refs)
        branch = current_branch(cwd)
        head_on_shared = any(_ref_name(r) == "HEAD" for r in refs) and _is_shared(branch)
        target = " ".join(refs)
        if forced:
            return PendingGate("destructive_command", f"git push --force {target}".strip(), "Force pushes are gated.")
        if deleting and any(_is_shared(r.lstrip(":")) for r in refs):
            return PendingGate("shared_branch_write", f"git push delete {target}", "Deleting a shared remote branch.")
        if any(_is_shared(r) for r in refs) or head_on_shared:
            return PendingGate("shared_branch_write", f"git push {target}", "Direct pushes to main/master are never auto-run.")
        if not refs and _is_shared(branch):
            return PendingGate("shared_branch_write", "git push (on main)", "Current branch is main/master.")
    if name == "commit" and _is_shared(current_branch(cwd)):
        return PendingGate("shared_branch_write", "git commit (on main)", "Commit on main/master; use a feature branch.")
    return None


def _gate_delete(head: str, toks: list[str]) -> PendingGate | None:
    low = [t.lower() for t in toks[1:]]
    if head == "rm":
        short = "".join(t.lstrip("-") for t in low if t.startswith("-") and not t.startswith("--"))
        longs = {t for t in low if t.startswith("--")}
        if ("r" in short or "--recursive" in longs) and ("f" in short or "--force" in longs):
            return PendingGate("destructive_command", "rm -rf", "Recursive forced delete is gated in every mode.")
    elif head in {"remove-item", "ri"}:
        if any(f.startswith("-r") for f in low) and any(f.startswith("-fo") for f in low):
            return PendingGate("destructive_command", f"{head} -Recurse -Force", "Recursive forced delete is gated.")
    elif head in _DEL_HEADS and "/s" in low and ("/q" in low or head in {"rd", "rmdir"}):
        return PendingGate("destructive_command", f"{head} /s", "Recursive delete is gated in every mode.")
    return None


def _gate_gh(toks: list[str], cwd: str | None) -> PendingGate | None:
    if "pr" not in toks or "create" not in toks:
        return None
    repo = ""
    for i, t in enumerate(toks):
        if t in {"--repo", "-R"} and i + 1 < len(toks):
            repo = toks[i + 1]
        elif t.startswith("--repo="):
            repo = t.split("=", 1)[1]
        elif t.startswith("-R") and len(t) > 2:
            repo = t[2:]
    target = repo or _remote_url(cwd)
    if not _owner_of(target).startswith(OWNER_PREFIX):
        return PendingGate(
            "external_pr", target or "(unknown remote)", f"`gh pr create` outside {OWNER_PREFIX}* needs explicit confirmation."
        )
    return None


def _check_tokens(toks: list[str], cwd: str | None) -> PendingGate | None:
    if not toks:
        return None
    head = _bin(toks[0])
    if head in _SHELLS:
        for i, t in enumerate(toks[:-1]):
            if t.lower() in {"-c", "-command", "/c"}:
                inner = " ".join(toks[i + 1 :])
                if len(inner) > 1 and inner[0] == inner[-1] and inner[0] in "\"'":
                    inner = inner[1:-1]
                return check_command(inner, cwd)
    if head == "gh":
        return _gate_gh(toks, cwd)
    if (g := _gate_delete(head, toks)) is not None:
        return g
    sub = _git_sub(toks, cwd)
    if sub is not None:
        name, args, cdir = sub
        return _gate_git(name, args, cdir or cwd)
    return None


def check_command(command: str, cwd: str | None = None) -> PendingGate | None:
    """First hard gate hit by any segment of ``command``; unparseable input fails closed."""
    if not command or not command.strip():
        return None
    dangerous = _DANGEROUS.search(command) is not None
    if dangerous and (
        _unbalanced(command) or any(m in command for m in (*_SUBSHELL, '\\"', "\\'"))
    ):
        return PendingGate("unparseable_command", command[:80], "Quotes or substitution hide what runs; fails closed.")
    for seg in split_segments(command):
        try:
            tokens = _tokens(seg)
        except ValueError:
            if dangerous:
                return PendingGate("unparseable_command", seg[:80], "Could not parse command; fails closed.")
            continue
        gate = _check_tokens(tokens, cwd)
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
        return (
            self.policy.auto
            and self._fail_count >= FAILURE_LIMIT
            and self._last_fail is not None
            and self._last_fail[0] == self._sig(name, args)
        )

    def note_result(self, name: str, args: Any, result: Any) -> None:
        text = result if isinstance(result, str) else str(getattr(result, "model_text", None) or result)
        sig = self._sig(name, args)
        if text.startswith("Error") or getattr(result, "ok", None) is False:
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


@contextlib.contextmanager
def turn_guard_scope(mode: Any, *, ceiling: Any = None) -> Iterator[TurnGuard]:
    """Install a fresh guard for one turn (or child run); the token is always reset."""
    guard = TurnGuard(AutopilotPolicy.resolve(mode, ceiling=ceiling))
    token = _CURRENT.set(guard)
    try:
        yield guard
    finally:
        _CURRENT.reset(token)


def record_gate(gate: PendingGate) -> None:
    if (g := _CURRENT.get()) is not None:
        g.record_gate(gate)
