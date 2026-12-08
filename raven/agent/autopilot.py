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

from raven.utils.processes import windows_no_window_kwargs

AUTOPILOT_MODES = ("manual", "balanced", "auto")
DEFAULT_MODE = "balanced"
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
AUTO_ASK_LIMIT_MESSAGE = (
    "Autopilot (`auto`) is active and repeated non-gate ask_user calls were suppressed. "
    "Stop calling ask_user for routine confirmation: execute the safest reversible default now, "
    "or report a real blocker (`hard_gate`, `missing_required_input`, or `operational_blocker`) and end the turn."
)
_CLOSING_PROMPT = re.compile(
    r"(?:"
    r"want me to\b"
    r"|would you like(?:\s+me)?\s+to\b"
    r"|should i\s+(?:proceed|go ahead|apply|continue|commit|push|merge|run|fix|make|open|create|update|ship)\b"
    r"|shall i\s+(?:apply|proceed|go ahead|continue|commit|push|merge|run|fix|make|open|create|update|ship)\b"
    r"|run the script\?"
    r"|let me know(?:\s+if\s+you(?:'d| would)\s+like(?:\s+me)?\s+to|\s+how\s+you(?:'d| would)\s+like(?:\s+me)?\s+to|\s+which\s+(?:option|approach|one|direction)\b)"
    r"|how would you like(?:\s+me)?\s+to\s+proceed\??"
    r"|which\s+(?:option|approach|path|one)\s+(?:would you like|do you prefer|should i)\b"
    r"|just\s+say\s+\S+(?:\s+\S+){0,3}\s+when\s+(?:you(?:'re| are)\s+)?ready\b"
    r"|confirm\s+(?:if|whether)\s+you(?:'d| would)\s+like\b"
    r")",
    re.I,
)
_OPTION_ID = r"\b(?:\d+|[a-z])\b"
_NUMBERED_OPTION_LINE = re.compile(
    rf"^\s*(?:({_OPTION_ID})[.)]\s+|[-*]\s+(?:Option\s+({_OPTION_ID})\s*:\s+|\[({_OPTION_ID})\]\s+))\S",
    re.I,
)
_BULLET_OPTION_LINE = re.compile(r"^\s*[-*][ \t]+\S")
_OPTION_PROMPT_CUE = re.compile(
    r"(?:"
    r"how would you like(?:\s+me)?\s+to\s+proceed"
    r"|which\s+(?:option|approach|path|one|direction)"
    r"|let me know\s+(?:which|how|if)"
    r"|pick\s+(?:an\s+option|one)"
    r"|choose\s+(?:an\s+option|one|how)"
    r"|your\s+preference"
    r"|want me to"
    r"|would you like"
    r"|should i\s+(?:proceed|go ahead|apply|continue|do)"
    r"|shall i\s+(?:proceed|go ahead|apply|continue|do)"
    r")",
    re.I,
)
_REPLY_WITH = r"(?:[-*][ \t]*)?(?P<verb>(?:please[ \t]+)?reply)[ \t]+with\b"
_REPLY_WITH_LINE = re.compile(_REPLY_WITH, re.I)
_REPLY_WITH_SENTENCE = re.compile(rf"[.!?]\s+{_REPLY_WITH}", re.I)
_MENU_REPLY_KIND = r"(?:(?:an?|the)[ \t]+)?(?:option|number|choice)\b"
_MENU_REPLY_TARGET = re.compile(
    rf"[ \t]+(?={_MENU_REPLY_KIND}|{_OPTION_ID})(?:{_MENU_REPLY_KIND}[ \t]*)?"
    rf"(?P<choices>{_OPTION_ID}(?:[ \t]*(?:[,/]|,?[ \t]*\bor\b)[ \t]*{_OPTION_ID})*)?",
    re.I,
)
_USER_CHOICE_TARGET = re.compile(
    r"[ \t]+(?:QUOTED_TOKEN\b"
    r"|(?:(?:an?|the|your)[ \t]+)?(?:option|choice|preference|number|yes|no|confirm)\b"
    r"|[^\s.,!?/]+[ \t]*(?:/[ \t]*|[ \t]+or[ \t]+)[^\s.,!?/]+)",
    re.I,
)
_HOLD_TRAILER = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:(?:skipped|deferred|held|not\s+(?:run|done|applied|committed|pushed|merged|shipped)|paused)(?:\*\*)?\s*:\s*|left(?:\*\*)?\s+)"
    r".*\b(?:pending\s+(?:your\s+)?(?:review|approval|confirmation|merge|go-ahead|sign-?off)|awaiting\s+(?:your\s+)?(?:review|approval|confirmation|merge|go-ahead|sign-?off)|waiting\s+(?:for|on)\s+(?:your\s+)?(?:review|approval|confirmation|merge|go-ahead|sign-?off))",
    re.I,
)
_QUOTED_LINE = re.compile(r"^\s*>")
_QUOTE_START = r"(?=\s*\S)(?![ \t]*[.!?,;:)\]}]+(?:\s|$))"
_INLINE_QUOTED = re.compile(
    r'"[^"\r\n]*"'
    r"|\u201c[^\u201c\u201d\r\n]*\u201d"
    r"|`[^`\n]{1,200}`"
    r"|(?<![A-Za-z0-9_])'(?:[^'\r\n]|(?<=[A-Za-z0-9_])'(?=[A-Za-z0-9_]))*'(?![A-Za-z0-9_])"
    r"|\u2018(?:[^\u2018\u2019\r\n]|(?<=[A-Za-z0-9_])\u2019(?=[A-Za-z0-9_]))*\u2019"
)
_MULTILINE_QUOTED = re.compile(
    rf'(?<![A-Za-z0-9_])"{_QUOTE_START}[^"]*"(?![A-Za-z0-9_])'
    rf"|(?<![A-Za-z0-9_])\u201c{_QUOTE_START}[^\u201c\u201d]*\u201d(?![A-Za-z0-9_])"
    rf"|(?<![A-Za-z0-9_])'{_QUOTE_START}(?:[^']|(?<=[A-Za-z0-9_])'(?=[A-Za-z0-9_]))+'(?![A-Za-z0-9_])"
    rf"|(?<![A-Za-z0-9_])\u2018{_QUOTE_START}(?:[^\u2018\u2019]|(?<=[A-Za-z0-9_])\u2019(?=[A-Za-z0-9_]))+\u2019(?![A-Za-z0-9_])"
)
_SAY_WHEN_READY = re.compile(
    r"(?:^|[.!?]\s+)(?:[-*]\s*)?(?:just\s+say\b|say\s+QUOTED_TOKEN\b).{0,40}\bwhen\s+(?:you(?:'re| are)\s+)?ready\b",
    re.I,
)
TAIL_CHARS = 500
ASK_PREEMPT_BUDGET = 2
ASK_LIMIT_STOP = 2
TAIL_BOUNCE_BUDGET = 1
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

_DANGEROUS = re.compile(r"\b(git|rm|rmdir|del|erase|rd|remove-item|ri)(\.exe)?\b", re.I)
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
        r = subprocess.run(
            ["git", *args], cwd=cwd or None, capture_output=True, text=True, timeout=5, **windows_no_window_kwargs()
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def current_branch(cwd: str | None) -> str:
    return _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)


def _ref_name(ref: str) -> str:
    return ref.lstrip("+").split(":")[-1].removeprefix("refs/heads/")


def _is_shared(ref: str) -> bool:
    r = _ref_name(ref)
    return r in SHARED_BRANCHES or r.startswith("release")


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


def _normalize_gate_reason(value: Any) -> str | None:
    if isinstance(value, str) and (cleaned := value.strip().lower()) in GATE_REASONS:
        return cleaned
    return None


_UNANSWERED_ASK_MARKER = "(user did not answer;"


@dataclass
class TurnGuard:
    policy: AutopilotPolicy
    pending_gate: PendingGate | None = None
    ask_preempt_budget: int = ASK_PREEMPT_BUDGET
    ask_limit_hits: int = 0
    tail_bounce_budget: int = TAIL_BOUNCE_BUDGET
    _last_fail: tuple[str, str] | None = None
    _fail_count: int = 0
    gates: list[PendingGate] = field(default_factory=list)
    user_gate_reason: str | None = None

    def record_gate(self, gate: PendingGate) -> None:
        self.pending_gate = gate
        self.gates.append(gate)

    def clear_gate(self) -> None:
        self.pending_gate = None

    def clear_user_gate(self) -> None:
        self.user_gate_reason = None

    def has_active_gate(self) -> bool:
        return self.pending_gate is not None or self.user_gate_reason is not None

    def preempt_ask(self, *, gate_reason: Any = None, blocked_target: Any = None) -> str:
        """Synthetic tool result for routine ``ask_user`` in auto mode, else ``""``.

        Genuine blockers (an active runtime hard gate, ``missing_required_input``,
        ``operational_blocker``, or ``hard_gate`` with an explicit ``blocked_target``)
        are never suppressed. Routine calls are suppressed with ``AUTO_ASK_PREEMPT``
        up to ``ask_preempt_budget`` times, and any further routine call returns
        ``AUTO_ASK_LIMIT_MESSAGE`` without sending the question to the user.
        """
        if not self.policy.auto:
            return ""
        reason = _normalize_gate_reason(gate_reason)
        if self.pending_gate is not None:
            self.user_gate_reason = reason or "hard_gate"
            return ""
        if reason in ("missing_required_input", "operational_blocker"):
            self.user_gate_reason = reason
            return ""
        if reason == "hard_gate" and isinstance(blocked_target, str) and blocked_target.strip():
            self.user_gate_reason = "hard_gate"
            return ""
        if self.ask_preempt_budget > 0:
            self.ask_preempt_budget -= 1
            return AUTO_ASK_PREEMPT
        self.ask_limit_hits += 1
        return AUTO_ASK_LIMIT_MESSAGE

    def ask_preempt_exhausted(self) -> bool:
        return self.policy.auto and self.ask_limit_hits >= ASK_LIMIT_STOP

    def is_ask_preemption(self, message: str) -> bool:
        return message in (AUTO_ASK_PREEMPT, AUTO_ASK_LIMIT_MESSAGE)

    def tail_bounce(self, text: str) -> str:
        """Continuation directive when a final reply ends seeking permission, else ``""``."""
        if (
            self.policy.auto
            and not self.has_active_gate()
            and self.tail_bounce_budget > 0
            and has_permission_tail(text)
        ):
            self.tail_bounce_budget -= 1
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
            if name == "ask_user":
                if _UNANSWERED_ASK_MARKER not in text:
                    self.pending_gate = None
                    self.user_gate_reason = None
            elif not text.startswith("BLOCKED (hard gate)"):
                self.pending_gate = None


def _strip_quoted_and_fenced(text: str) -> list[str]:
    """Mask quotes and fences before slicing the tail, preserving line boundaries."""
    trimmed = text.rstrip()
    chunks: list[str] = []
    fence: tuple[str, int] | None = None
    for chunk in trimmed.splitlines(keepends=True):
        stripped = chunk.strip()
        hidden = fence is not None or _QUOTED_LINE.match(chunk) is not None
        if stripped.startswith("```") or stripped.startswith("~~~"):
            hidden = True
            ch = stripped[0]
            count = len(stripped) - len(stripped.lstrip(ch))
            rest = stripped[count:].strip()
            if fence is None:
                fence = (ch, count)
            elif ch == fence[0] and count >= fence[1] and not rest:
                fence = None
        chunks.append(re.sub(r"[^\r\n]", " ", chunk) if hidden else chunk)

    def mask_quote(match: re.Match[str]) -> str:
        return "QUOTED_TOKEN" + "".join(re.findall(r"\r?\n", match[0]))

    visible = _INLINE_QUOTED.sub(mask_quote, "".join(chunks))
    visible = _MULTILINE_QUOTED.sub(mask_quote, visible)
    return [line.strip() for line in visible[-TAIL_CHARS:].splitlines()]


def has_permission_tail(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    visible_lines = _strip_quoted_and_fenced(text)
    line_numbers = [index for index, line in enumerate(visible_lines) if line]
    lines = [visible_lines[index] for index in line_numbers]
    if not lines:
        return False
    closing = lines[-5:]
    # 1. Explicit self-imposed hold/skip trailers at the end ("Skipped: pending review/merge").
    if any(_HOLD_TRAILER.match(line) for line in closing):
        return True
    # 2. Direct closing permission/proceed prompts near the end of the reply.
    closing_block = "\n".join(closing[-3:])
    if _CLOSING_PROMPT.search(closing_block):
        return True
    if _SAY_WHEN_READY.search(closing_block):
        return True
    # 3. Numbered / lettered option menus paired with a decision cue in the closing lines.
    has_options = sum(
        _NUMBERED_OPTION_LINE.match(line) is not None or _BULLET_OPTION_LINE.match(line) is not None
        for line in closing
    ) >= 2
    for position in range(max(0, len(lines) - (7 if has_options else 3)), len(lines)):
        index = line_numbers[position]
        line = visible_lines[index]
        previous = visible_lines[index - 1] if index else ""
        previous_visible = lines[position - 1] if position else ""
        option_ids: set[str] = set()
        plain_bullets = 0
        for earlier in visible_lines[:index]:
            if option := _NUMBERED_OPTION_LINE.match(earlier):
                option_ids.add(next(label for label in option.groups() if label).lower())
            elif _BULLET_OPTION_LINE.match(earlier) and not _REPLY_WITH_LINE.match(earlier):
                plain_bullets += 1
        if plain_bullets >= 2:
            option_ids.update(str(number) for number in range(1, plain_bullets + 1))
        replies = [(reply, True) for reply in _REPLY_WITH_SENTENCE.finditer(line)]
        if reply := _REPLY_WITH_LINE.match(line):
            boundary = (
                (index == 0 and len(text.rstrip()) <= TAIL_CHARS)
                or (index > 0 and (not previous or previous.endswith((".", "!", "?"))))
                or (
                    reply["verb"][0].isupper()
                    and (
                        _NUMBERED_OPTION_LINE.match(previous_visible)
                        or _BULLET_OPTION_LINE.match(previous_visible)
                        or previous.endswith(":")
                    )
                )
            )
            replies.append((reply, bool(boundary)))
        for reply, boundary in replies:
            if not boundary:
                continue
            target = _MENU_REPLY_TARGET.match(line, reply.end())
            choices = re.findall(_OPTION_ID, target["choices"].lower()) if target and target["choices"] else []
            if choices and option_ids and not option_ids.issuperset(choices):
                continue
            if _USER_CHOICE_TARGET.match(line, reply.end()) or (choices and option_ids.issuperset(choices)):
                return True
    if has_options:
        cue_text = "\n".join(line for line in lines[-7:] if not _REPLY_WITH_LINE.match(line))
        last_line = lines[-1]
        if _OPTION_PROMPT_CUE.search(cue_text) or (last_line.endswith("?") and not _REPLY_WITH_LINE.match(last_line)):
            return True
    return False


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
