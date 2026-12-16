"""Coding pool ranking, task leases, and persistent cooldowns."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from enum import Enum
from pathlib import Path

from raven.acp_client.protocol import AcpRemoteError

CODING_POOL_NAME = "Coding Pool"
CODING_POOL_DESCRIPTION = (
    "Software engineering in the workspace: code changes, bug fixes, refactoring, scripts, repository "
    "implementation and configuration, technical docs, creating commits or shipping pull requests, including docs-only PRs. "
    "Tests validate the agent's own code changes only. Not for read-only repository or git status checks "
    "or domain tasks: use Raven-CodeReviewer for read-only code/PR review; Raven-CodeTester for standalone "
    "test/build/E2E verification; Raven-Trader for trading/markets; Raven-Research for deep research reports; "
    "Raven-Marketer for marketing/selling/SEO/ads; Raven-Design for visual design/diagrams/UI mocks; "
    "Raven-Blogger for blogs; Raven-X for X; Raven-YouTube for YouTube; Raven-VideoEditor for video editing; "
    "Raven-Assistant for personal logistics; Raven-Freelance for freelance work; Raven-JobScout for job search; "
    "and Raven-Oncall for on-call jobs. Not for general prose, nontechnical documentation, or advice. "
    "The backend harness is selected automatically."
)
CODING_POOL_GUIDANCE = (
    "Pass 'auto' by default for unnamed coding tasks, distributed across Coding Pool. "
    "Name a coding harness only if the user requests it or you resume its instance. "
    "Route domain tasks to their owning specialist: code/PR review to Raven-CodeReviewer, standalone "
    "testing/verification to Raven-CodeTester, trading to Raven-Trader, research to Raven-Research, "
    "marketing/selling to Raven-Marketer, and other domains to their owners. "
    "Another specialist or harness may also handle a domain task for multiple perspectives or fallback "
    "only if the owning domain specialist is leveraged at least once."
)
AUTO_SUBAGENTS = (None, "", "auto", CODING_POOL_NAME)
_LOG = logging.getLogger(__name__)


class OutcomeKind(str, Enum):
    OK = "ok"
    TASK_FAIL = "task_fail"
    HARNESS_FAULT = "harness_fault"
    GROUP_LIMIT = "group_limit"


@dataclass(frozen=True)
class Outcome:
    kind: OutcomeKind
    retry_after_s: float | None = None
    is_auth_fault: bool = False


@dataclass
class Lease:
    lease_id: int
    harness: str
    group: str
    state: str
    expires_at_mono: float
    pinned: bool = False


def _retry_after(value) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _signals(error):
    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None) or getattr(error, "headers", None) or {}
        body = getattr(error, "body", None) or getattr(error, "data", None)
        if isinstance(body, dict):
            body = body.get("error", body)
        code = (body.get("code") or body.get("type")) if isinstance(body, dict) else None
        code = code or getattr(error, "code", None)
        status = getattr(error, "status_code", None) or getattr(response, "status_code", None)
        status = status or (code if str(code) in {"401", "402", "403", "429", "500", "502", "503", "504", "529"} else None)
        retry = getattr(error, "retry_after", None) or headers.get("Retry-After") or headers.get("retry-after")
        yield error, int(status) if str(status).isdigit() else None, str(code or "").casefold(), _retry_after(retry)
        if isinstance(error, AcpRemoteError):
            pending = [(error.code, "code"), (error.message, "message"), (error.data, "")]
            texts = []
            has_status = str(status) in {"401", "402", "403", "429"} or (str(status).isdigit() and 500 <= int(status) < 600)
            while pending:
                value, field = pending.pop()
                if isinstance(value, dict):
                    pending.extend((value[key], key) for key in ("error", "details", "message", "reason", "code", "type", "status", "status_code", "http_status", "error_code") if key in value)
                elif isinstance(value, (str, int)):
                    text = str(value).casefold()
                    matches = re.findall(
                        r"(?:^(?=\d{3}$)|\b(?:http(?:/\d(?:\.\d)?)?(?:\s+(?:error|status))?|status(?:\s+code)?)\s*[:=]?\s*)"
                        r"(401|402|403|429|5\d\d)\b", text,
                    )
                    matches += re.findall(r"\b(500|502|503|504|529)\s+(?:internal server error|bad gateway|service unavailable|gateway timeout|overloaded)\b", text)
                    for match in matches:
                        has_status = True
                        yield error, int(match), "", None
                    texts.append((text, field))
            for text, field in texts:
                if str(error.code) in {"-32603", "-32099"} or has_status or field in {"code", "type", "status", "status_code", "http_status", "error_code", "reason"}:
                    if re.search(r"\b(?:rate[ _-]limit(?:ed)?|too many requests|insufficient[ _-]quota|quota[ _-]exceeded|billing|payment[ _-]required|insufficient[ _-]credits?)\b", text):
                        yield error, None, "rate_limit", None
                    if re.search(r"\b(?:unauthorized|invalid[ _-]api[ _-]key|auth(?:entication)?[ _-](?:error|failed|failure))\b", text):
                        yield error, None, "auth", None
                    if re.search(r"\b(?:deprecated|decommissioned|model[ _-]not[ _-]found|invalid[ _-]model|configuration[ _-]error)\b", text):
                        yield error, None, "configuration", None
            if str(error.code) in {"-32603", "-32099"}:
                yield error, None, "harness_error", None
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)


def classify_outcome(error=None, *, duration_s: float | None = None, is_infra: bool = False) -> Outcome:
    """Use provider signals, not status numbers found in task output."""
    if error is None:
        return Outcome(OutcomeKind.OK)
    signals = list(_signals(error))
    types = {cls.__name__ for exc, *_ in signals for cls in type(exc).__mro__}
    match = re.match(r"^Error calling LLM \(([a-z_]+)(?:@[A-Za-z0-9._-]+)?\):", str(error).strip()) if (
        isinstance(error, str) or "SubagentNoAnswerError" in types
    ) else None
    category = match[1] if match else ""
    quota = {"billing", "rate_limit", "rate_limit_exceeded", "quota_exceeded", "insufficient_quota", "resource_exhausted"}
    if (category in quota or types & {"RateLimitError", "ResourceExhausted"}
        or any(status in (402, 429) or code in quota for _, status, code, _ in signals)):
        return Outcome(OutcomeKind.GROUP_LIMIT, next((retry for *_, retry in signals if retry is not None), None))
    auth = {"auth", "authentication", "permission_denied", "auth_error"}
    if (category in auth or types & {"AuthenticationError", "PermissionDeniedError", "MissingCredentialsError"}
        or any(status in (401, 403) or code in auth for _, status, code, _ in signals)):
        return Outcome(OutcomeKind.HARNESS_FAULT, is_auth_fault=True)
    if category in {"config", "configuration", "invalid_model", "model_not_found"} or any(
        code == "configuration" for _, _, code, _ in signals
    ):
        return Outcome(OutcomeKind.HARNESS_FAULT, is_auth_fault=True)
    if (category in {
            "server", "server_error", "transient", "timeout", "first_byte_timeout",
            "stream_idle_timeout", "connection", "network", "upstream_transport_failure",
        }
        or types & {"APIConnectionError", "APITimeoutError", "TransportError", "BrokenResourceError", "EndOfStream",
                    "OSError", "SubprocessError", "AcpConnectionError", "AcpTransportError", "AcpTimeoutError",
                    "AcpProtocolError", "CliAgentTimeoutError"}
        or any(isinstance(exc, (ConnectionError, TimeoutError, FileNotFoundError))
               or code == "harness_error" or (status is not None and 500 <= status < 600)
               for exc, status, code, _ in signals)
        or (is_infra and (duration_s is None or duration_s < 10))):
        return Outcome(OutcomeKind.HARNESS_FAULT)
    return Outcome(OutcomeKind.TASK_FAIL)


class CodingPoolBalancer:
    def __init__(self, state_path: Path | None = None):
        self._lock = threading.Lock()
        self._state_path = state_path
        self._next_id = 0
        self._leases: dict[int, Lease] = {}
        self._group_streak: dict[str, int] = {}
        self._group_cool: dict[str, float] = {}
        self._harness_cool: dict[str, float] = {}
        self._last_group_ns: dict[str, int] = {}
        self._last_harness_ns: dict[str, int] = {}
        self._load()

    def _cool_end(self, harness: str, group: str) -> float:
        return max(self._group_cool.get(group, 0), self._harness_cool.get(harness, 0))

    def _tick(self) -> int:
        return max(time.time_ns(), max(self._last_group_ns.values(), default=0) + 1,
                   max(self._last_harness_ns.values(), default=0) + 1)

    def _reap(self) -> None:
        now = time.monotonic()
        self._leases = {key: lease for key, lease in self._leases.items() if lease.expires_at_mono > now}
        wall = time.time()
        for group, deadline in list(self._group_cool.items()):
            if deadline <= wall:
                del self._group_cool[group]
                self._last_group_ns[group] = self._tick()
        self._harness_cool = {key: deadline for key, deadline in self._harness_cool.items() if deadline > wall}

    def _reserve(self, harness: str, group: str, ttl: float, *, pinned: bool = False) -> Lease:
        self._next_id += 1
        tick = self._tick()
        self._last_harness_ns[harness] = tick
        if not pinned:
            self._last_group_ns[group] = tick
        lease = Lease(self._next_id, harness, group, "pending", time.monotonic() + ttl, pinned=pinned)
        self._leases[lease.lease_id] = lease
        self._save()
        return lease

    def reserve(self, harness_to_group: dict[str, str], *, pending_ttl_s: float = 120) -> tuple[Lease, bool]:
        if not harness_to_group:
            raise ValueError("Coding pool is empty")
        with self._lock:
            self._reap()
            groups = Counter(lease.group for lease in self._leases.values())
            harnesses = Counter(lease.harness for lease in self._leases.values())
            eligible = [name for name, group in harness_to_group.items() if not self._cool_end(name, group)]
            if eligible:
                name = min(eligible, key=lambda name: (
                    harnesses[name], groups[harness_to_group[name]],
                    self._last_harness_ns.get(name, 0), self._last_group_ns.get(harness_to_group[name], 0),
                ))
            else:
                name = min(harness_to_group, key=lambda name: (
                    self._cool_end(name, harness_to_group[name]), groups[harness_to_group[name]], harnesses[name],
                ))
                _LOG.warning("Coding pool cooldown bypass: harness=%s panic_fallback=True", name)
            return self._reserve(name, harness_to_group[name], pending_ttl_s), not eligible

    def reserve_pinned(self, harness: str, group: str, *, pending_ttl_s: float = 120) -> tuple[Lease, bool]:
        with self._lock:
            self._reap()
            cooled = bool(self._cool_end(harness, group))
            if cooled:
                _LOG.warning("Honoring coding pool pick during cooldown: harness=%s group=%s", harness, group)
            return self._reserve(harness, group, pending_ttl_s, pinned=True), cooled

    def activate(self, lease: Lease, *, active_ttl_s: float = 7200) -> None:
        with self._lock:
            if lease.state == "pending":
                lease.state = "active"
                lease.expires_at_mono = time.monotonic() + active_ttl_s
                self._leases[lease.lease_id] = lease

    def release(self, lease: Lease, outcome: Outcome | None = None) -> None:
        with self._lock:
            if lease.state == "released":
                return
            lease.state = "released"
            self._leases.pop(lease.lease_id, None)
            if outcome is None or outcome.kind == OutcomeKind.TASK_FAIL:
                return
            if outcome.kind == OutcomeKind.OK:
                self._group_streak.pop(lease.group, None)
                return
            now = time.time()
            if outcome.kind == OutcomeKind.GROUP_LIMIT:
                streak = self._group_streak.get(lease.group, 0) + 1
                self._group_streak[lease.group] = streak
                base = min(600.0, 30.0 * 2 ** min(streak - 1, 5))
                ttl = min(1800.0, max(5.0, base, outcome.retry_after_s or 0.0)) * random.uniform(1.0, 1.2)
                ttl = max(ttl, outcome.retry_after_s or 0.0)
                self._group_cool[lease.group] = max(self._group_cool.get(lease.group, 0), now + ttl)
                self._last_group_ns[lease.group] = self._tick()
            elif outcome.kind == OutcomeKind.HARNESS_FAULT:
                ttl = 180 if outcome.is_auth_fault else 20
                self._harness_cool[lease.harness] = max(self._harness_cool.get(lease.harness, 0), now + ttl)
            self._save()

    def snapshot(self) -> dict:
        with self._lock:
            self._reap()
            counts = Counter(lease.state for lease in self._leases.values())
            return {**self._payload(), "pending": counts["pending"], "active": counts["active"],
                    "leases": len(self._leases)}

    def _payload(self) -> dict[str, dict]:
        return {key: getattr(self, f"_{key}").copy() for key in (
            "group_cool", "harness_cool", "last_group_ns", "last_harness_ns",
        )}

    def _load(self) -> None:
        if self._state_path is None:
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            loaded = {key: {name: (float if "cool" in key else int)(value) for name, value in raw.get(key, {}).items()}
                      for key in self._payload()}
            if any(not math.isfinite(value) for entries in loaded.values() for value in entries.values()):
                return
        except (OSError, ValueError, TypeError, AttributeError, OverflowError):
            return
        for key, value in loaded.items():
            setattr(self, f"_{key}", value)

    def _save(self) -> None:
        if self._state_path is None:
            return
        temporary = None
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(dir=self._state_path.parent, suffix=".tmp")
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(self._payload(), stream)
            os.replace(temporary, self._state_path)
            temporary = None
        except OSError:
            pass
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass


_INSTANCES: dict[Path, CodingPoolBalancer] = {}
_INSTANCES_LOCK = threading.Lock()


def get_coding_pool_balancer(state_path: Path | None = None) -> CodingPoolBalancer:
    path = state_path or Path(os.environ.get("RAVEN_HOME") or Path.home() / ".raven") / "pool_balancer_state.json"
    with _INSTANCES_LOCK:
        if path not in _INSTANCES:
            _INSTANCES[path] = CodingPoolBalancer(path)
        return _INSTANCES[path]


def reset_coding_pool_balancer() -> None:
    with _INSTANCES_LOCK:
        _INSTANCES.clear()


@contextmanager
def pool_execution(lease: Lease | None):
    """Account an execution; cancellation releases capacity without a cooldown."""
    if lease is None:
        yield
        return
    balancer = get_coding_pool_balancer()
    balancer.activate(lease)
    started = time.monotonic()
    outcome = None
    try:
        yield
    except Exception as error:
        outcome = classify_outcome(error, duration_s=time.monotonic() - started)
        raise
    else:
        outcome = classify_outcome()
    finally:
        balancer.release(lease, outcome)
