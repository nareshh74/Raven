"""Provider-independent, bounded, fail-open skill and specialist decisions."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from loguru import logger

from raven.config.live import LiveConfig, decision_settings
from raven.providers.decision_protocols import DecisionCandidate, DecisionRequest, get_decision_adapter
from raven.tracing import trace

if TYPE_CHECKING:
    from raven.providers.binding import ModelBinding
    from raven.providers.pool import ProviderPool


_FAILURE_THRESHOLD = 3
_TRANSIENT_COOLDOWN_S = 30.0
_AUTH_COOLDOWN_S = 900.0
_AUTH_STATUS_CODES = frozenset({401, 403})


@dataclass
class _Circuit:
    failures: int = 0
    opened_at: float | None = None
    cooldown: float = _TRANSIENT_COOLDOWN_S
    generation: int = 0
    probing: bool = False


_CIRCUITS: dict[tuple[int, str, str, str, str], _Circuit] = {}
_WARNED: set[tuple[str, str]] = set()


def resolve_decision_binding(
    live_config: LiveConfig | None, provider_pool: ProviderPool | None,
) -> ModelBinding | None:
    if live_config is None or provider_pool is None:
        return None
    cfg = decision_settings(live_config)
    if not cfg.model:
        return None
    try:
        binding = provider_pool.bind_pin(cfg.model, cfg.provider)
        if binding is not None and hasattr(provider_pool, "decision_transport"):
            binding = replace(binding, decision_config=cfg)
        return binding
    except Exception as exc:
        logger.bind(event="decision_model.fallback", reason="binding_error").warning(
            "decision_model.fallback reason=binding_error error_type={}", type(exc).__name__,
        )
        return None


_BODY_SNIPPET_CHARS = 200
_SENSITIVE_KEY = (
    r"proxy-authorization|authorization|set-cookie|cookie|x-api-key|api[_-]?key|access[_-]?token|refresh[_-]?token"
    r"|tokens?|secrets?|pass(?:word|wd)?|pwd|bearer|credentials?"
)
_SENSITIVE_KEY_RE = re.compile(r"(?i)^(?:" + _SENSITIVE_KEY + r")$")
# Fail closed: from the first marker to the end of a string is dropped, so no quoting
# or bracketing trick can carry a secret past a pattern.
_MARKER_RE = re.compile(r"(?i)\b(?:" + _SENSITIVE_KEY + r")\b|\bsk-[A-Za-z0-9_-]{8,}")
_MAX_JSON_DEPTH = 3


def _scrub_text(text: str) -> str:
    m = _MARKER_RE.search(text)
    return text if m is None else text[: m.start()] + "[redacted]"


def _redact_obj(obj, depth: int = 0):
    """Whole values under sensitive keys go; every other string leaf is scrubbed (JSON leaves recursed)."""
    if isinstance(obj, dict):
        return {k: "[redacted]" if isinstance(k, str) and _SENSITIVE_KEY_RE.match(k) else _redact_obj(v, depth)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_redact_obj(v, depth) for v in obj]
    if isinstance(obj, str):
        if depth < _MAX_JSON_DEPTH:
            try:
                parsed = json.loads(obj)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                return _redact_obj(parsed, depth + 1)
        return _scrub_text(obj)
    return obj


def _body_text(body) -> str:
    if isinstance(body, (dict, list, tuple, str)):
        try:
            if isinstance(body, str):
                parsed = json.loads(body)
                if isinstance(parsed, str):  # top-level JSON string: scrub the decoded value
                    return _redact_obj(parsed, 1)
                if not isinstance(parsed, (dict, list)):
                    return _scrub_text(body)
                body = parsed
            return json.dumps(_redact_obj(body), default=str)
        except ValueError:
            return _scrub_text(body)
        except Exception:  # noqa: BLE001
            return "[unserializable body]"
    return _scrub_text(str(body or ""))


def _http_error_details(exc: BaseException) -> tuple[int | None, str]:
    """HTTP status and raw body text from httpx-style or LiteLLM-style errors."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if not isinstance(status, int):
        status = getattr(exc, "status_code", None)
    text = ""
    try:
        text = getattr(response, "text", "") or ""
    except Exception:  # noqa: BLE001 - unread streaming body etc.
        text = ""
    text = text or getattr(exc, "body", "") or getattr(exc, "message", "") or ""
    return (status if isinstance(status, int) else None), _body_text(text)


def _scrub(text) -> str:
    """Whitespace-collapsed, fail-closed redacted, at most 200 chars."""
    return _scrub_text(" ".join(_body_text(text).split()))[:_BODY_SNIPPET_CHARS]


async def _decide(
    binding: ModelBinding, query: str, candidates: Sequence[tuple[str, str]],
    use_case: Literal["skills", "specialists"], max_choices: int, timeout: float,
    live_config: LiveConfig | None, info: dict | None = None, deadline: float | None = None,
) -> list[str] | None:
    """Run one decision and record it as a ``decision.route`` span."""
    info = {} if info is None else info
    with trace.span("decision.route", kind="decision", use_case=use_case) as span:
        result = await _decide_core(
            binding, query, candidates, use_case, max_choices, timeout, live_config, info, deadline,
        )
        span.set({f"decision.{k}": v for k, v in info.items() if v is not None})
    return result


async def _decide_core(
    binding: ModelBinding, query: str, candidates: Sequence[tuple[str, str]],
    use_case: Literal["skills", "specialists"], max_choices: int, timeout: float,
    live_config: LiveConfig | None, info: dict, shared_deadline: float | None = None,
) -> list[str] | None:
    started = time.monotonic()
    cfg = decision_settings(live_config) if live_config else binding.decision_config
    if live_config:
        binding = replace(binding, decision_config=cfg)
    pool = binding.pool
    protocol = (cfg.protocol if cfg else None) or "chat"
    provider = binding.provider_name or getattr(binding.provider, "_provider_name", "") or type(binding.provider).__name__
    log = logger.bind(
        provider=provider, model=binding.model, protocol=protocol, use_case=use_case,
        candidates=len(candidates),
    )
    warning_key = (provider, binding.model)
    if (cfg is None or cfg.protocol is None) and protocol == "chat" and warning_key not in _WARNED:
        _WARNED.add(warning_key)
        log.bind(event="decision_model.protocol_auto_chat").warning(
            "decision_model.protocol_auto_chat provider={} model={} protocol=chat; "
            "set decisionModel.protocol explicitly (criteria_map_inline / criteria_map for native endpoints)", provider, binding.model,
        )
    key = (id(pool or binding.provider), provider, binding.model, protocol, use_case)
    circuit = _CIRCUITS.setdefault(key, _Circuit())

    info.update(provider=provider, model=binding.model, protocol=protocol, use_case=use_case)

    def fallback(reason: str, http_status: int | None = None, body: str = "") -> None:
        body = body.encode("unicode_escape").decode("ascii")[:_BODY_SNIPPET_CHARS]
        elapsed = round((time.monotonic() - started) * 1000, 2)
        info.update(outcome="fallback", fallback_reason=reason, latency_ms=elapsed, http_status=http_status)
        log.bind(event="decision_model.fallback", latency_ms=elapsed, reason=reason,
                 fallback_target="bm25_rrf" if use_case == "skills" else "main_model").warning(
            "decision_model.fallback provider={} model={} protocol={} use_case={} latency_ms={} reason={}{}",
            provider, binding.model, protocol, use_case, elapsed, reason,
            f" http_status={http_status} body={body}" if http_status is not None else "",
        )
        return None

    is_probe = False
    if circuit.opened_at is not None:
        if started - circuit.opened_at < circuit.cooldown or circuit.probing:
            return fallback("circuit_open")
        circuit.probing = True
        is_probe = True
        log.bind(event="decision_model.circuit").warning("decision_model.circuit state=half_open")
    seen_generation = circuit.generation
    cap = cfg.timeout_seconds if cfg and cfg.timeout_seconds is not None else (2.0 if use_case == "skills" else 4.0)
    default_timeout = 2.0 if use_case == "skills" else 4.0
    deadline = started + (cap if timeout == default_timeout else min(timeout, cap))
    if shared_deadline is not None:  # caller's monotonic deadline: pre-decision work must not extend it
        deadline = min(deadline, shared_deadline)
    request = DecisionRequest(
        use_case, query, f"Select at most {max_choices} relevant options for this {use_case} request.",
        tuple(DecisionCandidate(str(i), target, desc) for i, (target, desc) in enumerate(candidates)),
        max_choices, True, deadline,
    )
    try:
        async with asyncio.timeout_at(asyncio.get_running_loop().time() + max(0, deadline - time.monotonic())):
            adapter = get_decision_adapter(protocol)
            transport = await pool.decision_transport(binding) if pool and protocol != "chat" else None
            result = await adapter.decide(binding, request, transport)
            allowed = {c.opaque_id: c.target_id for c in request.candidates}
            if (
                len(result.selected_ids) > max_choices or len(set(result.selected_ids)) != len(result.selected_ids)
                or any(s not in allowed for s in result.selected_ids)
                or any(s not in allowed and s != "__none__" for s in result.probabilities)
            ):
                raise ValueError("invalid decision indices or cardinality")
            selected = [allowed[s] for s in result.selected_ids]
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        status, raw_body = _http_error_details(exc)
        auth_error = status in _AUTH_STATUS_CODES
        stale_open = circuit.opened_at is not None and circuit.generation != seen_generation
        if auth_error or not stale_open:
            circuit.failures += 1
            if auth_error or circuit.failures >= _FAILURE_THRESHOLD:
                if auth_error:
                    circuit.failures = max(circuit.failures, _FAILURE_THRESHOLD)
                circuit.opened_at = time.monotonic()
                circuit.cooldown = _AUTH_COOLDOWN_S if auth_error else _TRANSIENT_COOLDOWN_S
                circuit.generation += 1
                log.bind(event="decision_model.circuit", cooldown_s=circuit.cooldown, http_status=status).warning(
                    "decision_model.circuit state=open cooldown_s={}", int(circuit.cooldown),
                )
        reason = "timeout" if isinstance(exc, TimeoutError) else (
            f"http_{status // 100}xx" if isinstance(status, int) else
            "invalid_output" if isinstance(exc, (ValueError, KeyError, TypeError, IndexError)) else "transport_error"
        )
        return fallback(reason, status, _scrub(raw_body) if status is not None else "")
    finally:
        if is_probe:
            circuit.probing = False
    if not (circuit.opened_at is not None and circuit.generation != seen_generation):
        if circuit.opened_at is not None:
            log.bind(event="decision_model.circuit").info("decision_model.circuit state=closed")
        circuit.failures = 0
        circuit.opened_at = None
        circuit.cooldown = _TRANSIENT_COOLDOWN_S
    elapsed = round((time.monotonic() - started) * 1000, 2)
    confidence = max(result.probabilities.values(), default=None)
    info.update(outcome="routed", latency_ms=elapsed, http_status=result.http_status, confidence=confidence)
    log.bind(event="decision_model.routed", latency_ms=elapsed, selected=selected, confidence=confidence).info(
        "decision_model.routed provider={} model={} protocol={} use_case={} latency_ms={} selected={} confidence={}",
        provider, binding.model, protocol, use_case, elapsed, selected, confidence,
    )
    return selected


async def select_skills_with_decision_model(
    binding: ModelBinding, query: str, candidates: Sequence[tuple[str, str]], *,
    max_skills: int = 3, timeout: float = 2.0, live_config: LiveConfig | None = None,
    deadline: float | None = None,
) -> list[str] | None:
    unique = list(dict((sid, desc) for sid, desc in candidates if sid).items())
    if not unique or max_skills <= 0:
        return []
    return await _decide(binding, query, unique, "skills", max_skills, timeout, live_config, None, deadline)


async def select_specialist_with_decision_model(
    binding: ModelBinding, task: str, roster_text: str, valid_names: Iterable[str], *,
    timeout: float = 4.0, live_config: LiveConfig | None = None, info: dict | None = None,
) -> str | None:
    names = list(dict.fromkeys(n for n in valid_names if isinstance(n, str) and n))
    if not names:
        return None
    # The roster stays untrusted query context; only allowlisted indices can be returned.
    selected = await _decide(
        binding, task + "\nSpecialist roster:\n" + roster_text,
        [(name, name) for name in names], "specialists", 1, timeout, live_config, info,
    )
    return selected[0] if selected else None
