"""Shared loguru→file redirection for long-lived / screen-owning CLI commands.

``gateway`` (foreground long-running), ``tui`` (Ink owns the terminal) and
``acp`` (fd 1 carries the protocol) all need loguru routed to a rotating file
instead of stderr. They differ only in filename, whether a live stderr sink is
kept, and retention — all parameters.

The log directory follows :func:`get_logs_dir`, so a ``--config`` instance
writes its logs next to its own config rather than always to ``~/.raven``.

Env vars:
    RAVEN_CLI_DEBUG=1  — additionally mirror DEBUG+ to stderr.
"""

from __future__ import annotations

import logging as _stdlib_logging
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

from raven.config.paths import get_logs_dir, set_log_file

_SECRET_QUERY = re.compile(
    r"([?&](?:api[_-]?key|key|token|secret|password|access[_-]?token|auth)=)[^&\s\"']+",
    re.IGNORECASE,
)
# HTTPX/httpcore DEBUG traces log ``<event>.failed exception=<ExcClass>(...)``
# (echoing malformed header values or proxy reasons) and
# ``receive_response_headers.complete return_value=(...)`` (echoing proxy
# CONNECT reason phrases and raw response headers) before callers catch them.
# Strip the entire trailing argument payload rather than parsing quotes.
_TRANSPORT_EXCEPTION_TAIL = re.compile(
    r"(\bexception=)([A-Za-z_][A-Za-z0-9_.]*)\(.*\)\s*$",
    re.DOTALL,
)
_TRANSPORT_RESPONSE_HEADERS = re.compile(
    r"^(receive_response_headers\.complete\s+return_value=)\((?:b?['\"][^'\"]*['\"],\s*)?(\d{3})\b.*\)\s*$",
    re.DOTALL,
)
_TRANSPORT_RETURN_FALLBACK = re.compile(
    r"^(receive_response_headers\.complete\s+return_value=).+$",
    re.DOTALL,
)
# HTTPX INFO summaries log ``HTTP Request: <METHOD> <URL> "<HTTP/x> <STATUS> <peer reason>"``;
# strip the peer-supplied reason phrase while keeping protocol version and status code.
_TRANSPORT_HTTPX_SUMMARY = re.compile(
    r'^(HTTP Request:\s+\S+\s+\S+\s+"HTTP/[0-9.]+\s+\d{3})(?:\s+.*)?("\s*)$',
    re.DOTALL,
)
_HEADER_SECRET = re.compile(
    r"(\b(?:Authorization|Proxy-Authorization|X-API-Key|X-Subscription-Token)\s*[:=]\s*"
    r"(?:Bearer\s+|Basic\s+|Token\s+)?)[^\s\"',;)}\]]+",
    re.IGNORECASE,
)
_BEARER_VALUE = re.compile(r"(\bBearer\s+)[^\s\"',;)}\]]+", re.IGNORECASE)


def _is_transport_record(record: dict) -> bool:
    name = str(record.get("extra", {}).get("_stdlib_logger") or record.get("name") or "")
    return name == "httpcore" or name.startswith("httpcore.") or name == "httpx" or name.startswith("httpx.")


def _sanitize_transport_trace(message: str) -> str:
    """Omit raw exception text, reason phrases, and headers from httpcore/httpx logs."""
    message = _TRANSPORT_EXCEPTION_TAIL.sub(r"\1\2(<redacted>)", message)
    if _TRANSPORT_RESPONSE_HEADERS.match(message):
        message = _TRANSPORT_RESPONSE_HEADERS.sub(r"\1(\2, <redacted>)", message)
    elif _TRANSPORT_RETURN_FALLBACK.match(message):
        message = _TRANSPORT_RETURN_FALLBACK.sub(r"\1<redacted>", message)
    if _TRANSPORT_HTTPX_SUMMARY.match(message):
        message = _TRANSPORT_HTTPX_SUMMARY.sub(r"\1\2", message)
    return message


def _no_secrets(message: str, *, transport: bool = False) -> str:
    """Blank out credentials carried in URL query strings or transport header traces.

    A vendor that takes its key as a query parameter puts it in every URL, and
    httpx logs each request at INFO on the success path, so the key reaches the
    retained file without any exception being raised. Under DEBUG/verbose mode,
    httpcore can also echo malformed header values, proxy CONNECT failure
    reasons, and raw response headers in trace lines. Redacting at the logging
    boundary keeps the event name, host, path, query and status readable.
    """
    if transport:
        message = _sanitize_transport_trace(message)
    message = _SECRET_QUERY.sub(r"\1<redacted>", message)
    message = _HEADER_SECRET.sub(r"\1<redacted>", message)
    message = _BEARER_VALUE.sub(r"\1<redacted>", message)
    return message


def _redact_record(record: dict) -> None:
    """Keep agent content intact while filtering credentials in host-generated logs."""
    if not record.get("extra", {}).get("agent_output"):
        record["message"] = _no_secrets(record["message"], transport=_is_transport_record(record))


def redirect_loguru_to_file(
    filename: str,
    *,
    file_level: str = "DEBUG",
    rotation: str = "10 MB",
    retention: int | str = 7,
    terminal_level: str | None = None,
    record_filter: Callable[[dict], bool] | None = None,
) -> Path:
    """Route all loguru output to ``<logs>/filename`` (rotating file sink).

    ``terminal_level`` keeps a live stderr sink at that level; ``None`` drops
    the terminal sink entirely (for screen-owning callers like the Ink TUI).

    ``record_filter`` is an optional loguru sink filter (``None`` keeps every
    record), letting one caller drop sink-specific noise without affecting others.
    """
    from loguru import logger

    log_path = get_logs_dir() / filename

    logger.remove()
    # On the patcher rather than at each call site or in the stdlib bridge: it
    # is the one hook both lanes cross, so a loguru call that formats a URL is
    # covered alongside every intercepted third-party record.
    logger.configure(patcher=_redact_record)
    logger.add(
        str(log_path),
        level=file_level,
        rotation=rotation,
        retention=retention,
        filter=record_filter,
        enqueue=True,  # thread-safe writes from channel threads + asyncio
        # diagnose=True would annotate tracebacks with local variable values,
        # writing secrets (API tokens, etc.) into a persisted, retained file.
        backtrace=False,
        diagnose=False,
    )
    set_log_file(log_path)
    if terminal_level is not None:
        # backtrace/diagnose off on the stderr sink too, and for one more
        # reason than on the file sink: an ACP client displays this stream (a
        # ``raven acp`` runs as the editor's subprocess), and annotated frames
        # carry the value of every local, config and payload included. The
        # interpreter's own excepthook still prints the plain traceback.
        logger.add(sys.stderr, level=terminal_level, backtrace=False, diagnose=False)
    if os.environ.get("RAVEN_CLI_DEBUG"):
        logger.add(sys.stderr, level="DEBUG")

    _intercept_stdlib_logging(logger)
    _strip_tty_stream_handlers()
    return log_path


def _intercept_stdlib_logging(logger) -> None:
    """Route stdlib ``logging`` records into loguru so ``getLogger(...)``
    callers land in the same file sink instead of leaking to stderr."""

    class _InterceptHandler(_stdlib_logging.Handler):
        def emit(self, record: _stdlib_logging.LogRecord) -> None:
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno
            frame, depth = _stdlib_logging.currentframe(), 2
            while frame and frame.f_code.co_filename == _stdlib_logging.__file__:
                frame = frame.f_back
                depth += 1
            logger.bind(_stdlib_logger=record.name).opt(depth=depth, exception=record.exc_info).log(
                level, record.getMessage()
            )

    _stdlib_logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)


def _strip_tty_stream_handlers() -> None:
    """Remove TTY ``StreamHandler``s that third-party libs attach directly to
    named loggers or the root logger.

    ``basicConfig(force=True)`` only resets the ROOT logger's handlers. Some
    libraries (notably ``litellm``) install their own ``StreamHandler(stderr)``
    on named loggers at import time; the root InterceptHandler never sees those
    records because the named-logger handler fires before propagation, and the
    direct-to-TTY write overlays the Ink alt-screen. Stripping
    them keeps records reaching the file sink via ``propagate=True`` → root →
    InterceptHandler.

    Also strips TTY StreamHandlers from the root logger itself, which some
    libraries (e.g. everos configure_logging) install after basicConfig runs.
    """
    tty_streams = (sys.stderr, sys.stdout)

    def _strip_from(logger_obj: _stdlib_logging.Logger) -> None:
        for handler in list(logger_obj.handlers):
            if isinstance(handler, _stdlib_logging.StreamHandler) and getattr(handler, "stream", None) in tty_streams:
                logger_obj.removeHandler(handler)

    _strip_from(_stdlib_logging.getLogger())

    for obj in list(_stdlib_logging.Logger.manager.loggerDict.values()):
        if not isinstance(obj, _stdlib_logging.Logger):
            continue  # skip PlaceHolder entries
        _strip_from(obj)


__all__ = ["redirect_loguru_to_file"]
