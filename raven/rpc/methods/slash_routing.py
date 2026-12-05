"""Slash command routing handlers.

Wires four RPC methods that the fork-imported hermes UI invokes but were not
previously registered, causing dogfood failures:

* ``slash.exec`` — hermes routes any *unknown* slash here
  (``ui-tui/src/app/createSlashHandler.ts``) expecting
  ``{output?, warning?}``. We shlex-split the command, delegate to
  ``cli.dispatch``, and map the result. **Never raises -32xxx** — failures
  arrive as ``{output: "", warning: "..."}`` so the UI's ``.then()`` branch
  consumes them (the ``.catch()`` branch would fall through to
  ``command.dispatch`` which is also unregistered).
* ``session.status`` — replaces the hermes-only stub (-32012) with a real
  delegate to ``cli.dispatch(["status"])`` so the ``/status`` slash renders
  Raven status output instead of a "not supported" toast.
* ``complete.slash`` / ``complete.path`` — return empty completion lists so
  ``useCompletion.ts`` stops surfacing the "completion unavailable" red-frame
  toast on every keystroke.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING, Any

from loguru import logger

from raven.rpc.errors import (
    CliCommandTimeoutError,
    ConfigValidationError,
    NotDispatchCompatibleError,
)
from raven.rpc.methods.cli_dispatch import (
    _DISPATCH_BLACKLIST,
    _is_agent_repl,
    cli_dispatch,
)
from raven.skills.protocol import resolution_to_wire

if TYPE_CHECKING:
    from raven.rpc.confirm_broker import ConfirmBroker
    from raven.rpc.dispatcher import Dispatcher
    from raven.rpc.methods.session import AgentLoopFactory


def _v2_slash_specs(agent_loop_factory: "AgentLoopFactory | None") -> tuple[Any, ...]:
    loop = agent_loop_factory() if agent_loop_factory is not None else None
    if loop is None or getattr(loop, "_skill_engine_mode", "legacy") != "v2":
        return ()
    skill_engine = getattr(getattr(loop, "context_engine", None), "skill_engine", None)
    if skill_engine is None or not hasattr(skill_engine, "list_slash_commands"):
        return ()
    skills_loader = getattr(getattr(loop, "context", None), "skills", None)
    registry = getattr(skills_loader, "registry", None)
    metas = tuple(registry.list_all()) if registry is not None else ()
    try:
        return tuple(skill_engine.list_slash_commands({"metas": metas}))
    except Exception:
        logger.debug("v2 slash command listing failed", exc_info=True)
        return ()


def _v2_resolve_slash(
    raw_command: str,
    agent_loop_factory: "AgentLoopFactory | None",
) -> Any | None:
    loop = agent_loop_factory() if agent_loop_factory is not None else None
    if loop is None or getattr(loop, "_skill_engine_mode", "legacy") != "v2":
        return None
    skill_engine = getattr(getattr(loop, "context_engine", None), "skill_engine", None)
    if skill_engine is None:
        return None
    skills_loader = getattr(getattr(loop, "context", None), "skills", None)
    registry = getattr(skills_loader, "registry", None)
    metas = tuple(registry.list_all()) if registry is not None else ()
    budgets = getattr(getattr(loop, "_skill_forge_config", None), "budgets", None)
    explicit_stack_max = getattr(budgets, "explicit_stack_max", 5) if budgets is not None else 5
    return skill_engine.resolve_input(
        f"/{raw_command.lstrip('/')}",
        "rpc",
        {
            "skills": metas,
            "explicit_stack_max": explicit_stack_max,
            "builtin_commands": ("new", "help"),
        },
    )


_DEFAULT_WIDTH = 100
"""Default Rich console width when slash.exec is invoked from the hermes UI.

The hermes ``createSlashHandler`` does not propagate viewport width to
``slash.exec`` (it only sends ``{command, session_id}``). 100 cols is a sane
middle ground until the slash handler carries a width hint.
"""

_SLASH_TIMEOUT_S = 20.0
"""Tighter than cli.dispatch's 30s default — slash commands are interactive
and a 20s ceiling keeps the UI responsive."""


def _shape_unknown_command_warning(command: str) -> dict[str, str]:
    """Build a friendly message for an unknown / out-of-scope verb.

    We put the message in ``output`` (not ``warning``) on purpose: hermes's
    ``createSlashHandler.ts`` falls back to ``/<name>: no output`` when
    ``output`` is empty, so a ``warning``-only response renders as

        warning: unknown command: /asd …
        /asd: no output

    which has an ugly redundant trailing line. Putting the message in
    ``output`` collapses to a clean single line.
    """
    return {
        "output": f"unknown command: /{command} — try `/help` or run `raven --help` in a terminal",
    }


def _shape_blacklist_warning(command: str) -> dict[str, str]:
    """Friendly message for P3 terminal-only commands (output, not warning).

    Same rationale as :func:`_shape_unknown_command_warning`.
    """
    return {
        "output": f"/{command} requires a real terminal — run it directly with `raven {command}`",
    }


async def slash_exec(
    params: dict[str, Any],
    *,
    confirm_broker: "ConfirmBroker | None" = None,
    agent_loop_factory: "AgentLoopFactory | None" = None,
) -> dict[str, Any]:
    """Route an unknown hermes slash to ``cli.dispatch`` or V2 skill ingress."""
    raw_command = str(params.get("command", "")).strip()
    conversation_id = str(params.get("session_id") or "").strip() or None
    if not raw_command:
        # Empty / whitespace slash → friendly hint in output (no warning field
        # to avoid the createSlashHandler.ts "/: no output" tail).
        return {"output": "(empty slash command — type /help for a list)"}

    v2_res = _v2_resolve_slash(raw_command, agent_loop_factory)
    if v2_res is not None:
        if v2_res.action == "error":
            return {
                "output": v2_res.error_message or "Invalid skill invocation.",
                "error_code": v2_res.error_code,
                "disambiguation_choices": list(v2_res.disambiguation_choices),
            }
        if v2_res.action == "handled":
            return {"output": v2_res.handled_response or ""}
        if v2_res.action == "transform" and v2_res.explicit_skills:
            return {
                "action": "send",
                "message": f"/{raw_command.lstrip('/')}",
                "output": "",
                "skill_input_resolution": resolution_to_wire(v2_res),
            }

    try:
        argv = shlex.split(raw_command)
    except ValueError as exc:
        return {"output": f"could not parse command: {exc}"}

    if not argv:
        return {"output": "(empty slash command — type /help for a list)"}

    # A slash's confirm must reach the connection that asked for it, but the
    # persistent per-conversation owner is NOT the way to say so: that owner
    # routes the engine's in-flight questions (clarify.request /
    # approval.request), and claiming it here would hand a later question from
    # the browser's running turn to the terminal. So the confirm travels on
    # THIS connection's own sink -- request-local, no claim, nothing mutated.
    # The confirm travels on the CALLING connection's own sink -- decided
    # inside cli_dispatch, per request, without touching the persistent
    # per-conversation owner -- while the pending stays in the SHARED broker's
    # registry, which is the one confirm.respond is registered against. A new
    # broker here would never be resolved.
    scoped = confirm_broker
    try:
        result = await cli_dispatch(
            {
                "argv": argv,
                "width": _DEFAULT_WIDTH,
                "timeout_s": _SLASH_TIMEOUT_S,
            },
            confirm_broker=scoped,
            conversation_id=conversation_id,
        )
    except NotDispatchCompatibleError:
        # Either the dispatch blacklist (provider login / gateway /
        # channels login / agent-REPL) or a verb not in the whitelist. We
        # distinguish by checking the well-known blacklist prefixes.
        if _is_blacklist_argv(argv):
            return _shape_blacklist_warning(raw_command)
        return _shape_unknown_command_warning(raw_command)
    except CliCommandTimeoutError:
        return {"output": f"command exceeded {_SLASH_TIMEOUT_S:.0f}s timeout"}
    except ConfigValidationError as exc:
        logger.debug("slash.exec: cli.dispatch param validation failed: {}", exc)
        return {"output": f"invalid slash payload: {exc}"}

    stdout = result.get("stdout", "")
    stderr = result.get("stderr", "")
    exit_code = int(result.get("exit_code", 0) or 0)

    if exit_code == 0:
        return {"output": stdout}

    # Non-zero exit — surface stderr (or a generic hint) as the warning so the
    # user can see what went wrong without losing partial stdout.
    warning = stderr.strip() or f"command exited with status {exit_code}"
    return {"output": stdout, "warning": warning}


def _is_blacklist_argv(argv: list[str]) -> bool:
    """Identify P3 blacklist hits so we can choose the right toast message.

    Reads ``_DISPATCH_BLACKLIST`` (cli_dispatch.py) as the single source of
    truth — keeps this module aligned with any future blacklist extension
    automatically. harness-command-catalog-dynamic added ``tui`` + ``onboard``
    to the set and the prior hardcoded variant here would have silently
    misclassified both as "unknown command" rather than the correct
    "requires a real terminal" toast.

    ``agent`` no-``-m`` is special-cased separately (the blacklist set itself
    cannot encode "argv[0]==agent AND no -m" as a prefix tuple).
    """
    if not argv:
        return False
    for prefix in _DISPATCH_BLACKLIST:
        plen = len(prefix)
        if len(argv) >= plen and tuple(argv[:plen]) == prefix:
            return True
    # agent REPL — handled by the cli_dispatch ``_is_agent_repl`` helper.
    return _is_agent_repl(argv)


async def session_status(params: dict[str, Any]) -> dict[str, Any]:
    """Real ``session.status`` handler — delegates to ``raven status``.

    Replaces the hermes-only -32012 stub so the ``/status`` slash renders
    Raven's Rich status output via ``SessionStatusResponse {output}``.
    """
    result = await cli_dispatch(
        {
            "argv": ["status"],
            "width": _DEFAULT_WIDTH,
            "timeout_s": _SLASH_TIMEOUT_S,
        }
    )
    return {"output": result.get("stdout", "")}


async def complete_slash(
    params: dict[str, Any],
    *,
    agent_loop_factory: "AgentLoopFactory | None" = None,
) -> dict[str, Any]:
    """Completion provider for slash names; returns V2 skill specs when engine == 'v2'."""
    specs = _v2_slash_specs(agent_loop_factory)
    if not specs:
        return {"items": [], "replace_from": 1}
    prefix = str(params.get("prefix") or params.get("query") or "").lstrip("/").strip().lower()
    items = []
    for spec in specs:
        if prefix and not spec.name.lower().startswith(prefix):
            continue
        items.append(
            {
                "name": f"/{spec.name}",
                "kind": spec.kind,
                "description": spec.description,
                "scope": spec.scope,
                "ambiguous": spec.ambiguous,
                "disambiguated_names": list(spec.disambiguated_names),
            }
        )
    return {"items": items, "replace_from": 1}


async def complete_path(params: dict[str, Any]) -> dict[str, Any]:
    """No-op completion provider for filesystem paths.

    Same rationale as :func:`complete_slash`: no suggestions, no toast spam.
    """
    return {"items": []}


def register_slash_routing_methods(
    dispatcher: "Dispatcher",
    *,
    confirm_broker: "ConfirmBroker | None" = None,
    agent_loop_factory: "AgentLoopFactory | None" = None,
) -> None:
    """Register all four slash routing handlers."""

    async def _slash_exec(params: dict[str, Any]) -> dict[str, Any]:
        return await slash_exec(
            params,
            confirm_broker=confirm_broker,
            agent_loop_factory=agent_loop_factory,
        )

    async def _complete_slash(params: dict[str, Any]) -> dict[str, Any]:
        return await complete_slash(params, agent_loop_factory=agent_loop_factory)

    dispatcher.register("slash.exec", _slash_exec)
    dispatcher.register("session.status", session_status)
    dispatcher.register("complete.slash", _complete_slash)
    dispatcher.register("complete.path", complete_path)


__all__ = [
    "complete_path",
    "complete_slash",
    "register_slash_routing_methods",
    "session_status",
    "slash_exec",
]
