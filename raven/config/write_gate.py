"""Gate shared configuration and credential writes without gating runtime state."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, TypeVar

from raven.utils import atomic_io

T = TypeVar("T")
_TRUTHY = {"1", "true", "yes", "on"}


class ConfigReadOnlyError(RuntimeError):
    """A configuration or credential mutation was refused on this instance."""


# None = defer to env; True = force read-only; False = force writable.
_override: bool | None = None


def set_config_readonly(value: bool | None) -> None:
    """In-process override; never mutates ``RAVEN_CONFIG_READONLY``."""
    global _override
    _override = value


def config_readonly() -> bool:
    """Read the current process gate, including a standby gateway role."""
    if _override is not None:
        return _override
    return (
        os.environ.get("RAVEN_CONFIG_READONLY", "").strip().lower() in _TRUTHY
        or os.environ.get("RAVEN_GATEWAY_ROLE", "").strip().lower() == "standby"
    )


def require_config_writable(what: str = "config") -> None:
    """Refuse a shared configuration or credential mutation before side effects."""
    if config_readonly():
        raise ConfigReadOnlyError(f"Refusing to modify {what}: this instance is read-only (standby).")


def set_gateway_role(role: str) -> None:
    """Publish a gateway role and lift the standby write gate on activation."""
    if role not in {"active", "standby"}:
        raise ValueError(f"Unknown gateway role: {role!r}")
    os.environ["RAVEN_GATEWAY_ROLE"] = role
    set_config_readonly(True if role == "standby" else None)


def atomic_replace(
    path: Path,
    data: str,
    *,
    mode: int | None = None,
    newline: str | None = None,
    like: Path | None = None,
) -> None:
    """Replace a configuration file only while this instance is writable."""
    require_config_writable(str(path))
    atomic_io.atomic_replace(path, data, mode=mode, newline=newline, like=like)


def atomic_update(
    path: Path, update: Callable[[str | None], tuple[str | None, T]], *, mode: int | None = None
) -> T:
    """Run a configuration transaction only while this instance is writable."""
    require_config_writable(str(path))
    return atomic_io.atomic_update(path, update, mode=mode)
