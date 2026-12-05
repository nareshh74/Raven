"""Process-wide read-only gate for config/secret mutations (HLD SG-3).

A standby instance shares ``~/.raven`` with the active one and must not write
it. ``RAVEN_CONFIG_READONLY=1`` sets the initial state; ``set_config_readonly``
flips it at runtime (standby role, ``gateway.demote``). Reads are never gated.
"""

from __future__ import annotations

from raven.config.write_gate import (  # noqa: F401
    ConfigReadOnlyError,
    config_readonly,
    require_config_writable,
    set_config_readonly,
)

READONLY_ENV = "RAVEN_CONFIG_READONLY"


def is_config_readonly() -> bool:
    return config_readonly()
