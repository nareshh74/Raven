"""Core contracts for skill activation engines."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, runtime_checkable

SKILL_ENGINE_API_VERSION = 1
logger = logging.getLogger(__name__)

SkillScope = Literal["project", "user", "universal", "builtin", "external_mcp", "skillpack"]
SkillTrust = Literal["trusted_local", "builtin", "untrusted_external"]
SkillClass = Literal["mandatory", "session_start", "explicit", "auto", "on_demand"]
SurfaceName = Literal["tui", "web_gateway", "rpc", "acp", "subagent_loop", "cli"]
ResolutionAction = Literal["continue", "transform", "handled", "error"]
DeliveryMode = Literal["in_process_system_prefix", "native_preload", "materialized_bundle_copy", "acp_dedup_handoff", "unsupported"]


@dataclass(frozen=True)
class SlashCommandSpec:
    name: str
    kind: Literal["builtin", "skill", "plugin"]
    description: str
    scope: SkillScope | None = None
    ambiguous: bool = False
    disambiguated_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillRef:
    slug: str
    scope: SkillScope | None = None
    pinned_hash: str | None = None

    @property
    def canonical_id(self) -> str:
        return f"{self.scope}/{self.slug}" if self.scope else self.slug


@dataclass(frozen=True)
class SkillDescriptor:
    skill_id: str
    slug: str
    scope: SkillScope
    scope_priority: int
    trust: SkillTrust
    name: str
    description: str
    base_dir: Path
    skill_md_path: Path
    content_hash: str
    body_tokens_est: int
    meta_tokens_est: int
    disable_model_invocation: bool = False
    always_enabled: bool = False
    priority: int = 100
    conflicts: tuple[str, ...] = ()
    globs: tuple[str, ...] = ()
    requires_toolsets: tuple[str, ...] = ()
    allowed_tools: tuple[str, ...] = ()
    context_mode: Literal["inline", "fork"] = "inline"
    frontmatter_warnings: tuple[str, ...] = ()
    supporting_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class InputResolution:
    action: ResolutionAction
    surface: SurfaceName
    original_text: str
    remainder_text: str
    explicit_skills: tuple[SkillRef, ...] = ()
    builtin_command: str | None = None
    handled_response: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    disambiguation_choices: tuple[str, ...] = ()


def resolution_to_wire(res: InputResolution) -> dict[str, Any]:
    return {
        "action": res.action,
        "surface": res.surface,
        "original_text": res.original_text,
        "remainder_text": res.remainder_text,
        "explicit_skills": [
            {"slug": r.slug, "scope": r.scope, "pinned_hash": r.pinned_hash} for r in res.explicit_skills
        ],
        "builtin_command": res.builtin_command,
        "handled_response": res.handled_response,
        "error_code": res.error_code,
        "error_message": res.error_message,
        "disambiguation_choices": list(res.disambiguation_choices),
    }


def resolution_from_wire(data: dict[str, Any]) -> InputResolution:
    return InputResolution(
        action=data["action"],
        surface=data["surface"],
        original_text=data["original_text"],
        remainder_text=data["remainder_text"],
        explicit_skills=tuple(SkillRef(**r) for r in data.get("explicit_skills") or ()),
        builtin_command=data.get("builtin_command"),
        handled_response=data.get("handled_response"),
        error_code=data.get("error_code"),
        error_message=data.get("error_message"),
        disambiguation_choices=tuple(data.get("disambiguation_choices") or ()),
    )


@dataclass(frozen=True)
class ActivationLedgerEntry:
    skill_id: str
    content_hash: str
    activated_turn: int
    last_anchored_turn: int
    activation_class: SkillClass
    token_cost: int
    loaded_sections: tuple[str, ...] | Literal["FULL"] = "FULL"
    resident_in_context: bool = True
    delivered_in_session: bool = True


@dataclass(frozen=True)
class SkillDeltaItem:
    skill_id: str
    mode: Literal["full_body", "section_body", "anchor_reminder", "candidate_hint", "catalog_delta_note", "overflow_warning"]
    content_hash: str
    rendered_text: str
    token_cost: int
    base_dir: str | None = None
    supporting_files_sample: tuple[str, ...] = ()
    injection_source: Literal["session_start", "explicit_slash", "deterministic_trigger", "decision_model", "read_skill", "compaction_restore"] = "explicit_slash"


@dataclass(frozen=True)
class SkillActivationPlan:
    engine: Literal["legacy", "v2"]
    turn_index: int
    explicit_ids: tuple[str, ...]
    auto_ids: tuple[str, ...]
    semantic_candidate_ids: tuple[str, ...] = ()
    path_advisory_ids: tuple[str, ...] = ()
    skipped_ids: tuple[str, ...] = ()
    deltas: tuple[SkillDeltaItem, ...] = ()
    ledger_updates: tuple[ActivationLedgerEntry, ...] = ()
    warnings: tuple[str, ...] = ()
    telemetry: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SubagentPreloadSpec:
    spawn_id: str
    target_runtime: str
    requested_skills: tuple[SkillRef, ...]
    resolved_skills: tuple[SkillDescriptor, ...]
    denied_skills: tuple[str, ...]
    delivery_mode: DeliveryMode
    bundle_dir: Path | None = None
    bundle_entry_file: Path | None = None
    acp_bundle_digest: str | None = None
    seed_child_tracker: bool = True
    specialist_preload_approved: bool = False
    total_tokens_est: int = 0
    preflight_error: str | None = None


def resolve_input(raw_text: str, surface: SurfaceName, ctx: Any = None) -> InputResolution:
    """Preserve legacy input until surface-specific parsing is migrated."""
    return InputResolution(
        action="continue",
        surface=surface,
        original_text=raw_text,
        remainder_text=raw_text,
    )


@runtime_checkable
class SkillActivation(Protocol):
    """Narrow seam for legacy and plugin-provided skill engines."""

    api_version: int

    def resolve_input(self, raw_text: str, surface: SurfaceName, ctx: Any) -> InputResolution: ...

    def build_startup_catalog(self, ctx: Any) -> Any: ...

    def plan_turn_fast(self, resolution: InputResolution, ctx: Any, *, read_only: bool = False) -> SkillActivationPlan: ...

    async def plan_turn_semantic(self, base_plan: SkillActivationPlan, resolution: InputResolution, ctx: Any, *, read_only: bool = False) -> SkillActivationPlan: ...

    def plan_spawn(self, request: SpawnSkillRequest, ctx: Any) -> SubagentPreloadSpec: ...


@dataclass(frozen=True)
class SpawnSkillRequest:
    spawn_id: str
    target_runtime: str
    requested_skills: tuple[SkillRef, ...] = ()


class LegacySkillEngine:
    """Leave activation and rendering with the existing legacy call sites."""

    api_version = SKILL_ENGINE_API_VERSION
    resolve_input = staticmethod(resolve_input)

    def build_startup_catalog(self, ctx: Any) -> Any:
        return ctx

    def plan_turn_fast(
        self, resolution: InputResolution, ctx: Any, *, read_only: bool = False,
    ) -> SkillActivationPlan:
        return SkillActivationPlan(engine="legacy", turn_index=0, explicit_ids=(), auto_ids=())

    async def plan_turn_semantic(
        self, base_plan: SkillActivationPlan, resolution: InputResolution, ctx: Any, *, read_only: bool = False,
    ) -> SkillActivationPlan:
        return base_plan

    def plan_spawn(self, request: SpawnSkillRequest, ctx: Any) -> SubagentPreloadSpec:
        return SubagentPreloadSpec(
            request.spawn_id, request.target_runtime, request.requested_skills, (), (), "unsupported",
        )

    def route_turn(self, router: Any, message: str, **kwargs: Any) -> Any:
        return router.route(message, **kwargs)

    def build_subagent_prompt(self, builder: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        return builder(*args, **kwargs)

    def fold_skills(self, folder: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return folder(*args, **kwargs)


class RecoveryClass(StrEnum):
    PRE_COMMIT = "A"
    V2_ONLY_OBLIGATION = "B"
    DENIED_BY_POLICY = "C"
    POST_COMMIT = "D"


def recover_activation(
    failure: RecoveryClass,
    resolution: InputResolution,
    *,
    legacy: Callable[[], InputResolution],
    cleanup: Callable[[], None] | None = None,
    committed: bool = False,
    notify: Callable[[str], None] | None = None,
) -> InputResolution:
    """Apply the recovery matrix without replaying a committed operation."""
    if failure is RecoveryClass.DENIED_BY_POLICY:
        logger.warning("skill_activation_denied_by_policy surface=%s", resolution.surface)
        return replace(resolution, action="error", error_code="DENIED_BY_POLICY",
                       error_message=resolution.error_message or "Skill activation denied by policy.")
    if committed or failure is RecoveryClass.POST_COMMIT:
        if cleanup is not None:
            try:
                cleanup()
            except Exception:
                logger.exception("skill activation post-commit cleanup failed")
        return replace(resolution, action="error", error_code="POST_COMMIT_FAILURE",
                       error_message="Skill activation failed after commit; the outcome may be partial.")
    if failure is RecoveryClass.V2_ONLY_OBLIGATION:
        return replace(resolution, action="error", error_code=resolution.error_code or "V2_ONLY_OBLIGATION",
                       error_message=resolution.error_message or "This skill request requires the V2 engine.")
    if failure is RecoveryClass.PRE_COMMIT:
        logger.warning("v2_fallback_pre_commit surface=%s", resolution.surface)
        if notify is not None:
            notify("Skill activation failed before commit; continuing with the legacy engine.")
        return legacy()
    raise ValueError(f"Unknown skill activation recovery class: {failure!r}")
