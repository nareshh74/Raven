"""Shared dataclasses for SkillForge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SkillMeta:
    """Metadata for a skill — body is loaded separately via SkillRegistry.get_body()."""

    id: str
    """Unique skill identifier."""

    name: str
    """Skill name, as its SKILL.md frontmatter declares it.

    The directory name only when that field is absent, so this is a display
    label the skill chooses and not a path component: anything building a path
    out of it lets the skill file decide where that path goes.
    """

    description: str
    """One-line description shown to the LLM."""

    path: Path
    """Absolute path to SKILL.md."""

    content: str
    """SKILL.md body content (excluding name and description)."""

    source: str
    """Physical origin: ``workspace`` / ``builtin`` / ``everos`` / ``mirror/*`` etc."""

    always: bool = False
    """Whether to force-inject into the system prompt every turn."""

    inject: str = "full"
    """How an ``always`` skill occupies the prompt: ``full`` body, or
    ``description`` (a digest entry pointing at SKILL.md). Ignored when
    ``always`` is false — routed skills always arrive as full bodies."""

    requires: dict = field(default_factory=dict)
    """Dependency declarations: ``{"bins": [...], "env": [...]}``."""

    raw_frontmatter: dict = field(default_factory=dict)
    """Full original frontmatter, kept for downstream consumers."""

    triggers: tuple[str, ...] = ()
    """Literal case-insensitive phrases that trigger high-confidence routing."""

    keywords: tuple[str, ...] = ()
    """Extra lexical tokens for BM25 ranking (not auto-load triggers alone)."""

    paths: tuple[str, ...] = ()
    """Workspace-relative glob patterns scoping implicit activation."""

    specialists: tuple[str, ...] = ()
    """Optional specialist ID allowlist; empty means all allowed by localDirs."""

    priority: int = 0
    """Tie-breaker for bootstrap/index ordering (higher ranks earlier)."""

    always_apply: bool = False
    """Opt-in bootstrap full-load request, subject to bootstrap budget."""

    disable_model_invocation: bool = False
    """When True, manual /skill or hard gate only; excluded from implicit routing."""

    headings: tuple[str, ...] = ()
    """Extracted Markdown H1-H3 headings (capped at ~40 tokens) for BM25 indexing."""

    content_digest: str = ""
    """SHA-256 hex digest of SKILL.md content."""


@dataclass
class ScoredSkill:
    """A retrieval hit (name + score + source)."""

    name: str
    """Skill name."""

    score: float
    """Relevance score; higher means more relevant."""

    source: str = ""
    """Physical origin, aligned with SkillMeta.source. Empty string kept for backward compatibility."""
