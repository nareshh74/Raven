"""Tests for SkillForge mandatory universal/coding pack bootstrap caps and Tier-0 protection."""

from __future__ import annotations

import logging
from pathlib import Path

from raven.config.raven import LocalDirConfig, SkillForgeConfig
from raven.memory_engine.skill_forge.catalog import LocalSkillCatalog


def _write_skill(
    root: Path,
    name: str,
    *,
    description: str,
    inject: str = "full",
    body: str = "Concise instructions.",
    priority: int | None = None,
) -> Path:
    sdir = root / name
    sdir.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        f"name: {name}",
        f"description: {description}",
        "always: true",
        f"inject: {inject}",
    ]
    if priority is not None:
        lines.append(f"priority: {priority}")
    lines.append("---")
    lines.append("")
    lines.append(body)
    md = sdir / "SKILL.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md


def test_skillforge_config_defaults_support_mandatory_packs() -> None:
    cfg = SkillForgeConfig()
    assert cfg.bootstrap_full_body_max_tokens == 6_144
    assert cfg.static_index_max_rows == 64
    assert cfg.static_index_max_tokens == 4_096


def test_mandatory_universal_and_coding_packs_load_without_demotion_or_clipping(
    tmp_path: Path, caplog
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    univ_dir = ws / ".universal-skills"
    coding_dir = ws / ".universal-coding-skills"

    tier0_names = [
        "caveman",
        "ponytail",
        "i-have-adhd",
        "surgical-patch",
        "verify-and-stop",
        "codebase-memory-mcp",
        "trail-code",
    ]
    for idx, name in enumerate(tier0_names):
        target = univ_dir if idx < 5 else coding_dir
        _write_skill(
            target,
            name,
            description=f"Tier 0 mandatory skill {name}.",
            inject="full",
            body=f"# {name}\n\n" + ("rule sentence. " * 140),
        )

    tier1_names = [f"tier1-skill-{i:02d}" for i in range(17)]
    for idx, name in enumerate(tier1_names):
        target = univ_dir if idx < 8 else coding_dir
        _write_skill(
            target,
            name,
            description=f"Tier 1 description-only skill {name} for workflow guidance.",
            inject="description",
            body=f"# {name}\n\nDetailed workflow.",
        )

    cfg = SkillForgeConfig(
        always_max=20,
        local_dirs=[
            LocalDirConfig(path=str(univ_dir)),
            LocalDirConfig(path=str(coding_dir)),
        ],
    )
    cat = LocalSkillCatalog(
        ws,
        config=cfg,
        builtin_skills_dir=builtin,
        start_watcher=False,
    )

    with caplog.at_level(logging.WARNING):
        always = cat.get_always_skills()
        block, rendered_full_ids = cat.load_always_block_with_ids(always, max_inject=20)

    assert len(rendered_full_ids) == 7
    for name in tier0_names:
        assert any(rid.endswith(f"/{name}") or rid == name for rid in rendered_full_ids)
    for name in tier1_names:
        assert f"### Skill: {name}" in block
    assert "additional specialist skills indexed by Turn Router" not in block
    assert "demoted to high-priority routed skills" not in caplog.text


def test_universal_tier0_skills_protected_ahead_of_specialist_full_body_overflow(
    tmp_path: Path, caplog
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    univ_dir = ws / ".universal-skills"
    specialist_dir = tmp_path / "code-skills"

    for name in ("caveman", "surgical-patch", "verify-and-stop"):
        _write_skill(
            univ_dir,
            name,
            description=f"Mandatory universal {name}",
            inject="full",
            body=f"# {name}\n\n" + ("concise rule. " * 100),
            priority=0,
        )

    for i in range(5):
        _write_skill(
            specialist_dir,
            f"aa-specialist-{i:02d}",
            description=f"Specialist skill {i}",
            inject="full",
            body=f"# Specialist {i}\n\n" + ("specialist text " * 550),
            priority=99,
        )

    cfg = SkillForgeConfig(
        always_max=20,
        local_dirs=[
            LocalDirConfig(path=str(specialist_dir)),
            LocalDirConfig(path=str(univ_dir)),
        ],
    )
    cat = LocalSkillCatalog(
        ws,
        config=cfg,
        builtin_skills_dir=builtin,
        start_watcher=False,
    )

    with caplog.at_level(logging.WARNING):
        always = cat.get_always_skills()
        block, rendered_full_ids = cat.load_always_block_with_ids(
            always,
            max_inject=20,
            full_body_max_tokens=2_200,
        )

    for name in ("caveman", "surgical-patch", "verify-and-stop"):
        assert any(
            rid.endswith(f"/{name}") or rid == name for rid in rendered_full_ids
        ), f"Tier-0 universal skill {name} was evicted: {rendered_full_ids}"
    assert "demoted to high-priority routed skills" in caplog.text
    assert "### Skill: caveman" in block
