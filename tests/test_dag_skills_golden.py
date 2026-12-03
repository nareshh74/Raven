"""Phase 0a golden characterization of ``raven/agent/subagent/dag_skills.py`` (legacy).

Complements ``tests/test_subagent_dag_skills.py`` by pinning lookup edge cases
and the exact section text, so a later skill kernel must reproduce them.
HLD: docs/design/skill-kernel-v2-hld.md DD-5 (Phase 0a).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from raven.agent.subagent import dag_skills as ds
from raven.agent.subagent.dag_graph import parse_dag_spec
from raven.agent.subagent.prompt_capabilities import AgentCapabilities


@dataclass
class _Skill:
    name: str
    description: str
    path: Path
    content: str
    source: str = "workspace"
    requires: dict = field(default_factory=dict)


class _Catalog:
    def __init__(self, *skills: _Skill) -> None:
        self._skills = list(skills)

    def list_all(self) -> list[_Skill]:
        return list(self._skills)


class _RegistryHolder:
    """A ``LocalSkillCatalog`` shape: entries hang off ``.registry``."""

    def __init__(self, *skills: _Skill) -> None:
        self.registry = _Catalog(*skills)


def _cat() -> _Catalog:
    return _Catalog(
        _Skill("a", "desc a", Path("/w/a/SKILL.md"), "BODY-A"),
        _Skill("b", "desc b", Path("/w/b/SKILL.md"), "BODY-B", requires={"tools": ["run_subagent_dag"]}),
    )


def _spec(skills):
    node = {"id": "n", "subagent": "coder", "prompt_template": "go", "node_summary": "s", "depends_on": []}
    if skills is not None:
        node["skills"] = skills
    return parse_dag_spec({"task_summary": "t", "nodes": [node]})


_CAPS = {"coder": AgentCapabilities(injectable_skills=False)}


def test_constants_pinned() -> None:
    assert ds.HEADING == "## Skills for this step"
    assert ds.SKILLS_DIR == ".raven/skills"
    assert ds.SECTION_CAP == 16000
    assert ds.SKILL_BODY_CAP == 6000
    assert ds.NONE == f"{ds.HEADING}\n\nThis step uses no skills. Do not reach for your own catalog."


def test_valid_name_exact_section_layout() -> None:
    text, problems = ds.skills_section(["a"], _cat())
    assert problems == []
    assert text == (
        f"{ds.HEADING}\n\n{ds.LEAD}\n\n<skills>\n  <skill>\n    <name>a</name>\n"
        f"    <description>desc a</description>\n    <location>{Path('/w/a/SKILL.md')}</location>\n"
        "  </skill>\n</skills>"
    )


def test_qualified_id_resolves_by_last_segment_same_as_bare_name() -> None:
    assert ds.skills_section(["local/a"], _cat()) == ds.skills_section(["a"], _cat())


def test_duplicate_names_listed_once() -> None:
    text, _ = ds.skills_section(["a", "a"], _cat())
    assert text.count("<name>a</name>") == 1


def test_lookup_is_case_sensitive() -> None:
    text, problems = ds.skills_section(["A"], _cat())
    assert text == ""
    assert problems == ["skill 'A' is not on this machine's catalog"]


def test_unknown_name_reported_known_name_kept() -> None:
    text, problems = ds.skills_section(["zz", "a"], _cat())
    assert "<name>a</name>" in text
    assert problems == ["skill 'zz' is not on this machine's catalog"]


def test_empty_list_yields_empty_section_no_problems() -> None:
    assert ds.skills_section([], _cat()) == ("", [])


def test_skill_needing_orchestration_tool_is_withheld_with_notice() -> None:
    text, problems = ds.skills_section(["b"], _cat())
    assert text == ""
    assert problems == [
        "skill 'b' needs a tool no sub-agent is given (run_subagent_dag) and was left out of this step"
    ]


def test_quote_bodies_inlines_body_under_h3() -> None:
    text, problems = ds.skills_section(["a"], _cat(), quote_bodies=True)
    assert problems == []
    assert text.startswith(f"{ds.HEADING}\n\n{ds.LEAD_QUOTED}\n\n### a\n\ndesc a\n\nFile: ")
    assert text.endswith("BODY-A")


def test_catalog_with_registry_attribute_is_accepted() -> None:
    holder = _RegistryHolder(_Skill("a", "desc a", Path("/w/a/SKILL.md"), "BODY-A"))
    assert ds.skills_section(["a"], holder) == ds.skills_section(["a"], _cat())


def test_fold_unknown_skills_none_leaves_prompt_untouched() -> None:
    spec = _spec(None)
    folded, notices = ds.fold_skills(spec, _CAPS, _cat())
    assert folded is spec
    assert notices == []


def test_fold_empty_list_appends_none_section() -> None:
    folded, notices = ds.fold_skills(_spec([]), _CAPS, _cat())
    assert notices == []
    assert folded.nodes[0].prompt_template == f"go\n\n{ds.NONE}\n"


def test_fold_unknown_name_notice_names_node_and_agent_and_leaves_prompt() -> None:
    spec = _spec(["zz"])
    folded, notices = ds.fold_skills(spec, _CAPS, _cat())
    assert folded.nodes[0].prompt_template == "go"
    assert notices == [
        "node 'n' (agent 'coder'): skill 'zz' is not on this machine's catalog"
    ]


def test_fold_valid_name_appends_menu_after_prompt() -> None:
    folded, notices = ds.fold_skills(_spec(["a"]), _CAPS, _cat())
    assert notices == []
    prompt = folded.nodes[0].prompt_template
    assert prompt.startswith("go\n\n" + ds.HEADING)
    assert prompt.endswith("</skills>\n")


def test_fold_skips_injectable_agent_and_unknown_agent() -> None:
    spec = _spec(["a"])
    assert ds.fold_skills(spec, {"coder": AgentCapabilities(injectable_skills=True)}, _cat())[0] is spec
    assert ds.fold_skills(spec, {}, _cat())[0] is spec
