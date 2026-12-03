"""Phase 0a characterization of how each surface treats ``/skill-name`` (legacy).

HLD P1: surfaces disagree on what a slash skill reference means. Each test pins
one surface as it is today; a later phase flips them deliberately.
Surfaces: (1) RPC/WS ``command.dispatch`` + ``slash.exec``, (2) CLI ``raven skill``,
(3) channel/agent-loop inbound text, (4) gateway linked-chat / ACP host verbs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from raven.agent.skills.router import extract_explicit_skill_refs
from raven.rpc.methods.command_dispatch import command_dispatch
from raven.rpc.methods.slash_routing import slash_exec


class _Registry:
    def __init__(self, bodies: dict[str, str]) -> None:
        self._b = bodies

    def get(self, name: str):
        return SimpleNamespace(name=name) if name in self._b else None

    def list_all(self):
        return [SimpleNamespace(name=n) for n in self._b]

    def get_body(self, name: str) -> str:
        return self._b[name]


def _loop(bodies: dict[str, str]):
    skills = SimpleNamespace(registry=_Registry(bodies))
    return lambda: SimpleNamespace(context=SimpleNamespace(skills=skills))


# ---- Surface 1: RPC / WS ---------------------------------------------------


async def test_rpc_dispatch_skill_returns_body_plus_arg_as_message() -> None:
    out = await command_dispatch({"name": "Foo", "arg": "x y"}, agent_loop_factory=_loop({"Foo": "BODY"}))
    assert out == {"type": "skill", "name": "Foo", "message": "BODY\n\nx y"}


async def test_rpc_dispatch_name_match_is_case_insensitive_fallback() -> None:
    out = await command_dispatch({"name": "foo", "arg": ""}, agent_loop_factory=_loop({"Foo": "BODY"}))
    assert out["type"] == "skill" and out["name"] == "foo" and out["message"] == "BODY"


async def test_rpc_dispatch_empty_name_is_exec_hint() -> None:
    assert await command_dispatch({"name": ""}) == {"type": "exec", "output": "(empty command)"}


async def test_rpc_dispatch_without_loop_never_resolves_skill() -> None:
    out = await command_dispatch({"name": "zz-no-such-verb", "arg": ""})
    assert out["type"] == "exec"


async def test_rpc_slash_exec_has_no_skill_route_p1() -> None:
    """P1: ``slash.exec`` knows only CLI verbs, so ``/<skill>`` is 'unknown command'.

    The skill route exists only on the ``command.dispatch`` fallback.
    """
    out = await slash_exec({"command": "zz-no-such-skill"})
    assert out["output"].startswith("unknown command: /zz-no-such-skill")


async def test_rpc_slash_exec_empty_hint() -> None:
    out = await slash_exec({"command": "  "})
    assert "empty slash command" in out["output"]


# ---- Surface 2: TUI / CLI --------------------------------------------------


def test_cli_skill_group_is_management_not_invocation_p1() -> None:
    """P1: the CLI ``skill`` group manages skills; it cannot run one."""
    from raven.cli.skill_commands import skill_app

    names = sorted(c.name or c.callback.__name__ for c in skill_app.registered_commands)
    assert names == ["block", "get", "list", "remove", "unblock"]


# ---- Surface 3: channel / agent-loop inbound text --------------------------


@pytest.mark.parametrize(
    ("text", "refs"),
    [
        ("/Foo bar $baz", ("foo", "baz")),  # lowercased, '$' accepted, order kept
        ("`/code` /a /a", ("a",)),  # quoted regions ignored, deduped
        ("(/x),/y;$z", ("x", "y", "z")),
        ("see /usr/bin and a/b", ("usr",)),  # a filesystem path yields a false ref
        ("/skill foo", ("skill",)),  # no '/skill <name>' form: 'skill' is the ref
        ("", ()),
    ],
)
def test_inbound_text_explicit_refs(text: str, refs: tuple[str, ...]) -> None:
    assert extract_explicit_skill_refs(text) == refs


class _RecordingProvider:
    """Answers ``ok`` and records the messages of every model call."""

    def __init__(self) -> None:
        self.seen: list[list[dict]] = []

    async def chat_with_retry(self, **kwargs):
        from raven.contracts.llm_provider import LLMResponse

        self.seen.append([dict(m) for m in kwargs["messages"]])
        return LLMResponse(content="ok")

    def get_default_model(self) -> str:
        return "fake/model"


def _agent_loop(tmp_path, provider):
    from raven.agent.loop import AgentLoop

    loop = AgentLoop(provider=provider, workspace=tmp_path)

    async def _noop(**_kw) -> None:
        return None

    loop._start_executor = _noop
    loop._connect_mcp = _noop
    return loop


def _req(text: str):
    from raven.spine.message import ChatType, Source
    from raven.spine.turn import Origin, TurnRequest

    return TurnRequest(
        origin=Origin.USER,
        source=Source(channel="cli", chat_id="c", sender_id="u", chat_type=ChatType.DM),
        text=text,
        media=(),
    )


async def test_channel_help_is_answered_locally_without_a_model_call(tmp_path) -> None:
    provider = _RecordingProvider()
    content, _media = await _agent_loop(tmp_path, provider)._process_message(_req("/help"))
    assert "Raven commands" in content
    for verb in ("/new", "/stop", "/restart", "/help"):
        assert verb in content
    assert "/skill" not in content  # P1: the inbound help never mentions skills
    assert provider.seen == []


@pytest.mark.parametrize("text", ["/skill foo", "/zz-unknown do it"])
async def test_channel_other_slash_text_reaches_the_model_verbatim_p1(tmp_path, text: str) -> None:
    """P1: only /new and /help are owned here; any other slash text, ``/skill``
    included, goes to the model as ordinary user text (the router, not this
    dispatcher, later reads ``/name`` refs)."""
    provider = _RecordingProvider()
    content, _media = await _agent_loop(tmp_path, provider)._process_message(_req(text))
    assert content == "ok"
    assert len(provider.seen) == 1
    last_user = [m for m in provider.seen[0] if m["role"] == "user"][-1]
    assert text in str(last_user["content"])


# ---- Surface 2b: the TUI slash contract, Python RPC side -------------------
# ui-tui/src/app/createSlashHandler.ts:101-135 calls ``slash.exec`` first and
# ``command.dispatch`` only when that REJECTS. ``slash.exec`` resolves with an
# ``output`` instead of raising, so for an unknown verb (a skill name) the
# fallback never fires: the pinned P1 gap.


async def test_tui_slash_exec_resolves_instead_of_raising_for_unroutable_verbs(monkeypatch) -> None:
    from raven.rpc.errors import NotDispatchCompatibleError
    from raven.rpc.methods import slash_routing

    async def _refuse(*_a, **_k):
        raise NotDispatchCompatibleError("nope")

    monkeypatch.setattr(slash_routing, "cli_dispatch", _refuse)
    out = await slash_exec({"command": "skill foo"})
    assert "output" in out and "warning" not in out
    assert out["output"].startswith("unknown command: /skill foo")


async def test_tui_slash_exec_cli_failure_carries_warning(monkeypatch) -> None:
    from raven.rpc.methods import slash_routing

    async def _fail(*_a, **_k):
        return {"stdout": "partial", "stderr": "boom", "exit_code": 2}

    monkeypatch.setattr(slash_routing, "cli_dispatch", _fail)
    assert await slash_exec({"command": "x"}) == {"output": "partial", "warning": "boom"}


# ---- Surface 4: gateway linked chat / ACP host verbs -----------------------


def test_linked_chat_command_parsing() -> None:
    from raven.gateway.linked_chat import _command

    assert _command("/Stop@MyBot now") == "/stop"
    assert _command("hello /stop") == ""
    assert _command("   ") == ""


def test_acp_host_verbs_are_only_branch_p1() -> None:
    from raven.acp.mirasim.server import HOST_VERBS

    assert HOST_VERBS == frozenset({"branch"})


# ---- Surface 5: the real ACP server (raven/acp/methods.py) -----------------


def _acp():
    from raven.acp.methods import AcpMethods

    sent: list[dict] = []
    return AcpMethods(dispatcher=None, translator=SimpleNamespace(), emit=sent.append), sent


def test_acp_announces_five_static_verbs_and_no_skills_p1() -> None:
    from raven.acp.methods import AVAILABLE_COMMANDS

    methods, sent = _acp()
    methods._announce_commands("s1")
    update = sent[0]["params"]["update"]
    assert update["sessionUpdate"] == "available_commands_update"
    names = [c["name"] for c in update["availableCommands"]]
    assert names == ["playbook", "cron", "sentinel", "sessions", "tracing"]
    assert names == [n for n, _ in AVAILABLE_COMMANDS]
    # P1: an editor's slash menu over ACP never lists installed skills.


def test_acp_prompt_text_passes_through_unparsed() -> None:
    methods, _ = _acp()
    text, media, notes = methods._read_prompt([{"type": "text", "text": "/skill foo bar"}])
    assert (text, media, notes) == ("/skill foo bar", [], [])


def test_acp_prompt_must_be_a_block_array() -> None:
    from raven.acp.methods import AcpMethodError

    methods, _ = _acp()
    with pytest.raises(AcpMethodError):
        methods._read_prompt("/skill foo")
