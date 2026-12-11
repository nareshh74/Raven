"""Exercise recovery across real lane-lock handoff and retained-epoch rollback."""

import asyncio
from types import SimpleNamespace

import pytest

from raven.gateway import lock
from raven.gateway.lifecycle import GatewayLifecycle
from raven.gateway.session_resume import ActiveTurnStore, pause_session_resume, schedule_session_resume, stop_session_recovery
from raven.session.manager import SessionManager
from raven.spine import ChatType, Origin, Source, TurnRequest


@pytest.mark.asyncio
@pytest.mark.parametrize("safe_abort", [False, True])
async def test_recovery_follows_lock_owner_and_fresh_activation(tmp_path, monkeypatch, safe_abort):
    from raven.config.readonly import set_config_readonly
    from raven.proactive_engine.schedulers import tick_ledger

    monkeypatch.setenv("RAVEN_LANE_DIR", str(tmp_path / "lane"))
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "slot"))
    monkeypatch.delenv("RAVEN_LANE_CLASS", raising=False)
    monkeypatch.delenv("RAVEN_STATE_MODE", raising=False)
    monkeypatch.delenv("RAVEN_CONFIG_READONLY", raising=False)
    monkeypatch.delenv("RAVEN_GATEWAY_ROLE", raising=False)
    set_config_readonly(None)
    tick_ledger.reset_for_tests()
    manager = SessionManager(tmp_path / "workspace")
    session = manager.get_or_create("tui:c")
    session.record({"role": "user", "content": "Finish the task"})
    manager.save(session)
    agent = SimpleNamespace(sessions=manager, _live_config=SimpleNamespace(get=lambda key: "balanced"))
    config = SimpleNamespace(sessions=SimpleNamespace(auto_resume=True))
    submitted = []
    quiescent = not safe_abort

    async def quiesce(grace):
        assert grace >= 30
        return quiescent

    async def activate():
        await schedule_session_resume(
            agent, submitted.append, lifecycle=current, config=config, is_lane_busy=lambda key: False,
        )

    async def detach():
        # Admitted turns keep fenced writes until they quiesce; only recovery stops here.
        assert current.activation_token and current.handle is not None
        await stop_session_recovery(agent)

    async def drain():
        assert not current.activation_token and current.handle is not None
        await pause_session_resume(agent, epoch=current.epoch)

    def lifecycle(role):
        return GatewayLifecycle(
            role=role, handle=lock.acquire(now=1) if role == "active" else None,
            snapshot=lambda: {"active_turns": 0}, roots=lambda: [tmp_path / "lane"],
            quiesce=quiesce, activate=activate, detach=detach, drain=drain,
        )

    blue, green = lifecycle("active"), lifecycle("standby")
    current = blue
    token, epoch = blue.activation_token, blue.epoch
    store = ActiveTurnStore(
        tmp_path / "lane" / "active_turns", activation_token=token,
        is_owner=lambda: blue.handle is not None and blue.activation_token == token,
    )
    agent._active_turn_store = store
    store.write_running(TurnRequest(
        origin=Origin.USER, source=Source("tui", "c", "u", ChatType.DM, surface="web"),
        conversation="tui:c", text="Finish the task", turn_id="turn-1",
    ))
    try:
        await schedule_session_resume(
            agent, submitted.append, lifecycle=green, config=config, is_lane_busy=lambda key: False,
        )
        assert agent._active_turn_store is store and not submitted
        down = await blue.demote()
        assert down["ok"] is (not safe_abort)
        # A refused demote leaves in-flight turns their fenced writes; a completed one revokes them.
        assert store.owns() is safe_abort and bool(blue.activation_token) is safe_abort
        if not safe_abort:
            with pytest.raises(RuntimeError, match="ownership"):
                await store.io(store.delete, "tui:c")
        current = blue if safe_abort else green
        assert (await current.promote())["ok"]
        assert current.activation_token and (safe_abort or current.activation_token != token)
        assert current.epoch == epoch + (0 if safe_abort else 1)
        await asyncio.wait_for(agent._active_turn_store.worker, 30)
        assert len(submitted) == 1 and submitted[0].resume_continuation
        assert sum(row["role"] == "user" for row in manager.get_or_create("tui:c").messages) == 1
        quiescent = True
        assert (await current.demote())["ok"]
    finally:
        await pause_session_resume(agent, epoch=current.epoch)
        blue.close()
        green.close()
        set_config_readonly(None)
        import os

        os.environ.pop("RAVEN_GATEWAY_ROLE", None)
        tick_ledger.reset_for_tests()
        from raven.acp_client import remote

        remote.staying()
