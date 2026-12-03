"""The ``model.options`` provider-row cache, and the litellm per-slug memo behind it."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from raven.providers import common_models
from raven.providers.common_models import litellm_models_for
from raven.rpc.methods import model as m


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("raven.home._current_config_path", None)
    for name in ("CHATGPT_TOKEN_DIR", "GITHUB_COPILOT_TOKEN_DIR", "MINIMAX_OAUTH_TOKEN_DIR"):
        monkeypatch.delenv(name, raising=False)
    m.invalidate_entries_cache()
    return tmp_path


def _write_config(home: Path, payload: dict) -> Path:
    path = home / ".raven" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# -- litellm_models_for ------------------------------------------------------


def test_custom_is_instant_and_empty() -> None:
    t = time.perf_counter()
    assert litellm_models_for("custom") == []
    assert time.perf_counter() - t < 0.05


def test_a_slug_is_memoised_and_a_caller_cannot_edit_the_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    index = {"openai": ("openai/gpt-x",)}
    monkeypatch.setattr(common_models, "_litellm_chat_models_by_provider", lambda: index)
    monkeypatch.setattr(common_models, "_memo_index", None)
    common_models._litellm_models_cache.clear()
    calls: list[str] = []
    real = common_models._litellm_models_for
    monkeypatch.setattr(common_models, "_litellm_models_for", lambda slug: calls.append(slug) or real(slug))

    first = litellm_models_for("openai")
    first.append("junk")
    second = litellm_models_for("openai")

    assert "junk" not in second and second
    assert calls == ["openai"]  # the second call came from the memo


def test_the_memo_is_dropped_when_the_catalogue_index_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    holder = {"index": {"openai": ("openai/old",)}}
    monkeypatch.setattr(common_models, "_litellm_chat_models_by_provider", lambda: holder["index"])
    monkeypatch.setattr(common_models, "_memo_index", None)
    common_models._litellm_models_cache.clear()

    before = litellm_models_for("openai")
    holder["index"] = {"openai": ("openai/new",)}  # what cache_clear() followed by a rebuild produces
    after = litellm_models_for("openai")

    assert before != after and all("new" in x for x in after)


# -- the provider-row cache --------------------------------------------------


def test_the_fingerprint_follows_the_config_the_served_cache_and_a_credential_file(home: Path) -> None:
    from raven.config.update_providers import oauth_credential_files
    from raven.providers.served_models import cache_path

    empty = m._config_fingerprint()
    cfg = _write_config(home, {"providers": {}})
    with_cfg = m._config_fingerprint()
    assert with_cfg != empty

    cfg.write_text(json.dumps({"providers": {"openrouter": {"apiKey": "sk"}}}), encoding="utf-8")
    assert m._config_fingerprint() != with_cfg

    before = m._config_fingerprint()
    cache_path().parent.mkdir(parents=True, exist_ok=True)
    cache_path().write_text("{}", encoding="utf-8")
    assert m._config_fingerprint() != before  # served-models.json alone moves it

    before = m._config_fingerprint()
    token = oauth_credential_files("github_copilot")[0]
    token.parent.mkdir(parents=True, exist_ok=True)
    token.write_text("t", encoding="utf-8")
    assert m._config_fingerprint() != before  # a sign-in finishing in the background moves it


def test_two_homes_without_a_config_file_do_not_share_a_fingerprint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("raven.home._current_config_path", None)
    prints = []
    for name in ("a", "b"):
        monkeypatch.setattr(Path, "home", lambda name=name: tmp_path / name)
        prints.append(m._config_fingerprint())
    assert prints[0] != prints[1]


def test_a_credential_in_the_environment_moves_the_fingerprint(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = m._config_fingerprint()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-new")
    assert m._config_fingerprint() != before


def test_rows_are_served_from_the_cache_until_the_config_changes(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []

    async def build(current_provider):
        calls.append(current_provider)
        return [{"name": "x", "models": [len(calls)]}]

    monkeypatch.setattr(m, "_build_entries_off_loop", build)
    cfg = _write_config(home, {"providers": {}})

    async def run() -> None:
        a = await m._entries_off_loop("p")
        a[0]["models"].append("junk")  # mutating a result must not poison the cache
        assert await m._entries_off_loop("p") == [{"name": "x", "models": [1]}]
        assert len(calls) == 1
        cfg.write_text(json.dumps({"providers": {"openrouter": {"apiKey": "k"}}}), encoding="utf-8")
        assert await m._entries_off_loop("p") == [{"name": "x", "models": [2]}]
        assert len(calls) == 2

    asyncio.run(run())


def test_a_build_that_rewrites_the_served_cache_still_leaves_the_next_call_a_hit(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cold build touches served-models.json; the very next call must not rebuild."""
    from raven.providers.served_models import cache_path

    builds = 0

    async def build(current_provider):
        nonlocal builds
        builds += 1
        cache_path().parent.mkdir(parents=True, exist_ok=True)
        cache_path().write_text(json.dumps({"n": builds}), encoding="utf-8")  # new mtime and size
        return [{"name": "x"}]

    monkeypatch.setattr(m, "_build_entries_off_loop", build)

    async def run() -> None:
        await m._entries_off_loop("p")
        await m._entries_off_loop("p")
        await m._entries_off_loop("p")

    asyncio.run(run())
    assert builds == 1


@pytest.mark.parametrize(
    "handler",
    [
        "model_check_key",
        "model_fetch_models",
        "model_oauth_login",
        "model_set_protocol",
        "model_save_key",
        "model_disconnect",
        "model_add_model",
        "model_add_models",
        "model_set_fields",
        "model_remove_model",
        "model_add_endpoint",
        "model_remove_endpoint",
    ],
)
def test_every_mutating_handler_clears_the_cache(home: Path, handler: str) -> None:
    m._entries_cache[("k",)] = (time.monotonic(), [])
    with pytest.raises(Exception):
        asyncio.run(getattr(m, handler)({}))  # invalid params: it fails, and must still clear
    assert not m._entries_cache


def test_the_cache_is_not_stored_when_a_write_lands_while_it_builds(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def build(current_provider):
        m.invalidate_entries_cache()  # a mutation arrives mid-build
        return [{"name": "stale"}]

    monkeypatch.setattr(m, "_build_entries_off_loop", build)
    asyncio.run(m._entries_off_loop("p"))
    assert not m._entries_cache


def test_an_outside_config_edit_during_a_build_is_not_cached(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _write_config(home, {"providers": {}})
    builds = 0

    async def build(current_provider):
        nonlocal builds
        builds += 1
        if builds == 1:  # an external editor saves the config mid-build
            cfg.write_text(json.dumps({"providers": {"openrouter": {"apiKey": "new"}}}), encoding="utf-8")
        return [{"name": f"b{builds}"}]

    monkeypatch.setattr(m, "_build_entries_off_loop", build)

    async def run() -> None:
        await m._entries_off_loop("p")
        assert not m._entries_cache  # stale rows were not stored
        assert await m._entries_off_loop("p") == [{"name": "b2"}]  # so the next call rebuilds
        assert await m._entries_off_loop("p") == [{"name": "b2"}] and builds == 2

    asyncio.run(run())


def test_the_row_cache_is_bounded(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def build(current_provider):
        return [{"name": str(current_provider)}]

    monkeypatch.setattr(m, "_build_entries_off_loop", build)

    async def run() -> None:
        for i in range(m._ENTRIES_MAX * 3):
            await m._entries_off_loop(f"p{i}")

    asyncio.run(run())
    assert len(m._entries_cache) <= m._ENTRIES_MAX


def test_cached_output_equals_uncached_output(home: Path) -> None:
    _write_config(home, {"providers": {"openrouter": {"apiKey": "sk-or"}}})

    async def run() -> None:
        cold = await m._entries_off_loop("openrouter")
        warm = await m._entries_off_loop("openrouter")
        assert warm == cold
        m.invalidate_entries_cache()
        assert await m._entries_off_loop("openrouter") == cold

    asyncio.run(run())


def test_env_the_build_sets_itself_does_not_block_caching_but_an_api_key_edit_does(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    builds = 0

    async def build(current_provider):
        nonlocal builds
        builds += 1
        os.environ["TIKTOKEN_CACHE_DIR"] = str(home / "tk")  # what a cold build does
        os.environ["CHATGPT_TOKEN_DIR"] = str(home / "cg")
        if builds == 2:
            os.environ["OPENROUTER_API_KEY"] = "edited-mid-build"
        return [{"name": "x"}]

    monkeypatch.setattr(m, "_build_entries_off_loop", build)
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    async def run() -> None:
        await m._entries_off_loop("p")
        await m._entries_off_loop("p")
        assert builds == 1  # warm call hits
        m.invalidate_entries_cache()
        await m._entries_off_loop("p")
        assert not m._entries_cache  # a real key edit mid-build is not cached

    try:
        asyncio.run(run())
    finally:
        for k in ("TIKTOKEN_CACHE_DIR", "CHATGPT_TOKEN_DIR", "OPENROUTER_API_KEY"):
            os.environ.pop(k, None)
