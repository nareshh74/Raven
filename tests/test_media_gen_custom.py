"""``provider: custom`` for the speech and video tools: validation, choices, and
routing to ``providers.custom``'s address and key."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from raven.agent.tools import media_gen as media_gen_module
from raven.agent.tools.media_gen import SpeechGenerateTool, VideoGenerateTool
from raven.config.schema import Config, MediaGenConfig, SpeechToolConfig
from raven.rpc.methods.console import _chk_media_provider, _SETTINGS_SIMPLE_KEYS
from raven.rpc.methods.console import ConfigValidationError

BASE = "http://gw.local:9000/v1"


def _serve(monkeypatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def record(request):
        seen.append(request)
        return handler(request)

    real = httpx.AsyncClient
    transport = httpx.MockTransport(record)
    monkeypatch.setattr(media_gen_module.httpx, "AsyncClient", lambda *_a, **_k: real(transport=transport))
    return seen


def _borrowed(kind: str):
    cfg = Config.model_validate(
        {
            "providers": {"custom": {"apiBase": BASE, "apiKey": "ck"}},
            "tools": {"media": {kind: {"provider": "custom", "model": "m1"}}},
        }
    )
    return getattr(cfg.effective_media_config(), kind)


def test_speech_section_takes_provider_and_borrows_custom_connection() -> None:
    assert MediaGenConfig().speech.provider == ""
    assert isinstance(MediaGenConfig().speech, SpeechToolConfig)
    s = _borrowed("speech")
    assert (s.api_base, s.api_key) == (BASE, "ck")


def test_video_section_borrows_custom_connection() -> None:
    v = _borrowed("video")
    assert (v.api_base, v.api_key) == (BASE, "ck")


@pytest.mark.parametrize("kind", ["speech", "video"])
def test_provider_validator_accepts_custom_and_empty_only_serving(kind) -> None:
    chk = _chk_media_provider(kind)
    assert chk("custom") == "custom" and chk("") == ""
    with pytest.raises(ConfigValidationError):
        chk("anthropic")
    assert f"tools.media.{kind}.provider" in _SETTINGS_SIMPLE_KEYS


@pytest.mark.parametrize("kind", ["speech", "video"])
def test_raven_config_offers_custom_choice(kind) -> None:
    from raven.config.self_surface import find

    setting, _ = find(f"tools.media.{kind}.provider")
    assert "custom" in setting.choices and "" in setting.choices


async def test_speech_custom_posts_audio_speech_with_bearer(monkeypatch, tmp_path) -> None:
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, content=b"AUDIO"))
    tool = SpeechGenerateTool(_borrowed("speech"), workspace=tmp_path)
    out = json.loads(await tool.execute(text="hi", voice="nova", format="mp3"))
    req = seen[0]
    assert str(req.url) == f"{BASE}/audio/speech" and req.headers["authorization"] == "Bearer ck"
    assert json.loads(req.content) == {"model": "m1", "input": "hi", "voice": "nova", "response_format": "mp3"}
    assert out["success"] and out["format"] == "mp3"
    assert open(out["path"], "rb").read() == b"AUDIO"


async def test_speech_custom_without_key_is_refused(monkeypatch, tmp_path) -> None:
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, content=b"A"))
    cfg = SimpleNamespace(provider="custom", api_base=BASE, api_key="", model="m1", extra_headers={})
    out = json.loads(await SpeechGenerateTool(cfg, workspace=tmp_path).execute(text="x"))
    assert "no API key" in out["error"] and seen == []


async def test_video_custom_submits_and_polls_on_custom_base(monkeypatch, tmp_path) -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        if r.method == "POST":
            return httpx.Response(200, json={"id": "j1"})
        if r.url.path.endswith("/videos/j1"):
            return httpx.Response(200, json={"status": "completed", "unsigned_urls": ["data:video/mp4;base64,AAAA"]})
        return httpx.Response(404)

    seen = _serve(monkeypatch, handler)
    tool = VideoGenerateTool(_borrowed("video"), workspace=tmp_path)
    monkeypatch.setattr(tool, "_POLL_INTERVAL_S", 0)
    out = json.loads(await tool.execute(prompt="cat"))
    assert seen[0].url == httpx.URL(f"{BASE}/videos") and seen[0].headers["authorization"] == "Bearer ck"
    assert json.loads(seen[0].content)["model"] == "m1"
    assert out.get("success"), out
