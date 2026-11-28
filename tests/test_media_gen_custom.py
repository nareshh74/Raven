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
    assert chk("custom") == "custom" and chk("") == "" and chk("openrouter") == "openrouter"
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


async def test_video_custom_posts_generations_and_downloads_same_host_with_auth(monkeypatch, tmp_path) -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        if r.method == "POST":
            return httpx.Response(200, json={"created": 1, "data": [{"url": "/api/v1/media/abc", "format": "mp4"}]})
        return httpx.Response(200, content=b"VID")

    seen = _serve(monkeypatch, handler)
    cfg = _borrowed("video")
    cfg.model = "veo-free/veo"
    out = json.loads(await VideoGenerateTool(cfg, workspace=tmp_path).execute(prompt="cat"))
    post, get = seen
    assert str(post.url) == f"{BASE}/videos/generations" and post.headers["authorization"] == "Bearer ck"
    assert json.loads(post.content) == {"model": "veo-free/veo", "prompt": "cat"}
    assert str(get.url) == "http://gw.local:9000/api/v1/media/abc" and get.headers["authorization"] == "Bearer ck"
    assert out["success"] and open(out["path"], "rb").read() == b"VID"


async def test_video_custom_foreign_url_gets_no_auth(monkeypatch, tmp_path) -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        if r.method == "POST":
            return httpx.Response(200, json={"data": [{"url": "https://1.2.3.4/v.mp4"}]})
        return httpx.Response(200, content=b"V")

    seen = _serve(monkeypatch, handler)
    await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x")
    assert "authorization" not in seen[1].headers


async def test_video_custom_b64_response(monkeypatch, tmp_path) -> None:
    _serve(monkeypatch, lambda r: httpx.Response(200, json={"data": [{"b64_json": "VklE", "format": "mp4"}]}))
    out = json.loads(await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x"))
    assert open(out["path"], "rb").read() == b"VID"


async def test_video_custom_without_key_is_refused(monkeypatch, tmp_path) -> None:
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, json={}))
    cfg = SimpleNamespace(provider="custom", api_base="", api_key="", model="m", extra_headers={})
    out = json.loads(await VideoGenerateTool(cfg, workspace=tmp_path).execute(prompt="x"))
    assert "no API key" in out["error"] and seen == []


async def test_speech_custom_sends_extra_headers_and_keeps_prefix(monkeypatch, tmp_path) -> None:
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, content=b"A"))
    cfg = SimpleNamespace(
        provider="custom", api_base=BASE, api_key="ck", model="gemini/gemini-3.1-flash-tts-preview",
        extra_headers={"X-Tenant": "t"},
    )
    await SpeechGenerateTool(cfg, workspace=tmp_path).execute(text="x", format="wav")
    assert seen[0].headers["x-tenant"] == "t"
    assert json.loads(seen[0].content)["model"] == "gemini/gemini-3.1-flash-tts-preview"


async def test_speech_custom_rejects_unknown_format(monkeypatch, tmp_path) -> None:
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, content=b"A"))
    out = json.loads(await SpeechGenerateTool(_borrowed("speech"), workspace=tmp_path).execute(text="x", format="ogg"))
    assert "format" in out["error"] and seen == []


def _video_post(item):
    return lambda r: httpx.Response(200, json={"data": [item]}) if r.method == "POST" else httpx.Response(200, content=b"V")


async def test_video_custom_foreign_url_goes_through_guarded_fetch(monkeypatch, tmp_path) -> None:
    _serve(monkeypatch, _video_post({"url": "https://cdn.example/v.mp4"}))
    calls = []

    async def fake(client, url, what=""):
        calls.append(url)
        return httpx.Response(200, content=b"VID")

    monkeypatch.setattr(media_gen_module, "guarded_fetch", fake)
    out = json.loads(await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x"))
    assert calls == ["https://cdn.example/v.mp4"] and out["success"]


async def test_video_custom_foreign_url_refused_by_guard(monkeypatch, tmp_path) -> None:
    _serve(monkeypatch, _video_post({"url": "http://127.0.0.1/v.mp4"}))

    async def refuse(client, url, what=""):
        return None

    monkeypatch.setattr(media_gen_module, "guarded_fetch", refuse)
    out = json.loads(await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x"))
    assert "refused" in out["error"]


async def test_video_custom_same_origin_redirect_not_followed(monkeypatch, tmp_path) -> None:
    def handler(r):
        if r.method == "POST":
            return httpx.Response(200, json={"data": [{"url": "/m/1"}]})
        return httpx.Response(302, headers={"location": "http://169.254.169.254/x"})

    seen = _serve(monkeypatch, handler)
    out = json.loads(await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x"))
    assert "refused" in out["error"] and len(seen) == 2


async def test_video_custom_malicious_format_is_clamped(monkeypatch, tmp_path) -> None:
    _serve(monkeypatch, _video_post({"b64_json": "VklE", "format": "mp4/../../evil"}))
    out = json.loads(await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x"))
    assert out["path"].endswith(".mp4") and str(tmp_path) in out["path"]


@pytest.mark.parametrize(
    "item", [{"url": "data:video/mp4;base64"}, {"b64_json": "!!notb64"}, {"b64_json": ""}, {"url": "data:x;base64,"}]
)
async def test_video_custom_bad_payload_errors_without_file(monkeypatch, tmp_path, item) -> None:
    _serve(monkeypatch, _video_post(item))
    out = json.loads(await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x"))
    assert "error" in out and not list(tmp_path.rglob("*.mp4"))


async def test_video_custom_non_dict_json_errors(monkeypatch, tmp_path) -> None:
    _serve(monkeypatch, lambda r: httpx.Response(200, json=[1]))
    out = json.loads(await VideoGenerateTool(_borrowed("video"), workspace=tmp_path).execute(prompt="x"))
    assert "error" in out


@pytest.mark.parametrize("provider", ["openai", "minimax"])
async def test_speech_refuses_provider_without_a_path(monkeypatch, tmp_path, provider) -> None:
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, content=b"A"))
    cfg = SimpleNamespace(provider=provider, api_base=BASE, api_key="k", model="m", extra_headers={})
    out = json.loads(await SpeechGenerateTool(cfg, workspace=tmp_path).execute(text="x"))
    assert "no request path" in out["error"] and seen == []
