import json
from pathlib import Path

from raven.session.manager import SessionManager, read_session_tail


def _write(path: Path, n: int, nl: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} héllo 漢字"} for i in range(n)]
    meta = {"_type": "metadata", "key": "tui:a", "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
            "metadata": {"channel": "tui", "chat_id": "a", "title": "T"}, "last_consolidated": 0}
    lines = [json.dumps(r, ensure_ascii=False) for r in rows] + [json.dumps(meta)]
    path.write_bytes((nl.join(lines) + nl).encode("utf-8"))


def test_tail_slice_total_and_utf8(tmp_path):
    p = tmp_path / "a.jsonl"
    _write(p, 700)
    v = read_session_tail(p, 5)
    assert [m["content"] for m in v.messages][-1] == "m699 héllo 漢字"
    assert len(v.messages) == 5 and v.total == 700 and v.oldest_index == 695 and v.has_more
    assert v.metadata["title"] == "T"


def test_tail_crlf_small_and_corrupt(tmp_path):
    p = tmp_path / "a.jsonl"
    _write(p, 3, "\r\n")
    v = read_session_tail(p, 50)
    assert len(v.messages) == 3 and not v.has_more and v.total == 3
    with open(p, "ab") as f:
        f.write(b'{"role": "user", "conte\n')
    assert len(read_session_tail(p, 50).messages) == 3


def test_manager_lru_running_pin_reconfigure_and_invalidate(tmp_path):
    m = SessionManager(tmp_path)
    for k in "abc":
        _write(tmp_path / "sessions" / "tui" / f"{k}.jsonl", 10)
    m.configure_resume_cache(2, 4)
    keys = []
    for k in "abc":
        s = m.session_path(f"tui:{k}")
        keys.append(s)
        m._keep_tail(f"tui:{k}", 4, read_session_tail(s, 4))
    assert list(m._tails) == ["tui:b", "tui:c"]  # X=2 evicts the oldest
    m.configure_resume_cache(1, 4)
    assert list(m._tails) == ["tui:c"]  # shrink evicts live
    m.configure_resume_cache(1, 3)
    assert not m._tails  # Y change drops stale tails
    m.is_running = lambda key: key == "tui:a"
    m._keep_tail("tui:a", 3, read_session_tail(keys[0], 3))
    assert not m._tails  # running never occupies a warm slot


def test_external_write_invalidates(tmp_path):
    m = SessionManager(tmp_path)
    p = tmp_path / "sessions" / "tui" / "a.jsonl"
    _write(p, 10)
    m.configure_resume_cache(5, 3)
    assert m.peek_tail("tui:a", 3).total == 10
    _write(p, 12)
    assert m.peek_tail("tui:a", 3).total == 12


def test_y_zero_and_x_zero(tmp_path):
    m = SessionManager(tmp_path)
    _write(tmp_path / "sessions" / "tui" / "a.jsonl", 4)
    m.configure_resume_cache(0, 0)
    assert m.warm_recent_tails() == 0
    m.configure_resume_cache(3, 2)
    assert m.warm_recent_tails() == 1 and "tui:a" in m._tails


def test_save_and_metadata_patch_write_through(tmp_path):
    m = SessionManager(tmp_path)
    _write(tmp_path / "sessions" / "tui" / "a.jsonl", 6)
    m.configure_resume_cache(5, 3)
    m._keep_tail("tui:a", 3, read_session_tail(m.session_path("tui:a"), 3))
    assert "tui:a" in m._tails
    s = m.get_or_create("tui:a")
    s.add_message("user", "new")
    m.save(s)
    assert "tui:a" not in m._tails
    m._keep_tail("tui:a", 3, read_session_tail(m.session_path("tui:a"), 3))
    m.append_metadata_patch("tui:a", {"title": "R"})
    assert "tui:a" not in m._tails
    m._keep_tail("tui:a", 3, read_session_tail(m.session_path("tui:a"), 3))
    m.delete("tui:a")
    assert "tui:a" not in m._tails


def test_running_session_is_pinned_in_memory_and_unpins_when_done(tmp_path):
    import raven.session.manager as mod

    m = SessionManager(tmp_path)
    running = {"tui:r0"}
    m.is_running = lambda key: key in running
    first = m.get_or_create("tui:r0")
    for i in range(mod._CACHE_LIMIT + 5):
        m.get_or_create(f"tui:x{i}")
    assert m._cache.get("tui:r0") is first  # pinned while answering
    running.clear()  # turn ended, errored or was cancelled: nothing to clean up
    m.get_or_create("tui:y")
    assert "tui:r0" not in m._cache


def test_warm_up_keys_by_the_stored_session_key(tmp_path):
    m = SessionManager(tmp_path)
    p = tmp_path / "sessions" / "tui" / "a.jsonl"
    _write(p, 4)
    t = p.read_text(encoding="utf-8").replace('"metadata": {"channel": "tui", "chat_id": "a", "title": "T"}', '"metadata": {}')
    p.write_text(t, encoding="utf-8")
    m.configure_resume_cache(3, 2)
    assert m.warm_recent_tails() == 1 and "tui:a" in m._tails


def test_resume_cache_lives_on_the_raven_config_and_is_writable():
    from raven.config.raven import RavenConfig
    from raven.rpc.methods import console

    c = RavenConfig.model_validate({"sessions": {"warmRecent": 3, "resumeTail": 7}})
    assert (c.sessions.warm_recent, c.sessions.resume_tail) == (3, 7)
    assert "sessions.warmRecent" in console._SETTINGS_SIMPLE_KEYS and "sessions.resumeTail" in console._SETTINGS_SIMPLE_KEYS


def test_peek_metadata_reads_newest_record_without_full_load_and_invalidates(tmp_path, monkeypatch):
    import raven.session.manager as mod

    m = SessionManager(tmp_path)
    p = tmp_path / "sessions" / "tui" / "big.jsonl"
    _write(p, 200)
    # Append a newer metadata record (e.g. from append_metadata_patch)
    m.append_metadata_patch("tui:big", {"title": "Updated", "reasoning_effort": "high"})

    def _boom(*args, **kwargs):
        raise AssertionError("full read_session_file must not be called for metadata reads")

    monkeypatch.setattr(mod, "read_session_file", _boom)

    meta = m.peek_metadata("tui:big")
    assert meta is not None
    assert meta["title"] == "Updated"
    assert meta["reasoning_effort"] == "high"
    # Second read hits metadata cache; unknown key returns None without caching a ghost
    assert m.peek_metadata("tui:big") == meta
    assert m.peek_metadata("tui:missing") is None
    assert "tui:missing" not in m._cache

    # External write invalidates stamp
    m.append_metadata_patch("tui:big", {"title": "Third"})
    assert m.peek_metadata("tui:big")["title"] == "Third"


def test_warm_recent_tails_skips_subagents_directories(tmp_path):
    m = SessionManager(tmp_path)
    _write(tmp_path / "sessions" / "tui" / "a.jsonl", 4)
    _write(tmp_path / "sessions" / "tui" / "subagents" / "sub1.jsonl", 4)
    m.configure_resume_cache(5, 2)
    assert m.warm_recent_tails() == 1
    assert list(m._tails) == ["tui:a"]


def test_peek_reuses_four_entry_lru_and_invalidates_on_append(tmp_path, monkeypatch):
    m = SessionManager(tmp_path)
    for key in "abcde":
        _write(m.session_path(f"tui:{key}"), 10)
    loads = []
    original = m._load

    def load(key):
        loads.append(key)
        return original(key)

    monkeypatch.setattr(m, "_load", load)
    for key in "abcd":
        assert len(m.peek(f"tui:{key}").messages) == 10
    assert m.peek("tui:a") is m.peek("tui:a")
    m.peek("tui:e")
    m.peek("tui:b")
    assert loads == ["tui:a", "tui:b", "tui:c", "tui:d", "tui:e", "tui:b"]
    with m.session_path("tui:a").open("ab") as f:
        f.write(b'{"role":"assistant","content":"appended"}\n')
    assert len(m.peek("tui:a").messages) == 11
    assert loads[-1] == "tui:a"
    assert m.peek("tui:missing") is None
