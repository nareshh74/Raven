"""PG-2 — multi-source plugin discovery + conflict resolution."""

from __future__ import annotations

import sys
import textwrap
from importlib.metadata import EntryPoint
from pathlib import Path

from raven.plugins import (
    DiscoveredPlugin,
    ManifestOrigin,
    PluginDiscovery,
)


def test_entry_point_manifest_does_not_import_dotted_package(tmp_path, monkeypatch):
    parent = tmp_path / "isolated_plugin_parent"
    package = parent / "kernel"
    package.mkdir(parents=True)
    marker = tmp_path / "imported"
    (parent / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()", encoding="utf-8")
    (package / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()", encoding="utf-8")
    (package / "raven-plugin.toml").write_text('[plugin]\nid = "raven-skill-kernel"\nversion = "1"\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr("raven.plugins.discover.metadata.entry_points", lambda **kw: [
        EntryPoint(name="an-alias", value="isolated_plugin_parent.kernel", group="raven.plugins")
    ])
    discovered = PluginDiscovery(entry_points_group="raven.plugins").discover()
    assert [item.manifest.id for item in discovered] == ["raven-skill-kernel"]
    assert not marker.exists()
    assert "isolated_plugin_parent" not in sys.modules
    assert "isolated_plugin_parent.kernel" not in sys.modules


def _write_manifest(root: Path, plugin_id: str, *, extra: str = "") -> Path:
    """Drop a minimal valid manifest at ``root/<plugin_id>/raven-plugin.toml``."""
    sub = root / plugin_id
    sub.mkdir(parents=True, exist_ok=True)
    body = textwrap.dedent(f"""
        [plugin]
        id = "{plugin_id}"
        version = "0.1.0"
        {extra}
    """)
    path = sub / "raven-plugin.toml"
    path.write_text(body, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# File-based scanning
# ---------------------------------------------------------------------------


class TestSingleSource:
    def test_empty_dir_returns_empty_list(self, tmp_path: Path) -> None:
        d = PluginDiscovery(bundled_dir=tmp_path)
        assert d.discover() == []

    def test_nonexistent_dir_returns_empty_list(self, tmp_path: Path) -> None:
        d = PluginDiscovery(bundled_dir=tmp_path / "missing")
        assert d.discover() == []

    def test_finds_single_manifest(self, tmp_path: Path) -> None:
        _write_manifest(tmp_path, "foo")
        d = PluginDiscovery(bundled_dir=tmp_path)
        out = d.discover()
        assert len(out) == 1
        assert out[0].manifest.id == "foo"
        assert out[0].source == ManifestOrigin.BUNDLED
        assert out[0].location is not None
        assert out[0].location.name == "raven-plugin.toml"

    def test_finds_multiple_manifests_sorted_by_id(self, tmp_path: Path) -> None:
        for pid in ("zeta", "alpha", "mid"):
            _write_manifest(tmp_path, pid)
        d = PluginDiscovery(user_dir=tmp_path)
        ids = [p.manifest.id for p in d.discover()]
        assert ids == ["alpha", "mid", "zeta"]

    def test_subdir_without_manifest_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "not-a-plugin").mkdir()
        _write_manifest(tmp_path, "real")
        d = PluginDiscovery(bundled_dir=tmp_path)
        assert [p.manifest.id for p in d.discover()] == ["real"]

    def test_malformed_manifest_skipped_silently(
        self,
        tmp_path: Path,
        caplog,
    ) -> None:
        sub = tmp_path / "broken"
        sub.mkdir()
        (sub / "raven-plugin.toml").write_text(
            "not valid toml [[[",
            encoding="utf-8",
        )
        _write_manifest(tmp_path, "ok")
        d = PluginDiscovery(bundled_dir=tmp_path)
        out = d.discover()
        # Broken one is skipped; valid one returned.
        assert [p.manifest.id for p in out] == ["ok"]


# ---------------------------------------------------------------------------
# Cross-source conflict resolution
# ---------------------------------------------------------------------------


class TestConflictResolution:
    def test_bundled_shadows_user(self, tmp_path: Path, caplog) -> None:
        bundled = tmp_path / "bundled"
        user = tmp_path / "user"
        _write_manifest(bundled, "everos")
        _write_manifest(user, "everos")
        d = PluginDiscovery(bundled_dir=bundled, user_dir=user)
        out = d.discover()
        assert len(out) == 1
        # Bundled wins per the "builtin shadow rule".
        assert out[0].source == ManifestOrigin.BUNDLED

    def test_user_shadows_project(self, tmp_path: Path) -> None:
        user = tmp_path / "user"
        project = tmp_path / "project"
        _write_manifest(user, "myplug")
        _write_manifest(project, "myplug")
        d = PluginDiscovery(user_dir=user, project_dir=project)
        out = d.discover()
        assert len(out) == 1
        assert out[0].source == ManifestOrigin.USER

    def test_priority_order_full_chain(self, tmp_path: Path) -> None:
        bundled = tmp_path / "bundled"
        user = tmp_path / "user"
        project = tmp_path / "project"
        # Same id across three sources — bundled must win.
        _write_manifest(bundled, "x")
        _write_manifest(user, "x")
        _write_manifest(project, "x")
        # Add unique ones at each level to confirm non-conflicting
        # plugins all surface.
        _write_manifest(bundled, "b-only")
        _write_manifest(user, "u-only")
        _write_manifest(project, "p-only")
        d = PluginDiscovery(
            bundled_dir=bundled,
            user_dir=user,
            project_dir=project,
        )
        out = d.discover()
        by_id = {p.manifest.id: p.source for p in out}
        assert by_id == {
            "b-only": ManifestOrigin.BUNDLED,
            "u-only": ManifestOrigin.USER,
            "p-only": ManifestOrigin.PROJECT,
            "x": ManifestOrigin.BUNDLED,
        }


# ---------------------------------------------------------------------------
# Subdir-name vs manifest-id mismatch
# ---------------------------------------------------------------------------


class TestSubdirNameMismatch:
    def test_id_in_manifest_wins(self, tmp_path: Path) -> None:
        # Directory called "wrong-dirname" but manifest declares id "correct"
        sub = tmp_path / "wrong-dirname"
        sub.mkdir()
        (sub / "raven-plugin.toml").write_text(
            textwrap.dedent("""
            [plugin]
            id = "correct"
            version = "0.1"
        """),
            encoding="utf-8",
        )
        d = PluginDiscovery(bundled_dir=tmp_path)
        out = d.discover()
        assert out[0].manifest.id == "correct"


# ---------------------------------------------------------------------------
# Frozen record sanity
# ---------------------------------------------------------------------------


class TestDiscoveredPluginRecord:
    def test_record_is_frozen(self, tmp_path: Path) -> None:
        from dataclasses import FrozenInstanceError

        import pytest

        _write_manifest(tmp_path, "x")
        out = PluginDiscovery(bundled_dir=tmp_path).discover()
        rec: DiscoveredPlugin = out[0]
        with pytest.raises(FrozenInstanceError):
            rec.source = ManifestOrigin.USER  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Roots a product names itself (plugins.dirs)
# ---------------------------------------------------------------------------


class TestExtraDirs:
    def test_named_roots_scan_with_project_priority(self, tmp_path: Path) -> None:
        user = tmp_path / "user"
        shelf = tmp_path / "product" / "plugins"
        _write_manifest(user, "x")
        _write_manifest(shelf, "x")
        located = _write_manifest(shelf, "e-only")
        out = PluginDiscovery(user_dir=user, extra_dirs=[shelf]).discover()
        by_id = {p.manifest.id: p for p in out}
        assert {k: v.source for k, v in by_id.items()} == {
            "e-only": ManifestOrigin.PROJECT,
            "x": ManifestOrigin.USER,
        }
        assert by_id["e-only"].location == located

    def test_absent_named_root_is_silent(self, tmp_path: Path) -> None:
        assert PluginDiscovery(extra_dirs=[tmp_path / "absent"]).discover() == []
