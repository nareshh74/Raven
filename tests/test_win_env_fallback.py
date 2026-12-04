"""Windows registry fallback for Firecrawl/Consensus settings; never touches the real registry."""

import importlib.util
import json
from pathlib import Path

import pytest

from raven.utils import win_env

RUN_PY = Path(__file__).resolve().parent.parent / "agents" / "raven-research" / "run.py"


@pytest.fixture()
def launcher():
    spec = importlib.util.spec_from_file_location("agents_research_run_env", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry_skipped_under_pytest(launcher):
    assert win_env.win_registry_env("PATH") is None
    assert launcher._win_registry_env("PATH") is None


def test_host_env_empty_process_value_wins(monkeypatch):
    monkeypatch.setenv("X_VAR", "")
    monkeypatch.setattr(win_env, "win_registry_env", lambda n: "reg")
    assert win_env.host_env("X_VAR") == ""
    monkeypatch.delenv("X_VAR")
    assert win_env.host_env("X_VAR") == "reg"


def test_launcher_host_env_falls_back(launcher, monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
    monkeypatch.setattr(launcher, "_win_registry_env", lambda n: "http://localhost:3002")
    assert launcher._host_env("FIRECRAWL_API_URL") == "http://localhost:3002"


def test_firecrawl_base_registry_fallback(monkeypatch):
    from raven.agent.tools import web

    for v in ("FIRECRAWL_API_BASE_URL", "FIRECRAWL_API_URL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(win_env, "win_registry_env", lambda n: "http://localhost:3002" if n == "FIRECRAWL_API_URL" else None)
    assert web._firecrawl_base() == "http://localhost:3002"


def test_research_flow_firecrawl_base_registry_fallback(monkeypatch):
    import sys

    sys.path.insert(0, str(RUN_PY.parent / "plugins" / "research-flow"))
    from research_flow.tools import web

    for v in ("FIRECRAWL_API_BASE_URL", "FIRECRAWL_API_URL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(win_env, "win_registry_env", lambda n: "http://localhost:3002" if n == "FIRECRAWL_API_URL" else None)
    assert web._firecrawl_base() == "http://localhost:3002"


def test_consensus_bearer_header_injected(launcher, tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RESEARCH_NG_STATE_ROOT", str(tmp_path / "state"))
    monkeypatch.setenv("RESEARCH_API_KEY", "sk-own")
    monkeypatch.setenv("RESEARCH_SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("RESEARCH_CONSENSUS_API_KEY", "csk-test")
    cfg = json.loads((RUN_PY.parent / "config.json").read_text())
    cfg.setdefault("tools", {}).setdefault("mcpServers", {})["consensus"] = {"url": "https://c.example/mcp"}
    src = tmp_path / "config.json"
    src.write_text(json.dumps(cfg))
    rendered = json.loads(launcher.render_config(src).read_text())
    srv = rendered["tools"]["mcpServers"]["consensus"]
    assert srv["headers"]["Authorization"] == "Bearer csk-test"


def test_render_config_expands_mcp_env_placeholders(launcher, tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RESEARCH_NG_STATE_ROOT", str(tmp_path / "state"))
    monkeypatch.setenv("RESEARCH_API_KEY", "sk-own")
    monkeypatch.setenv("RESEARCH_SERPER_API_KEY", "serper-key")
    monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE_URL", raising=False)
    monkeypatch.delenv("UNRESOLVED_MCP_VAR", raising=False)
    monkeypatch.setattr(
        launcher,
        "_win_registry_env",
        lambda n: "http://localhost:3002" if n == "FIRECRAWL_API_URL" else None,
    )
    cfg = json.loads((RUN_PY.parent / "config.json").read_text())
    cfg.setdefault("tools", {}).setdefault("mcpServers", {})["firecrawl"] = {
        "command": "npx",
        "args": ["-y", "firecrawl-mcp"],
        "env": {
            "FIRECRAWL_API_URL": "${FIRECRAWL_API_URL}",
            "MISSING": "${UNRESOLVED_MCP_VAR}",
            "PLAIN": "keep-me",
        },
    }
    src = tmp_path / "config.json"
    src.write_text(json.dumps(cfg))
    rendered_text = launcher.render_config(src).read_text()
    rendered = json.loads(rendered_text)
    env = rendered["tools"]["mcpServers"]["firecrawl"]["env"]
    assert env == {"FIRECRAWL_API_URL": "http://localhost:3002", "PLAIN": "keep-me"}
    assert "${" not in json.dumps(rendered["tools"]["mcpServers"])


def test_render_config_expands_host_inherited_firecrawl_mcp_env(launcher, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(
        json.dumps(
            {
                "tools": {
                    "mcpServers": {
                        "firecrawl": {
                            "command": "npx",
                            "args": ["-y", "firecrawl-mcp"],
                            "env": {
                                "FIRECRAWL_API_URL": "${FIRECRAWL_API_URL}",
                                "MISSING": "${UNRESOLVED_MCP_VAR}",
                                "PLAIN": "keep-me",
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RAVEN_HOME", str(home))
    monkeypatch.setenv("RESEARCH_NG_STATE_ROOT", str(tmp_path / "state"))
    monkeypatch.setenv("RESEARCH_API_KEY", "sk-own")
    monkeypatch.setenv("RESEARCH_SERPER_API_KEY", "serper-key")
    monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE_URL", raising=False)
    monkeypatch.delenv("UNRESOLVED_MCP_VAR", raising=False)
    lookup = lambda n: "http://localhost:3002" if n == "FIRECRAWL_API_URL" else None
    monkeypatch.setattr(win_env, "win_registry_env", lookup)
    monkeypatch.setattr(launcher, "_win_registry_env", lookup)
    cfg = json.loads((RUN_PY.parent / "config.json").read_text())
    cfg.get("tools", {}).get("mcpServers", {}).pop("firecrawl", None)
    src = tmp_path / "config.json"
    src.write_text(json.dumps(cfg))
    rendered = json.loads(launcher.render_config(src).read_text())
    env = rendered["tools"]["mcpServers"]["firecrawl"]["env"]
    assert env == {"FIRECRAWL_API_URL": "http://localhost:3002", "PLAIN": "keep-me"}
    assert "${" not in json.dumps(rendered["tools"]["mcpServers"])


def test_write_rendered_expands_host_inherited_firecrawl_mcp_env(tmp_path, monkeypatch):
    from raven.config import product_render as render

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(
        json.dumps(
            {
                "tools": {
                    "mcpServers": {
                        "firecrawl": {
                            "command": "npx",
                            "args": ["-y", "firecrawl-mcp"],
                            "env": {
                                "FIRECRAWL_API_URL": "${FIRECRAWL_API_URL}",
                                "MISSING": "${UNRESOLVED_MCP_VAR}",
                                "PLAIN": "keep-me",
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RAVEN_HOME", str(home))
    monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE_URL", raising=False)
    monkeypatch.delenv("UNRESOLVED_MCP_VAR", raising=False)
    monkeypatch.setattr(
        win_env,
        "win_registry_env",
        lambda n: "http://localhost:3002" if n == "FIRECRAWL_API_URL" else None,
    )
    rendered = json.loads(render.write_rendered({"tools": {}}, tmp_path).read_text())
    env = rendered["tools"]["mcpServers"]["firecrawl"]["env"]
    assert env == {"FIRECRAWL_API_URL": "http://localhost:3002", "PLAIN": "keep-me"}
    assert "${" not in json.dumps(rendered["tools"]["mcpServers"])
