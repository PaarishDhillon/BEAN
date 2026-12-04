"""Tests for ConfigManager and sandboxed WorkspaceTools."""

from __future__ import annotations

from pathlib import Path

from bean.config import ConfigManager, mask_secret
from bean.models import ToolCall
from bean.tools import WorkspaceTools


def test_workspace_tools_crud_and_sandboxing(tmp_path: Path) -> None:
    tools = WorkspaceTools(tmp_path, allow_commands=True)

    # Write file
    res, sig = tools.execute(
        ToolCall(
            id="1",
            name="write_file",
            arguments={"path": "src/hello.py", "content": "print('hello')\n"},
        ),
        provider_name="gemini",
    )
    assert not res.is_error
    assert sig == {}
    assert (tmp_path / "src" / "hello.py").exists()

    # Edit file
    res, _ = tools.execute(
        ToolCall(
            id="2",
            name="edit_file",
            arguments={
                "path": "src/hello.py",
                "old_text": "hello",
                "new_text": "bean",
            },
        )
    )
    assert not res.is_error

    # Read file
    res, _ = tools.execute(
        ToolCall(id="3", name="read_file", arguments={"path": "src/hello.py"})
    )
    assert "print('bean')" in res.output

    # List files
    res, _ = tools.execute(ToolCall(id="4", name="list_files", arguments={}))
    assert "src/hello.py" in res.output

    # Block path traversal
    res, _ = tools.execute(
        ToolCall(
            id="5",
            name="write_file",
            arguments={"path": "../escape.txt", "content": "bad"},
        )
    )
    assert res.is_error
    assert "escapes target workspace" in res.output

    # Block writing into protected .bean dir
    res, _ = tools.execute(
        ToolCall(
            id="6",
            name="write_file",
            arguments={"path": ".bean/state.json", "content": "{}"},
        )
    )
    assert res.is_error
    assert "protected directory" in res.output


def test_run_command_respects_allow_commands_flag(tmp_path: Path) -> None:
    disabled = WorkspaceTools(tmp_path, allow_commands=False)
    res, _ = disabled.execute(
        ToolCall(id="1", name="run_command", arguments={"command": "echo hi"})
    )
    assert res.is_error
    assert "disabled" in res.output

    enabled = WorkspaceTools(tmp_path, allow_commands=True)
    res, _ = enabled.execute(
        ToolCall(id="2", name="run_command", arguments={"command": "echo bean-ok"}),
        provider_name="claude",
    )
    assert not res.is_error
    assert "bean-ok" in res.output
    assert len(enabled.commands_run) == 1
    assert enabled.commands_run[0].provider == "claude"


def test_run_command_timeout_kills_child_process_tree(tmp_path: Path) -> None:
    import sys
    import time

    tools = WorkspaceTools(tmp_path, allow_commands=True)
    cmd = f'"{sys.executable}" -c "import subprocess, sys, time; subprocess.Popen([sys.executable, \'-c\', \'import time; time.sleep(30)\']); time.sleep(30)"'
    start = time.monotonic()
    res, _ = tools.execute(
        ToolCall(id="t1", name="run_command", arguments={"command": cmd, "timeout_seconds": 1})
    )
    elapsed = time.monotonic() - start
    assert res.is_error
    assert "timed out" in res.output
    assert elapsed < 7.0


def test_config_env_masking_and_inline_models(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    cfg = ConfigManager(tmp_path)
    cfg.save_keys({"gemini": "AIzaSecretKey9999"})
    assert (tmp_path / ".env").exists()

    summary = {item["name"]: item for item in cfg.provider_status_summary()}
    assert summary["gemini"]["ready"] is True
    assert summary["gemini"]["masked_key"] == "AIza...9999"
    assert "AIzaSecretKey9999" not in summary["gemini"]["masked_key"]
    assert mask_secret("short") == "*****"

    specs = cfg.build_provider_list(
        ["gemini:gemini-2.5-pro", "openrouter:meta-llama/llama-3.3-70b:free"]
    )
    assert len(specs) == 2
    assert specs[0].name == "gemini"
    assert specs[0].model == "gemini-2.5-pro"
    assert specs[1].name == "openrouter"
    assert specs[1].model == "meta-llama/llama-3.3-70b:free"
