"""Sandboxed workspace tools exposed uniformly to every AI provider."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

from bean.models import CommandRecord, ToolCall, ToolResult

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".bean",
    "dist",
    "build",
}
PROTECTED_DIRS = {".bean", ".git"}
MAX_READ_CHARS = 14000
MAX_CMD_OUTPUT_CHARS = 6000


def get_tool_schemas(allow_commands: bool = True) -> list[dict[str, Any]]:
    """Return canonical tool schemas in JSON Schema format."""
    schemas: list[dict[str, Any]] = [
        {
            "name": "list_files",
            "description": "List files and directories inside the target project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path inside the workspace (default '.').",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum directory depth to traverse (default 4).",
                    },
                },
                "required": [],
            },
        },
        {
            "name": "read_file",
            "description": "Read a line range from a file in the project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line (default 250).",
                    },
                },
                "required": ["path"],
            },
        },
        {
            "name": "write_file",
            "description": "Create or overwrite a file in the project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to write."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["path", "content"],
            },
        },
        {
            "name": "edit_file",
            "description": "Replace an exact text snippet inside an existing file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to edit."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
        {
            "name": "handoff_to_next",
            "description": (
                "Explicitly hand off remaining project work to the next AI model with a clear "
                "summary of what was built and exact next steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise summary of what has been built and verified so far.",
                    },
                    "next_steps": {
                        "type": "string",
                        "description": "Concrete remaining tasks for the next AI model.",
                    },
                },
                "required": ["summary", "next_steps"],
            },
        },
        {
            "name": "finish_project",
            "description": (
                "Call this ONLY when the project is completely built, verified, and ready for the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Final user-facing summary of what was built and how to run it.",
                    },
                    "verification": {
                        "type": "string",
                        "description": "Summary of tests or checks executed and their outcomes.",
                    },
                },
                "required": ["summary"],
            },
        },
    ]
    if allow_commands:
        schemas.insert(
            4,
            {
                "name": "run_command",
                "description": (
                    "Execute a shell command inside the target project workspace (e.g. run tests, "
                    "lint, build scripts). Always use non-interactive commands."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Command to execute."},
                        "timeout_seconds": {
                            "type": "integer",
                            "description": "Timeout in seconds (default 30, max 120).",
                        },
                    },
                    "required": ["command"],
                },
            },
        )
    return schemas


def scan_workspace_files(workspace_root: Path, max_files: int = 200) -> list[str]:
    """Return sorted relative file paths inside workspace_root, skipping ignored folders."""
    root = workspace_root.resolve()
    if not root.exists():
        return []
    files: list[str] = []

    def _walk(current: Path) -> None:
        if len(files) >= max_files:
            return
        try:
            entries = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for entry in entries:
            if len(files) >= max_files:
                return
            if entry.is_dir():
                if entry.name in IGNORED_DIRS:
                    continue
                _walk(entry)
            else:
                files.append(entry.relative_to(root).as_posix())

    _walk(root)
    return files


class WorkspaceTools:
    """Executes tool calls safely inside a single target project directory."""

    def __init__(self, workspace_dir: Path | str, allow_commands: bool = True) -> None:
        self.root = Path(workspace_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.allow_commands = allow_commands
        self.files_touched: list[str] = []
        self.commands_run: list[CommandRecord] = []

    def _resolve_safe_path(self, rel_path: str, allow_protected_read: bool = False) -> Path:
        raw = (rel_path or ".").strip()
        candidate = Path(raw)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (self.root / candidate).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Path '{rel_path}' escapes target workspace.")
        rel_parts = resolved.relative_to(self.root).parts
        if rel_parts and rel_parts[0] in PROTECTED_DIRS and not allow_protected_read:
            raise ValueError(f"Modifying protected directory '{rel_parts[0]}' is not allowed.")
        return resolved

    def _record_touched(self, resolved: Path) -> str:
        rel = resolved.relative_to(self.root).as_posix()
        if rel not in self.files_touched:
            self.files_touched.append(rel)
        return rel

    def execute(self, call: ToolCall, provider_name: str = "") -> tuple[ToolResult, dict[str, Any]]:
        """Execute a normalized ToolCall and return (ToolResult, control_signal)."""
        name = call.name
        args = call.arguments or {}
        signal: dict[str, Any] = {}

        try:
            if name == "list_files":
                output = self._list_files(
                    path=str(args.get("path", ".")),
                    max_depth=int(args.get("max_depth", 4)),
                )
            elif name == "read_file":
                output = self._read_file(
                    path=str(args["path"]),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 250)),
                )
            elif name == "write_file":
                output = self._write_file(
                    path=str(args["path"]),
                    content=str(args.get("content", "")),
                )
            elif name == "edit_file":
                output = self._edit_file(
                    path=str(args["path"]),
                    old_text=str(args["old_text"]),
                    new_text=str(args.get("new_text", "")),
                )
            elif name == "run_command":
                output = self._run_command(
                    command=str(args["command"]),
                    timeout_seconds=int(args.get("timeout_seconds", 30)),
                    provider_name=provider_name,
                )
            elif name == "handoff_to_next":
                summary = str(args.get("summary", "")).strip()
                next_steps = str(args.get("next_steps", "")).strip()
                signal = {"action": "handoff", "summary": summary, "next_steps": next_steps}
                output = json.dumps({"status": "handoff_requested", "next_steps": next_steps})
            elif name == "finish_project":
                summary = str(args.get("summary", "")).strip()
                verification = str(args.get("verification", "")).strip()
                signal = {"action": "finish", "summary": summary, "verification": verification}
                output = json.dumps({"status": "project_finished"})
            else:
                return (
                    ToolResult(
                        tool_call_id=call.id,
                        name=name,
                        output=f"Unknown tool '{name}'.",
                        is_error=True,
                    ),
                    {},
                )
            return ToolResult(tool_call_id=call.id, name=name, output=output, is_error=False), signal
        except Exception as exc:
            return (
                ToolResult(
                    tool_call_id=call.id,
                    name=name,
                    output=f"Tool error ({name}): {exc}",
                    is_error=True,
                ),
                {},
            )

    def _list_files(self, path: str = ".", max_depth: int = 4) -> str:
        target = self._resolve_safe_path(path, allow_protected_read=True)
        if not target.exists():
            return f"Directory '{path}' does not exist."
        if target.is_file():
            return target.relative_to(self.root).as_posix()

        lines: list[str] = []
        base_depth = len(target.relative_to(self.root).parts)

        def _walk(current: Path) -> None:
            rel_parts = current.relative_to(self.root).parts
            depth = len(rel_parts) - base_depth
            if depth > max_depth:
                return
            try:
                entries = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            for entry in entries:
                if entry.is_dir() and entry.name in IGNORED_DIRS:
                    continue
                rel = entry.relative_to(self.root).as_posix()
                lines.append(f"{rel}/" if entry.is_dir() else rel)
                if entry.is_dir() and len(lines) < 300:
                    _walk(entry)

        _walk(target)
        return "\n".join(lines) if lines else "(empty workspace)"

    def _read_file(self, path: str, start_line: int = 1, end_line: int = 250) -> str:
        target = self._resolve_safe_path(path, allow_protected_read=True)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File '{path}' not found.")
        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        end = min(len(all_lines), max(start, end_line))
        selected = [f"{idx}: {all_lines[idx - 1]}" for idx in range(start, end + 1)]
        text = "\n".join(selected)
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + "\n... [truncated]"
        return f"File: {path} (lines {start}-{end} of {len(all_lines)})\n{text}"

    def _write_file(self, path: str, content: str) -> str:
        target = self._resolve_safe_path(path, allow_protected_read=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rel = self._record_touched(target)
        return f"Wrote {len(content)} chars to {rel}."

    def _edit_file(self, path: str, old_text: str, new_text: str) -> str:
        target = self._resolve_safe_path(path, allow_protected_read=False)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File '{path}' not found.")
        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            raise ValueError(f"Target text not found in '{path}'.")
        if count > 1:
            raise ValueError(f"Target text matched {count} times in '{path}'; provide more context.")
        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        rel = self._record_touched(target)
        return f"Edited {rel} successfully."

    @staticmethod
    def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        try:
            proc.kill()
        except Exception:
            pass

    def _run_command(
        self, command: str, timeout_seconds: int = 30, provider_name: str = ""
    ) -> str:
        if not self.allow_commands:
            raise PermissionError("Shell command execution is disabled for this run.")
        timeout = max(1, min(120, timeout_seconds))
        env = os.environ.copy()
        env["CI"] = "true"
        env["npm_config_yes"] = "true"

        popen_kwargs: dict[str, Any] = {
            "shell": True,
            "cwd": str(self.root),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(command, **popen_kwargs)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            self._kill_process_tree(proc)
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            raise TimeoutError(
                f"Command '{command}' timed out after {timeout} seconds."
            ) from exc

        combined = ""
        if stdout:
            combined += stdout
        if stderr:
            combined += ("\n[stderr]\n" if combined else "[stderr]\n") + stderr
        combined = combined.strip()
        if len(combined) > MAX_CMD_OUTPUT_CHARS:
            combined = combined[:MAX_CMD_OUTPUT_CHARS] + "\n... [truncated]"

        self.commands_run.append(
            CommandRecord(
                provider=provider_name,
                command=command,
                exit_code=proc.returncode or 0,
                output_excerpt=combined[:500],
            )
        )
        return f"Exit code: {proc.returncode}\n{combined or '(no output)'}"
