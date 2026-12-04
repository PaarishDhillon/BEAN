"""Handoff state compiler for multi-AI continuity across provider limits and rotations."""

from __future__ import annotations

import platform
from pathlib import Path

from bean.models import RunState
from bean.tools import scan_workspace_files

_HOST_OS = platform.system() or "Unknown"
_OS_HINT = (
    "You are running on Windows (cmd.exe). Do NOT run Unix-only commands like `ls`, `pwd`, "
    "`head`, `tail`, `grep`, `rm -rf`, or `/tmp/...`; use `list_files`/`read_file` tools to "
    "inspect files and Windows-compatible commands (e.g., `dir`, `node`, `npm`, `python`) when running checks."
    if _HOST_OS == "Windows"
    else f"You are running on {_HOST_OS}. Prefer `list_files`/`read_file` tools over shell exploration."
)

SYSTEM_PROMPT = f"""You are an autonomous AI software engineer working inside a multi-AI project relay.
Multiple AI models (such as Gemini, Claude, ChatGPT, and OpenRouter) collaborate sequentially on this single project directory. If your rate limit or turn slot ends, your workspace changes and last response are captured in `.bean/HANDOFF.md` and handed to the next AI model.

Environment:
{_OS_HINT}

Rules:
1. Build the project directly in the target workspace using the provided tools (`list_files`, `read_file`, `write_file`, `edit_file`, and `run_command` when available).
2. Avoid interactive CLI generators (such as `npx create-next-app .` in a non-empty workspace); instead write `package.json`, config files, and source files directly with `write_file`, then run non-interactive commands like `npm install` or tests.
3. If you are taking over from a previous AI (a HANDOFF BRIEF is present), read the brief and inspect key files once with `list_files` / `read_file`, then immediately start writing/editing real project source files—do NOT waste turns repeating shell checks.
4. Verify your work (run tests, syntax checks, or build commands when `run_command` is available).
5. Keep your text narration concise and state what you built and what remains, so any mid-run handoff stays seamless.
6. Call `handoff_to_next` if you completed a milestone and want the next AI to take over, or call `finish_project` once the full project is built and verified."""


def build_handoff_markdown(
    state: RunState,
    workspace_dir: Path,
    reason: str = "",
) -> str:
    """Render a comprehensive HANDOFF.md snapshot of workspace and AI progress."""
    workspace_files = scan_workspace_files(workspace_dir)
    lines: list[str] = [
        "# Bean Project Handoff State",
        "",
        f"- **Run ID:** `{state.run_id}`",
        f"- **Status:** `{state.status.value}`",
        f"- **Steps Completed:** {state.step_count} / {state.max_total_steps}",
        f"- **Last Active AI:** {state.last_provider or 'None yet'}",
    ]
    if reason:
        lines.append(f"- **Handoff Reason:** {reason}")
    lines.extend(["", "## Original User Goal", "", state.goal.strip(), ""])

    lines.append("## Current Workspace Files")
    if workspace_files:
        lines.extend(f"- `{f}`" for f in workspace_files[:120])
        if len(workspace_files) > 120:
            lines.append(f"- ... ({len(workspace_files) - 120} more files)")
    else:
        lines.append("- *(workspace is currently empty)*")
    lines.append("")

    if state.files_touched:
        lines.append("## Files Created or Edited During This Run")
        lines.extend(f"- `{f}`" for f in state.files_touched[-50:])
        lines.append("")

    if state.commands_run:
        lines.append("## Recent Commands Executed")
        for cmd in state.commands_run[-8:]:
            excerpt = cmd.output_excerpt.replace("\n", " ")[:180]
            lines.append(
                f"- `{cmd.command}` (by `{cmd.provider}`, exit `{cmd.exit_code}`): {excerpt}"
            )
        lines.append("")

    if state.last_ai_response:
        lines.append("## Previous AI's Last Response")
        lines.append(state.last_ai_response.strip()[:3000])
        lines.append("")

    if state.pending_next_steps:
        lines.append("## Explicit Next Steps From Previous AI")
        lines.append(state.pending_next_steps.strip()[:2000])
        lines.append("")

    if state.handoffs:
        lines.append("## Previous Handoffs")
        for idx, h in enumerate(state.handoffs[-5:], start=1):
            target = f"{h.to_provider} ({h.to_model})" if h.to_provider else "paused"
            lines.append(
                f"{idx}. `{h.from_provider} ({h.from_model})` -> `{target}`: {h.reason}"
            )
        lines.append("")

    if state.exhausted_providers:
        lines.append("## Unavailable / Limit-Reached Providers")
        for pname, err in state.exhausted_providers.items():
            lines.append(f"- `{pname}`: {err}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def build_provider_initial_prompt(state: RunState, workspace_dir: Path) -> str:
    """Build the starting prompt for the currently active AI provider."""
    is_continuation = state.step_count > 0 or bool(state.handoffs) or bool(state.last_ai_response)
    if not is_continuation:
        existing_files = scan_workspace_files(workspace_dir)
        files_block = (
            "\n".join(f"- `{f}`" for f in existing_files[:60])
            if existing_files
            else "(empty directory)"
        )
        return (
            f"Build the following project inside the workspace.\n\n"
            f"## Project Goal\n{state.goal.strip()}\n\n"
            f"## Initial Workspace Files\n{files_block}\n\n"
            "Inspect the workspace if needed, create and verify the full project files, "
            "and call `finish_project` when complete."
        )

    last_reason = state.handoffs[-1].reason if state.handoffs else "Resuming project build."
    handoff_doc = build_handoff_markdown(state, workspace_dir, reason=last_reason)
    return (
        "You are taking over an in-progress project build from another AI model.\n"
        "Carefully review the HANDOFF BRIEF below, inspect the existing workspace files, "
        "and continue building from where the previous AI left off—do NOT overwrite or "
        "redo completed work unless fixing a bug.\n\n"
        "--- HANDOFF BRIEF ---\n"
        f"{handoff_doc}"
        "--- END HANDOFF BRIEF ---\n\n"
        "Continue the project now using your workspace tools and call `finish_project` when complete."
    )
