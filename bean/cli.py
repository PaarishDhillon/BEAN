"""Command-line interface for Bean multi-AI project orchestrator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from bean.config import ConfigManager
from bean.models import StrategyMode
from bean.orchestrator import ProjectOrchestrator
from bean.providers import create_adapter
from bean.tools import scan_workspace_files


def _parse_model_overrides(raw_pairs: list[str] | None) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for pair in raw_pairs or []:
        if "=" not in pair:
            raise ValueError(f"Invalid --model value '{pair}'. Expected provider=model.")
        provider, model = pair.split("=", 1)
        overrides[provider.strip().lower()] = model.strip()
    return overrides


def _cli_event_printer(event: dict[str, Any]) -> None:
    etype = event.get("type")
    if etype == "run_started":
        print(f"[bean] Run {event.get('run_id')} started.")
    elif etype == "run_resumed":
        print(f"[bean] Run {event.get('run_id')} resumed at step {event.get('step_count')}.")
    elif etype == "provider_active":
        print(
            f"[bean] Active AI -> {event.get('provider')} ({event.get('model')}) "
            f"[step {event.get('step')}]"
        )
    elif etype == "turn":
        tools = ", ".join(event.get("tools") or []) or "text"
        print(
            f"  step {event.get('step')} | {event.get('provider')} | tools: {tools}"
        )
    elif etype == "handoff":
        target = event.get("to_provider") or "paused"
        print(
            f"[handoff] {event.get('from_provider')} -> {target} | "
            f"reason: {event.get('reason')}"
        )
    elif etype == "run_completed":
        print(f"[bean] Project completed in {event.get('step_count')} steps.")
    elif etype == "run_stopped":
        print(f"[bean] Stopped ({event.get('status')}): {event.get('error')}")


def _cmd_run(args: argparse.Namespace) -> int:
    config = ConfigManager(Path.cwd())
    provider_names = (
        [p.strip() for p in args.providers.split(",") if p.strip()]
        if args.providers
        else None
    )
    overrides = _parse_model_overrides(args.model)
    providers = config.build_provider_list(provider_names, overrides)
    if not providers:
        print("Error: No enabled providers configured.", file=sys.stderr)
        return 1

    orchestrator = ProjectOrchestrator(
        workspace_dir=Path(args.workspace),
        config=config,
        event_callback=_cli_event_printer,
    )
    state = orchestrator.run_project(
        goal=args.prompt,
        providers=providers,
        strategy=StrategyMode(args.strategy),
        max_total_steps=args.max_steps,
        allow_commands=not args.no_commands,
    )
    print("\n" + "=" * 60)
    print(f"Status: {state.status.value}")
    print(f"Workspace: {state.workspace}")
    if state.final_result:
        print("\nFinal Result:\n")
        print(state.final_result)
    elif state.error_message:
        print(f"\nNote: {state.error_message}")
    return 0 if state.status.value == "completed" else 2


def _cmd_resume(args: argparse.Namespace) -> int:
    config = ConfigManager(Path.cwd())
    provider_names = (
        [p.strip() for p in args.providers.split(",") if p.strip()]
        if args.providers
        else None
    )
    overrides = _parse_model_overrides(args.model)
    providers = (
        config.build_provider_list(provider_names, overrides)
        if (provider_names or overrides)
        else None
    )

    orchestrator = ProjectOrchestrator(
        workspace_dir=Path(args.workspace),
        config=config,
        event_callback=_cli_event_printer,
    )
    state = orchestrator.resume_project(
        providers=providers,
        reset_exhausted=not args.keep_exhausted,
        extra_steps=args.extra_steps,
    )
    print("\n" + "=" * 60)
    print(f"Status: {state.status.value}")
    if state.final_result:
        print("\nFinal Result:\n")
        print(state.final_result)
    elif state.error_message:
        print(f"\nNote: {state.error_message}")
    return 0 if state.status.value == "completed" else 2


def _cmd_status(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    orchestrator = ProjectOrchestrator(workspace_dir=workspace)
    state = orchestrator.load_state()
    if state is None:
        print(f"No Bean state found in {workspace}")
        return 1

    files = scan_workspace_files(workspace)
    print(f"Run ID:    {state.run_id}")
    print(f"Status:    {state.status.value}")
    print(f"Strategy:  {state.strategy.value}")
    print(f"Steps:     {state.step_count} / {state.max_total_steps}")
    print(f"Last AI:   {state.last_provider or 'N/A'}")
    print(f"Handoffs:  {len(state.handoffs)}")
    print(f"Files:     {len(files)}")
    if state.exhausted_providers:
        print("Exhausted:")
        for name, reason in state.exhausted_providers.items():
            print(f"  - {name}: {reason}")
    if state.error_message:
        print(f"Message:   {state.error_message}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    config = ConfigManager(Path.cwd())
    settings = config.load_settings()
    summary = config.provider_status_summary()

    print("Configured Connections:")
    if not summary:
        print("  (none configured yet — add keys via `bean ui` or .env)")
        return 0
    for item in summary:
        state_str = "READY" if item["ready"] else "MISSING KEY"
        enabled_str = "enabled" if item["enabled"] else "disabled"
        label = item.get("label") or item["name"]
        print(
            f"  - {label:14s} ({item['name']:10s}) | model={item['model']:26s} | "
            f"{enabled_str:8s} | {state_str:11s} | key={item['masked_key'] or '-'}"
        )
        if args.live and item["ready"]:
            try:
                spec = next(
                    s for s in settings.providers if (s.id or s.name) == item["id"]
                )
                adapter = create_adapter(spec, config)
                ok, msg = adapter.check_connection()
                print(f"      live check: {'PASS' if ok else 'FAIL'} - {msg}")
            except Exception as exc:
                print(f"      live check: FAIL - {exc}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    import uvicorn

    from bean.web.app import create_app

    app = create_app(root_dir=Path.cwd())
    print(f"Starting Bean dashboard at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_site(args: argparse.Namespace) -> int:
    import uvicorn

    from bean.site.app import create_site_app

    app = create_site_app(root_dir=Path.cwd())
    print(f"Starting Bean public portal & online studio at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bean",
        description="Bean: Multi-AI project-building orchestrator with limit handoffs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Start a new multi-AI project build.")
    run_p.add_argument("prompt", help="Project prompt / goal for the AI pipeline.")
    run_p.add_argument(
        "--workspace",
        "-w",
        default="./projects/new_project",
        help="Target project directory where files will be built.",
    )
    run_p.add_argument(
        "--providers",
        "-p",
        default=None,
        help="Comma-separated provider chain, e.g. gemini,claude,openai or mock.",
    )
    run_p.add_argument(
        "--model",
        "-m",
        action="append",
        help="Override model for a provider, e.g. --model gemini=gemini-2.5-pro",
    )
    run_p.add_argument(
        "--strategy",
        choices=[s.value for s in StrategyMode],
        default=StrategyMode.FAILOVER.value,
        help="failover (switch on limit) or round_robin (rotate every turn slot).",
    )
    run_p.add_argument("--max-steps", type=int, default=40, help="Max total orchestration steps.")
    run_p.add_argument(
        "--no-commands",
        action="store_true",
        help="Disable shell command execution tool for AIs.",
    )
    run_p.set_defaults(func=_cmd_run)

    res_p = sub.add_parser("resume", help="Resume an interrupted or limit-paused project.")
    res_p.add_argument("--workspace", "-w", required=True, help="Target project directory.")
    res_p.add_argument("--providers", "-p", default=None, help="Optional updated provider list.")
    res_p.add_argument("--model", "-m", action="append", help="Optional model override.")
    res_p.add_argument("--extra-steps", type=int, default=20, help="Extra steps if maxed out.")
    res_p.add_argument(
        "--keep-exhausted",
        action="store_true",
        help="Do not clear previously exhausted providers on resume.",
    )
    res_p.set_defaults(func=_cmd_resume)

    st_p = sub.add_parser("status", help="Inspect current state of a workspace project.")
    st_p.add_argument("--workspace", "-w", required=True, help="Target project directory.")
    st_p.set_defaults(func=_cmd_status)

    chk_p = sub.add_parser("check", help="Show configured API keys and optionally test live.")
    chk_p.add_argument(
        "--live",
        action="store_true",
        help="Send a tiny probe request to each ready provider.",
    )
    chk_p.set_defaults(func=_cmd_check)

    ui_p = sub.add_parser("ui", help="Launch the FastAPI local web dashboard.")
    ui_p.add_argument("--host", default="127.0.0.1", help="Host address to bind.")
    ui_p.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    ui_p.set_defaults(func=_cmd_ui)

    site_p = sub.add_parser(
        "site", help="Launch the public Bean download portal and online studio."
    )
    site_p.add_argument("--host", default="127.0.0.1", help="Host address to bind.")
    site_p.add_argument("--port", type=int, default=8080, help="Port to listen on.")
    site_p.set_defaults(func=_cmd_site)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
