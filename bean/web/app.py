"""FastAPI backend for Bean multi-AI orchestrator dashboard."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import threading
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from bean.config import DEFAULT_PROVIDER_SPECS, ENV_KEY_MAP, AppSettings, ConfigManager
from bean.models import ProviderSpec, RunStatus, StrategyMode, utc_now_iso
from bean.orchestrator import AdapterFactory, ProjectOrchestrator
from bean.providers import create_adapter
from bean.providers.discovery import fetch_provider_models
from bean.tools import scan_workspace_files

STATIC_DIR = Path(__file__).parent / "static"


class StartRunRequest(BaseModel):
    goal: str = Field(min_length=1)
    workspace: str = ""
    strategy: StrategyMode = StrategyMode.FAILOVER
    max_total_steps: int = 40
    allow_commands: bool = True
    providers: list[ProviderSpec] | None = None


class ResumeRunRequest(BaseModel):
    workspace: str
    providers: list[ProviderSpec] | None = None
    reset_exhausted: bool = True
    extra_steps: int = 20
    max_total_steps: int | None = None


class StopRunRequest(BaseModel):
    workspace: str


class UpdateProvidersRequest(BaseModel):
    strategy: StrategyMode = StrategyMode.FAILOVER
    max_total_steps: int = 40
    allow_commands: bool = True
    providers: list[ProviderSpec]


class UpdateKeysRequest(BaseModel):
    keys: dict[str, str] = Field(default_factory=dict)
    custom_base_url: str | None = None


class TestProviderRequest(BaseModel):
    id: str | None = None
    name: str
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None


class UpsertConnectionRequest(BaseModel):
    id: str | None = None
    label: str = ""
    name: str = Field(min_length=1)
    model: str = ""
    api_key: str | None = None
    base_url: str | None = None
    enabled: bool = True
    max_turns_per_slot: int = 5


def _slugify_goal(goal: str) -> str:
    words = re.findall(r"[a-z0-9]+", goal.lower())
    slug = "_".join(words[:4]) or "project"
    return slug[:36]


def create_app(
    root_dir: Path | str | None = None,
    adapter_factory: AdapterFactory = create_adapter,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    base_dir = Path(root_dir or Path.cwd()).resolve()
    config = ConfigManager(base_dir)
    app = FastAPI(title="Bean Multi-AI Orchestrator", version="0.1.0")

    lock = threading.Lock()
    active_jobs: dict[str, dict[str, Any]] = {}

    def _resolve_workspace(raw_workspace: str, goal: str = "") -> Path:
        settings = config.load_settings()
        if not raw_workspace.strip():
            projects_base = (base_dir / settings.default_projects_dir).resolve()
            slug = _slugify_goal(goal)
            candidate = projects_base / slug
            counter = 2
            while candidate.exists() and (candidate / ".bean" / "state.json").exists():
                candidate = projects_base / f"{slug}_{counter}"
                counter += 1
            return candidate
        p = Path(raw_workspace.strip())
        return p.resolve() if p.is_absolute() else (base_dir / p).resolve()

    def _spawn_run_thread(
        workspace: Path,
        runner_fn: Any,
    ) -> None:
        ws_key = str(workspace)
        cancel_event = threading.Event()
        with lock:
            if ws_key in active_jobs and active_jobs[ws_key]["running"]:
                raise HTTPException(
                    status_code=409,
                    detail="A build is already running for this workspace.",
                )
            active_jobs[ws_key] = {
                "running": True,
                "events": [],
                "error": "",
                "cancel_event": cancel_event,
            }

        def _on_event(evt: dict[str, Any]) -> None:
            with lock:
                job = active_jobs.get(ws_key)
                if job is not None:
                    job["events"].append(evt)
                    if len(job["events"]) > 150:
                        job["events"] = job["events"][-150:]

        def _worker() -> None:
            try:
                orchestrator = ProjectOrchestrator(
                    workspace_dir=workspace,
                    config=config,
                    adapter_factory=adapter_factory,
                    event_callback=_on_event,
                    cancel_event=cancel_event,
                )
                runner_fn(orchestrator)
            except Exception as exc:
                with lock:
                    if ws_key in active_jobs:
                        active_jobs[ws_key]["error"] = str(exc)
            finally:
                with lock:
                    if ws_key in active_jobs:
                        active_jobs[ws_key]["running"] = False

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        settings = config.load_settings()
        return {
            "strategy": settings.strategy.value,
            "max_total_steps": settings.max_total_steps,
            "allow_commands": settings.allow_commands,
            "default_projects_dir": settings.default_projects_dir,
            "providers": config.provider_status_summary(),
            "provider_types": [
                {
                    "name": p.name,
                    "default_model": p.model,
                    "requires_key": p.name != "mock",
                    "requires_base_url": p.name == "custom",
                }
                for p in DEFAULT_PROVIDER_SPECS
            ],
        }

    @app.post("/api/settings/providers")
    def update_providers(req: UpdateProvidersRequest) -> dict[str, Any]:
        settings = config.load_settings()
        updated = AppSettings(
            strategy=req.strategy,
            max_total_steps=max(1, req.max_total_steps),
            allow_commands=req.allow_commands,
            default_projects_dir=settings.default_projects_dir,
            providers=req.providers,
        )
        config.save_settings(updated)
        return {"saved": True, "providers": config.provider_status_summary()}

    def _probe_connection(spec: ProviderSpec, cfg: ConfigManager) -> tuple[bool, str]:
        try:
            adapter = adapter_factory(spec, cfg)
            return adapter.check_connection()
        except Exception as exc:
            return False, str(exc)

    @app.post("/api/connections")
    def upsert_connection(req: UpsertConnectionRequest) -> dict[str, Any]:
        spec = config.upsert_connection(
            conn_id=req.id,
            label=req.label,
            name=req.name,
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
            enabled=req.enabled,
            max_turns_per_slot=req.max_turns_per_slot,
        )
        ok, msg = _probe_connection(spec, config)
        with lock:
            config.update_connection_check(spec.id or spec.name, ok, msg)
        updated_spec = next(
            (p for p in config.load_settings().providers if (p.id or p.name) == (spec.id or spec.name)),
            spec,
        )
        return {
            "saved": True,
            "check_ok": ok,
            "check_message": msg,
            "connection": updated_spec.model_dump(),
            "providers": config.provider_status_summary(),
        }

    @app.delete("/api/connections/{conn_id}")
    def delete_connection(conn_id: str) -> dict[str, Any]:
        deleted = config.delete_connection(conn_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Connection not found.")
        return {"deleted": True, "providers": config.provider_status_summary()}

    @app.post("/api/settings/keys")
    def update_keys(req: UpdateKeysRequest) -> dict[str, Any]:
        filtered = {k: v for k, v in req.keys.items() if v is not None and v.strip() != ""}
        config.save_keys(filtered, custom_base_url=req.custom_base_url)
        return {"saved": True, "providers": config.provider_status_summary()}

    @app.post("/api/providers/test")
    def test_provider(req: TestProviderRequest) -> dict[str, Any]:
        settings = config.load_settings()
        saved_match = None
        if req.id:
            saved_match = next(
                (p.model_copy(deep=True) for p in settings.providers if (p.id or p.name) == req.id),
                None,
            )
        if saved_match is None and not req.api_key:
            saved_match = next(
                (p.model_copy(deep=True) for p in settings.providers if p.name == req.name),
                None,
            )

        match = (
            saved_match.model_copy(deep=True)
            if saved_match is not None
            else ProviderSpec(name=req.name, model=req.model or req.name)
        )
        if req.model:
            match.model = req.model
        if req.base_url is not None and req.base_url.strip():
            match.base_url = req.base_url.strip()

        active_cfg = config
        has_inline_override = bool(req.api_key and req.api_key.strip())
        if has_inline_override:
            env_var = match.api_key_env or ENV_KEY_MAP.get(
                req.name, f"{req.name.upper()}_API_KEY"
            )
            match.api_key_env = env_var
            active_cfg = ConfigManager(
                base_dir, env_overrides={env_var: req.api_key.strip()}
            )

        ok, msg = _probe_connection(match, active_cfg)
        if saved_match is not None and not has_inline_override:
            with lock:
                config.update_connection_check(saved_match.id or saved_match.name, ok, msg)
        return {
            "ok": ok,
            "message": msg,
            "providers": config.provider_status_summary(),
        }

    @app.post("/api/providers/test-all")
    def test_all_providers() -> dict[str, Any]:
        settings = config.load_settings()
        specs = list(settings.providers)
        if not specs:
            return {"providers": []}

        def _check_one(spec: ProviderSpec) -> tuple[str, bool, str]:
            ok, msg = _probe_connection(spec, config)
            return spec.id or spec.name, ok, msg

        with ThreadPoolExecutor(max_workers=min(6, len(specs))) as pool:
            results = list(pool.map(_check_one, specs))

        with lock:
            fresh = config.load_settings()
            by_id = {p.id or p.name: p for p in fresh.providers}
            from bean.models import utc_now_iso

            for cid, ok, msg in results:
                target = by_id.get(cid)
                if target is not None:
                    target.check_status = "passed" if ok else "failed"
                    target.check_message = msg[:400]
                    target.checked_at = utc_now_iso()
            config.save_settings(fresh)
        return {"providers": config.provider_status_summary()}

    @app.post("/api/providers/models")
    def list_provider_models(req: TestProviderRequest) -> dict[str, Any]:
        settings = config.load_settings()
        match = None
        if req.id:
            match = next(
                (p.model_copy(deep=True) for p in settings.providers if (p.id or p.name) == req.id),
                None,
            )
        if match is None:
            match = ProviderSpec(name=req.name, model=req.model or "")
        if req.base_url and req.base_url.strip():
            match.base_url = req.base_url.strip()

        active_cfg = config
        if req.api_key and req.api_key.strip():
            env_var = match.api_key_env or ENV_KEY_MAP.get(
                req.name, f"{req.name.upper()}_API_KEY"
            )
            match.api_key_env = env_var
            active_cfg = ConfigManager(base_dir, env_overrides={env_var: req.api_key.strip()})

        ok, models, msg = fetch_provider_models(
            name=match.name,
            api_key=active_cfg.get_api_key(match),
            base_url=active_cfg.get_base_url(match),
        )
        return {"ok": ok, "models": models, "message": msg}

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        settings = config.load_settings()
        projects_dir = (base_dir / settings.default_projects_dir).resolve()
        workspaces: set[Path] = set()

        if projects_dir.exists():
            for state_file in projects_dir.glob("*/.bean/state.json"):
                workspaces.add(state_file.parent.parent.resolve())
        with lock:
            for ws_key in active_jobs:
                workspaces.add(Path(ws_key).resolve())

        items: list[dict[str, Any]] = []
        for ws in sorted(workspaces, key=lambda p: p.name.lower()):
            orch = ProjectOrchestrator(ws, config=config)
            state = orch.load_state()
            if state is not None:
                items.append(
                    {
                        "run_id": state.run_id,
                        "workspace": str(ws),
                        "name": ws.name,
                        "goal": state.goal,
                        "status": state.status.value,
                        "step_count": state.step_count,
                        "handoff_count": len(state.handoffs),
                        "updated_at": state.updated_at,
                    }
                )
        items.sort(key=lambda r: r["updated_at"], reverse=True)
        return {"runs": items}

    @app.post("/api/runs")
    def start_run(req: StartRunRequest) -> dict[str, Any]:
        settings = config.load_settings()
        providers = req.providers or [p for p in settings.providers if p.enabled]
        if not [p for p in providers if p.enabled]:
            raise HTTPException(
                status_code=400,
                detail="Enable at least one AI provider before starting a build.",
            )

        workspace = _resolve_workspace(req.workspace, req.goal)

        def _runner(orch: ProjectOrchestrator) -> None:
            orch.run_project(
                goal=req.goal,
                providers=[p for p in providers if p.enabled],
                strategy=req.strategy,
                max_total_steps=max(1, req.max_total_steps),
                allow_commands=req.allow_commands,
            )

        _spawn_run_thread(workspace, _runner)
        return {"started": True, "workspace": str(workspace)}

    @app.post("/api/runs/resume")
    def resume_run(req: ResumeRunRequest) -> dict[str, Any]:
        workspace = _resolve_workspace(req.workspace)
        orch = ProjectOrchestrator(workspace, config=config)
        state = orch.load_state()
        if state is None:
            raise HTTPException(status_code=404, detail="No saved state found for workspace.")
        if state.status == RunStatus.COMPLETED:
            return {"resumed": False, "message": "Project is already completed.", "workspace": str(workspace)}

        def _runner(runner_orch: ProjectOrchestrator) -> None:
            runner_orch.resume_project(
                providers=req.providers,
                reset_exhausted=req.reset_exhausted,
                extra_steps=req.extra_steps,
                max_total_steps=req.max_total_steps,
            )

        _spawn_run_thread(workspace, _runner)
        return {"resumed": True, "workspace": str(workspace)}

    @app.post("/api/runs/stop")
    def stop_run(req: StopRunRequest) -> dict[str, Any]:
        ws = _resolve_workspace(req.workspace)
        ws_key = str(ws)
        with lock:
            job = active_jobs.get(ws_key)
            if job and job.get("running"):
                cancel_ev = job.get("cancel_event")
                if cancel_ev is not None:
                    cancel_ev.set()
                return {"stopping": True, "workspace": ws_key}

        orch = ProjectOrchestrator(ws, config=config)
        state = orch.load_state()
        if state is not None and state.status == RunStatus.RUNNING:
            state.status = RunStatus.PAUSED
            state.error_message = "Marked paused (no active worker thread)."
            orch.save_state(state, handoff_reason="Stopped after server interruption")
        return {"stopping": False, "workspace": ws_key}

    @app.get("/api/runs/state")
    def get_run_state(workspace: str = Query(...)) -> dict[str, Any]:
        ws = _resolve_workspace(workspace)
        orch = ProjectOrchestrator(ws, config=config)
        with lock:
            job = active_jobs.get(str(ws), {})
            running = bool(job.get("running", False))
            live_events = list(job.get("events", []))
            job_error = str(job.get("error", ""))
            stopping = bool(job.get("cancel_event") and job["cancel_event"].is_set())

        state = orch.load_state()
        if state is None:
            if running:
                return {
                    "running": True,
                    "stopping": stopping,
                    "job_error": job_error,
                    "live_events": live_events,
                    "state": {
                        "run_id": "starting",
                        "goal": "",
                        "workspace": str(ws),
                        "strategy": "failover",
                        "providers": [],
                        "active_provider_index": 0,
                        "status": "running",
                        "step_count": 0,
                        "max_total_steps": 0,
                        "handoffs": [],
                        "turns": [],
                        "final_result": "",
                        "error_message": "",
                    },
                    "handoff_markdown": "",
                    "files": [],
                }
            raise HTTPException(status_code=404, detail="Run state not found.")

        state_dict = state.model_dump()
        if not running and state.status == RunStatus.RUNNING:
            state_dict["status"] = "interrupted"

        handoff_md = (
            orch.handoff_path.read_text(encoding="utf-8")
            if orch.handoff_path.exists()
            else ""
        )
        files = scan_workspace_files(ws)

        return {
            "running": running,
            "stopping": stopping,
            "job_error": job_error,
            "live_events": live_events,
            "state": state_dict,
            "handoff_markdown": handoff_md,
            "files": files,
        }

    @app.get("/api/workspace/file")
    def read_workspace_file(
        workspace: str = Query(...),
        path: str = Query(...),
    ) -> dict[str, Any]:
        ws = _resolve_workspace(workspace)
        target = (ws / path).resolve()
        if not target.is_relative_to(ws) or not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found in workspace.")
        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > 80_000:
            content = content[:80_000] + "\n\n... [file truncated in preview]"
        return {"path": path, "content": content}

    return app
