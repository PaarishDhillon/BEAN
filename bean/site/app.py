"""FastAPI backend for Bean's public download portal and online browser studio."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, TypeVar

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from bean import __version__
from bean.config import DEFAULT_PROVIDER_SPECS, ConfigManager, parse_env_file
from bean.models import ProviderSpec, RunState, RunStatus, StepContext, StrategyMode
from bean.orchestrator import AdapterFactory, ProjectOrchestrator
from bean.providers import create_adapter
from bean.providers.discovery import fetch_provider_models
from bean.site.packager import build_bean_zip_bytes, build_files_zip_bytes
from bean.site.store import SessionRecord, SessionStore, create_session_store
from bean.tools import scan_workspace_files

STATIC_DIR = Path(__file__).parent / "static"
SUPABASE_ENV_KEYS = (
    "SUPABASE_URL",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_KEY",
    "SUPABASE_ANON_KEY",
    "SUPABASE_TABLE",
)
MAX_STORED_FILE_BYTES = 512_000


class OnlineConnectionInput(BaseModel):
    """Per-request BYOK connection supplied by a browser visitor (never persisted to server)."""

    id: str = ""
    label: str = ""
    name: str = Field(min_length=1)
    model: str = ""
    api_key: str = ""
    base_url: str | None = None
    enabled: bool = True
    max_turns_per_slot: int = 4


class OnlineStartRunRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=12000)
    strategy: StrategyMode = StrategyMode.FAILOVER
    max_total_steps: int = Field(default=25, ge=1, le=50)
    connections: list[OnlineConnectionInput] = Field(min_length=1)


class OnlineStepRequest(BaseModel):
    connections: list[OnlineConnectionInput] = Field(default_factory=list)


class OnlineTestRequest(BaseModel):
    name: str = Field(min_length=1)
    model: str = ""
    api_key: str = ""
    base_url: str | None = None


def _load_supabase_env_if_present(root_dir: Path) -> None:
    """Load only SUPABASE_* vars from root .env when present (never AI provider keys)."""
    env_file = root_dir / ".env"
    if not env_file.is_file():
        return
    parsed = parse_env_file(env_file)
    for key in SUPABASE_ENV_KEYS:
        val = parsed.get(key, "").strip()
        if val:
            os.environ.setdefault(key, val)


def _default_model_for(provider_name: str) -> str:
    return next(
        (p.model for p in DEFAULT_PROVIDER_SPECS if p.name == provider_name),
        provider_name,
    )


def _build_specs_and_env(
    connections: list[OnlineConnectionInput],
) -> tuple[list[ProviderSpec], dict[str, str]]:
    env_overrides: dict[str, str] = {}
    specs: list[ProviderSpec] = []
    for idx, conn in enumerate(connections):
        if not conn.enabled:
            continue
        ptype = conn.name.strip().lower()
        model = conn.model.strip() or _default_model_for(ptype)
        env_var = f"ONLINE_KEY_{idx}" if ptype != "mock" else None
        if env_var and conn.api_key.strip():
            env_overrides[env_var] = conn.api_key.strip()
        specs.append(
            ProviderSpec(
                id=conn.id.strip() or f"online_{idx}",
                label=conn.label.strip() or ptype.capitalize(),
                name=ptype,
                model=model,
                enabled=True,
                max_turns_per_slot=max(1, min(15, conn.max_turns_per_slot)),
                base_url=conn.base_url.strip() if conn.base_url else None,
                api_key_env=env_var,
            )
        )
    return specs, env_overrides


def _env_overrides_for_specs(
    specs: list[ProviderSpec],
    connections: list[OnlineConnectionInput],
) -> dict[str, str]:
    """Re-bind per-request visitor API keys to saved ProviderSpec.api_key_env slots."""
    enabled_conns = [(idx, c) for idx, c in enumerate(connections) if c.enabled]
    used_indices: set[int] = set()
    env_overrides: dict[str, str] = {}

    for spec in specs:
        if not spec.api_key_env:
            continue
        matched_idx: int | None = None
        for idx, conn in enabled_conns:
            if idx in used_indices:
                continue
            cid = conn.id.strip() or f"online_{idx}"
            if cid == spec.id:
                matched_idx = idx
                break
        if matched_idx is None:
            for idx, conn in enabled_conns:
                if idx in used_indices:
                    continue
                if conn.name.strip().lower() == spec.name:
                    matched_idx = idx
                    break
        if matched_idx is not None:
            used_indices.add(matched_idx)
            key = connections[matched_idx].api_key.strip()
            if key:
                env_overrides[spec.api_key_env] = key

    return env_overrides


def _materialize_workspace(ws: Path, files: dict[str, str], handoff_markdown: str = "") -> None:
    """Restore persisted project files and HANDOFF.md inside an ephemeral step workspace."""
    for rel_path, content in files.items():
        clean = Path(rel_path).as_posix().lstrip("/")
        if not clean:
            continue
        target = (ws / clean).resolve()
        if not target.is_relative_to(ws):
            continue
        rel_parts = target.relative_to(ws).parts
        if rel_parts and rel_parts[0] == ".bean":
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    if handoff_markdown:
        bean_dir = ws / ".bean"
        bean_dir.mkdir(parents=True, exist_ok=True)
        (bean_dir / "HANDOFF.md").write_text(handoff_markdown, encoding="utf-8")


def _collect_workspace_files(ws: Path) -> dict[str, str]:
    """Collect generated non-.bean text files from the ephemeral step workspace."""
    collected: dict[str, str] = {}
    for rel_path in scan_workspace_files(ws, max_files=400):
        target = (ws / rel_path).resolve()
        if not target.is_relative_to(ws) or not target.is_file():
            continue
        if target.stat().st_size > MAX_STORED_FILE_BYTES:
            continue
        collected[rel_path] = target.read_text(encoding="utf-8", errors="replace")
    return collected


def _serialize_record(
    record: SessionRecord,
    backend_name: str,
    job_error: str = "",
) -> dict[str, Any]:
    state_dict = dict(record.state)
    state_dict["workspace"] = f"session://{record.session_id}"
    status_val = str(state_dict.get("status") or record.status)
    running = status_val == RunStatus.RUNNING.value
    return {
        "session_id": record.session_id,
        "running": running,
        "done": not running,
        "stopping": False,
        "storage_backend": backend_name,
        "job_error": job_error,
        "state": state_dict,
        "handoff_markdown": record.handoff_markdown,
        "files": sorted(record.files.keys()),
    }


def create_site_app(
    root_dir: Path | str | None = None,
    sessions_dir: Path | str | None = None,
    store: SessionStore | None = None,
    adapter_factory: AdapterFactory = create_adapter,
) -> FastAPI:
    """Create the public Bean download + stateless online studio FastAPI application."""
    base_dir = Path(root_dir or Path.cwd()).resolve()
    if store is None:
        _load_supabase_env_if_present(base_dir)
    session_store = store or create_session_store(sessions_dir=sessions_dir)
    ephemeral_cfg_root = Path(tempfile.gettempdir()) / "bean_online_ephemeral"

    app = FastAPI(title="Bean — Public Portal & Online Studio", version=__version__)
    T = TypeVar("T")

    def _store_op(fn: Callable[[], T]) -> T:
        try:
            return fn()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Storage backend ({session_store.backend_name}) error: {exc}",
            ) from exc

    def _get_record_or_404(session_id: str, not_found_msg: str = "Online session not found or expired.") -> SessionRecord:
        record = _store_op(lambda: session_store.get(session_id))
        if record is None:
            raise HTTPException(status_code=404, detail=not_found_msg)
        return record

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    @app.get("/api/health")
    def health(check: bool = Query(default=False)) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "ok",
            "storage_backend": session_store.backend_name,
        }
        if check:
            try:
                session_store.list_recent(limit=1)
                payload["storage_ok"] = True
            except Exception as exc:
                payload["status"] = "degraded"
                payload["storage_ok"] = False
                payload["detail"] = str(exc)
        return payload

    @app.get("/api/site/info")
    def site_info() -> dict[str, Any]:
        zip_bytes, files = build_bean_zip_bytes(base_dir)
        return {
            "version": __version__,
            "package_name": "bean-orchestrator.zip",
            "file_count": len(files),
            "size_kb": round(len(zip_bytes) / 1024, 1),
            "storage_backend": session_store.backend_name,
            "sample_files": files[:18],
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

    @app.get("/download/bean.zip")
    def download_bean() -> Response:
        zip_bytes, _ = build_bean_zip_bytes(base_dir)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="bean-orchestrator.zip"'
            },
        )

    @app.post("/api/online/test-connection")
    def online_test_connection(req: OnlineTestRequest) -> dict[str, Any]:
        ptype = req.name.strip().lower()
        model = req.model.strip() or _default_model_for(ptype)
        env_var = "ONLINE_TEST_KEY" if ptype != "mock" else None
        overrides = {env_var: req.api_key.strip()} if (env_var and req.api_key.strip()) else {}
        cfg = ConfigManager(ephemeral_cfg_root, env_overrides=overrides, isolated=True)
        spec = ProviderSpec(
            id="online_test",
            label=ptype,
            name=ptype,
            model=model,
            base_url=req.base_url.strip() if req.base_url else None,
            api_key_env=env_var,
        )
        try:
            adapter = adapter_factory(spec, cfg)
            ok, msg = adapter.check_connection()
            return {"ok": ok, "message": msg}
        except Exception as exc:
            return {"ok": False, "message": str(exc)}

    @app.post("/api/online/models")
    def online_models(req: OnlineTestRequest) -> dict[str, Any]:
        ok, models, msg = fetch_provider_models(
            name=req.name,
            api_key=req.api_key,
            base_url=req.base_url,
        )
        return {"ok": ok, "models": models, "message": msg}

    @app.get("/api/online/runs")
    def list_online_runs() -> dict[str, Any]:
        return {
            "storage_backend": session_store.backend_name,
            "runs": _store_op(lambda: session_store.list_recent(limit=15)),
        }

    @app.post("/api/online/runs")
    def start_online_run(req: OnlineStartRunRequest) -> dict[str, Any]:
        specs, _ = _build_specs_and_env(req.connections)
        if not specs:
            raise HTTPException(status_code=400, detail="Enable at least one AI connection.")

        session_id = uuid.uuid4().hex[:12]
        state = RunState(
            run_id=session_id,
            goal=req.goal.strip(),
            workspace=f"session://{session_id}",
            strategy=req.strategy,
            providers=[p.model_copy(deep=True) for p in specs],
            status=RunStatus.RUNNING,
            max_total_steps=req.max_total_steps,
            # Online studio always disables server shell commands for multi-tenant safety.
            allow_commands=False,
        )
        ctx = StepContext()
        state_dict = state.model_dump(mode="json")
        record = SessionRecord(
            session_id=session_id,
            goal=state.goal,
            status=state.status.value,
            step_count=0,
            handoff_count=0,
            state=state_dict,
            step_ctx=ctx.model_dump(mode="json"),
            handoff_markdown="",
            files={},
        )
        saved = _store_op(lambda: session_store.create(record))
        return {
            "started": True,
            **_serialize_record(saved, session_store.backend_name),
        }

    @app.post("/api/online/runs/{session_id}/step")
    def step_online_run(session_id: str, req: OnlineStepRequest) -> dict[str, Any]:
        record = _get_record_or_404(session_id)

        state = RunState.model_validate(record.state)
        ctx = (
            StepContext.model_validate(record.step_ctx)
            if record.step_ctx
            else StepContext(saw_limit_error=bool(state.exhausted_providers))
        )
        if record.status != RunStatus.RUNNING.value or state.status != RunStatus.RUNNING:
            return _serialize_record(record, session_store.backend_name)

        env_overrides = _env_overrides_for_specs(state.providers, req.connections)
        job_error = ""

        with tempfile.TemporaryDirectory(prefix="bean_step_") as tmpdir:
            ws = Path(tmpdir).resolve()
            _materialize_workspace(ws, record.files, record.handoff_markdown)
            state.workspace = str(ws)
            state.allow_commands = False
            cfg = ConfigManager(ws, env_overrides=env_overrides, isolated=True)
            orch = ProjectOrchestrator(
                workspace_dir=ws,
                config=cfg,
                adapter_factory=adapter_factory,
            )
            try:
                state, ctx = orch.step_once(state, ctx, max_retries=1)
                updated_files = _collect_workspace_files(ws)
                handoff_md = (
                    orch.handoff_path.read_text(encoding="utf-8")
                    if orch.handoff_path.exists()
                    else record.handoff_markdown
                )
            except Exception as exc:
                job_error = str(exc)
                state.status = RunStatus.FAILED
                state.error_message = job_error
                updated_files = _collect_workspace_files(ws) or record.files
                handoff_md = record.handoff_markdown

        state_dict = state.model_dump(mode="json")
        state_dict["workspace"] = f"session://{session_id}"
        record.status = state.status.value
        record.step_count = state.step_count
        record.handoff_count = len(state.handoffs)
        record.state = state_dict
        record.step_ctx = ctx.model_dump(mode="json")
        record.handoff_markdown = handoff_md
        record.files = updated_files

        saved = _store_op(lambda: session_store.update(record))
        return _serialize_record(saved, session_store.backend_name, job_error=job_error)

    @app.get("/api/online/runs/{session_id}")
    def get_online_run(session_id: str) -> dict[str, Any]:
        record = _get_record_or_404(session_id)
        return _serialize_record(record, session_store.backend_name)

    @app.post("/api/online/runs/{session_id}/stop")
    def stop_online_run(session_id: str) -> dict[str, Any]:
        record = _get_record_or_404(session_id, not_found_msg="Online session not found.")
        if record.status == RunStatus.RUNNING.value:
            record.status = RunStatus.PAUSED.value
            record.state["status"] = RunStatus.PAUSED.value
            record.state["error_message"] = "Build stopped by user."
            record = _store_op(lambda: session_store.update(record))
        return {
            "stopped": True,
            **_serialize_record(record, session_store.backend_name),
        }

    @app.get("/api/online/runs/{session_id}/file")
    def read_online_file(session_id: str, path: str = Query(...)) -> dict[str, Any]:
        record = _get_record_or_404(session_id, not_found_msg="Online session not found.")
        clean = Path(path).as_posix().lstrip("/")
        parts = Path(clean).parts
        if not clean or ".." in parts or (parts and parts[0] == ".bean") or clean not in record.files:
            raise HTTPException(status_code=404, detail="File not found.")
        content = record.files[clean]
        if len(content) > 80_000:
            content = content[:80_000] + "\n\n... [truncated]"
        return {"path": clean, "content": content}

    @app.get("/api/online/runs/{session_id}/download")
    def download_online_project(session_id: str) -> Response:
        record = _get_record_or_404(session_id, not_found_msg="Online session not found.")
        zip_bytes = build_files_zip_bytes(
            record.files,
            project_name=f"bean-project-{session_id}",
        )
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="bean-project-{session_id}.zip"'
            },
        )

    return app
