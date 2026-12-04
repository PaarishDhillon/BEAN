"""FastAPI backend for Bean's public download portal and online browser studio."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, TypeVar

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from bean import __version__
from bean.config import DEFAULT_PROVIDER_SPECS, ConfigManager, parse_env_file
from bean.models import ProviderSpec, RunState, RunStatus, StepContext, StrategyMode
from bean.orchestrator import AdapterFactory, ProjectOrchestrator
from bean.providers import create_adapter
from bean.providers.discovery import fetch_provider_models
from bean.site.auth import (
    AuthUser,
    AuthVerifier,
    SupabaseAuthVerifier,
    TokenQuota,
    clean_env_value,
    normalize_supabase_origin,
)
from bean.site.hosted import (
    build_hosted_specs_and_env,
    env_overrides_and_multipliers_for_hosted,
    get_hosted_daily_token_limit,
    load_hosted_catalog,
)
from bean.site.packager import build_bean_zip_bytes, build_files_zip_bytes
from bean.site.store import SessionRecord, SessionStore, create_session_store
from bean.tools import scan_workspace_files

STATIC_DIR = Path(__file__).parent / "static"
ASSETS_DIR = Path(__file__).parent / "assets"
SUPABASE_ENV_KEYS = (
    "SUPABASE_URL",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_KEY",
    "SUPABASE_ANON_KEY",
    "SUPABASE_PUBLISHABLE_KEY",
    "SUPABASE_TABLE",
    "SUPABASE_USAGE_TABLE",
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
    mode: str = Field(default="auto")  # "auto" | "hosted" | "byok" | "mock"
    hosted_model_ids: list[str] = Field(default_factory=list)
    connections: list[OnlineConnectionInput] = Field(default_factory=list)


class OnlineStepRequest(BaseModel):
    connections: list[OnlineConnectionInput] = Field(default_factory=list)


class OnlineTestRequest(BaseModel):
    name: str = Field(min_length=1)
    model: str = ""
    api_key: str = ""
    base_url: str | None = None


def _load_site_env_if_present(root_dir: Path) -> None:
    """Load only SUPABASE_* and HOSTED_* vars from root .env (never personal AI keys)."""
    env_file = root_dir / ".env"
    if not env_file.is_file():
        return
    parsed = parse_env_file(env_file)
    for key, raw_val in parsed.items():
        if key in SUPABASE_ENV_KEYS or key.startswith("HOSTED_"):
            val = raw_val.strip()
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
    quota: TokenQuota | None = None,
    step_tokens: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state_dict = dict(record.state)
    state_dict["workspace"] = f"session://{record.session_id}"
    status_val = str(state_dict.get("status") or record.status)
    running = status_val == RunStatus.RUNNING.value
    payload: dict[str, Any] = {
        "session_id": record.session_id,
        "running": running,
        "done": not running,
        "stopping": False,
        "run_mode": record.run_mode,
        "storage_backend": backend_name,
        "job_error": job_error,
        "state": state_dict,
        "handoff_markdown": record.handoff_markdown,
        "files": sorted(record.files.keys()),
    }
    if quota is not None:
        payload["quota"] = quota.to_public_dict()
    if step_tokens is not None:
        payload["step_tokens"] = step_tokens
    return payload


def _extract_bearer_token(authorization: str | None) -> str:
    if not authorization:
        return ""
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def _resolve_public_anon_key() -> str:
    candidate = clean_env_value(
        os.environ.get("SUPABASE_ANON_KEY") or os.environ.get("SUPABASE_PUBLISHABLE_KEY")
    )
    if candidate.startswith("sb_secret_"):
        return ""
    return candidate


def _create_default_auth_verifier() -> AuthVerifier | None:
    supa_url = normalize_supabase_origin(os.environ.get("SUPABASE_URL"))
    api_key = clean_env_value(
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        or os.environ.get("SUPABASE_KEY")
        or _resolve_public_anon_key()
    )
    if supa_url and api_key:
        return SupabaseAuthVerifier(supabase_url=supa_url, api_key=api_key)
    return None


def create_site_app(
    root_dir: Path | str | None = None,
    sessions_dir: Path | str | None = None,
    store: SessionStore | None = None,
    auth_verifier: AuthVerifier | None = None,
    adapter_factory: AdapterFactory = create_adapter,
) -> FastAPI:
    """Create the public Bean download + Google-authenticated hosted studio FastAPI app."""
    base_dir = Path(root_dir or Path.cwd()).resolve()
    if store is None:
        _load_site_env_if_present(base_dir)
    session_store = store or create_session_store(sessions_dir=sessions_dir)
    verifier = auth_verifier if auth_verifier is not None else _create_default_auth_verifier()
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

    def _optional_user(authorization: str | None) -> AuthUser | None:
        token = _extract_bearer_token(authorization)
        if not token:
            return None
        if verifier is None:
            raise HTTPException(status_code=503, detail="Google Auth is not configured on this server.")
        try:
            return verifier.verify(token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Auth error: {exc}") from exc

    def _require_user(authorization: str | None) -> AuthUser:
        user = _optional_user(authorization)
        if user is None:
            raise HTTPException(
                status_code=401,
                detail="Please sign in with Google to use free hosted AI models and track your tokens.",
            )
        return user

    def _get_record_for_access(
        session_id: str,
        authorization: str | None,
        not_found_msg: str = "Online session not found or expired.",
    ) -> tuple[SessionRecord, AuthUser | None]:
        record = _store_op(lambda: session_store.get(session_id))
        if record is None:
            raise HTTPException(status_code=404, detail=not_found_msg)
        if record.user_id:
            user = _require_user(authorization)
            if user.user_id != record.user_id:
                raise HTTPException(status_code=403, detail="This online build belongs to another account.")
            return record, user
        return record, _optional_user(authorization)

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
        hosted_models, _ = load_hosted_catalog()
        public_supa_url = normalize_supabase_origin(os.environ.get("SUPABASE_URL"))
        public_anon_key = _resolve_public_anon_key()
        exe_url = clean_env_value(os.environ.get("BEAN_EXE_URL"))
        standalone_exe = base_dir / "dist" / "Bean-win-x64.exe"
        launcher_exe = (
            ASSETS_DIR / "Bean-Setup.exe"
            if (ASSETS_DIR / "Bean-Setup.exe").is_file()
            else base_dir / "bean" / "site" / "assets" / "Bean-Setup.exe"
        )
        if exe_url:
            exe_name, exe_size_kb, exe_kind = "Bean-win-x64.exe", None, "standalone-release"
        elif standalone_exe.is_file():
            exe_name = standalone_exe.name
            exe_size_kb = round(standalone_exe.stat().st_size / 1024, 1)
            exe_kind = "standalone"
        elif launcher_exe.is_file():
            exe_name = launcher_exe.name
            exe_size_kb = round(launcher_exe.stat().st_size / 1024, 1)
            exe_kind = "windows-launcher"
        else:
            exe_name, exe_size_kb, exe_kind = "Bean-Setup.exe", None, "unavailable"

        return {
            "version": __version__,
            "package_name": "bean-orchestrator.zip",
            "file_count": len(files),
            "size_kb": round(len(zip_bytes) / 1024, 1),
            "exe_name": exe_name,
            "exe_size_kb": exe_size_kb,
            "exe_kind": exe_kind,
            "exe_url": "/download/bean.exe",
            "storage_backend": session_store.backend_name,
            "auth_enabled": bool(public_supa_url and public_anon_key) or auth_verifier is not None,
            "supabase_url": public_supa_url if public_anon_key else "",
            "supabase_anon_key": public_anon_key,
            "hosted_models": [m.public_info() for m in hosted_models],
            "hosted_daily_token_limit": get_hosted_daily_token_limit(),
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

    @app.get("/api/online/me")
    def get_online_me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        user = _optional_user(authorization)
        if user is None:
            return {"authenticated": False, "user": None, "quota": None}
        daily_limit = get_hosted_daily_token_limit()
        quota = _store_op(
            lambda: session_store.get_user_usage(
                user.user_id, email=user.email, default_limit=daily_limit
            )
        )
        return {
            "authenticated": True,
            "user": user.model_dump(),
            "quota": quota.to_public_dict(),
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

    @app.get("/download/bean.exe", response_model=None)
    def download_bean_exe() -> Response:
        exe_url = clean_env_value(os.environ.get("BEAN_EXE_URL"))
        if exe_url:
            return RedirectResponse(url=exe_url, status_code=302)
        standalone_exe = base_dir / "dist" / "Bean-win-x64.exe"
        if standalone_exe.is_file():
            return Response(
                content=standalone_exe.read_bytes(),
                media_type="application/vnd.microsoft.portable-executable",
                headers={
                    "Content-Disposition": f'attachment; filename="{standalone_exe.name}"'
                },
            )
        launcher_exe = (
            ASSETS_DIR / "Bean-Setup.exe"
            if (ASSETS_DIR / "Bean-Setup.exe").is_file()
            else base_dir / "bean" / "site" / "assets" / "Bean-Setup.exe"
        )
        if launcher_exe.is_file():
            return Response(
                content=launcher_exe.read_bytes(),
                media_type="application/vnd.microsoft.portable-executable",
                headers={
                    "Content-Disposition": f'attachment; filename="{launcher_exe.name}"'
                },
            )
        raise HTTPException(status_code=404, detail="Windows executable has not been built yet.")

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
    def list_online_runs(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        user = _optional_user(authorization)
        uid = user.user_id if user is not None else None
        return {
            "storage_backend": session_store.backend_name,
            "runs": _store_op(lambda: session_store.list_recent(limit=15, user_id=uid)),
        }

    @app.post("/api/online/runs")
    def start_online_run(
        req: OnlineStartRunRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        req_mode = req.mode.strip().lower()
        if req_mode == "auto":
            enabled_conns = [c for c in req.connections if c.enabled]
            if enabled_conns:
                req_mode = (
                    "mock"
                    if all(c.name.strip().lower() == "mock" for c in enabled_conns)
                    else "byok"
                )
            elif load_hosted_catalog()[0]:
                req_mode = "hosted"
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Enable at least one AI connection in Browser AI Pipeline (or run Mock Handoff Demo).",
                )

        user: AuthUser | None = _optional_user(authorization)
        quota: TokenQuota | None = None

        if req_mode == "hosted":
            if user is None:
                raise HTTPException(
                    status_code=401,
                    detail="Please sign in with Google to run free hosted AI models.",
                )
            daily_limit = get_hosted_daily_token_limit()
            quota = _store_op(
                lambda: session_store.get_user_usage(
                    user.user_id, email=user.email, default_limit=daily_limit
                )
            )
            if quota.daily_remaining <= 0:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Daily free token limit reached ({quota.daily_tokens_used:,} / "
                        f"{quota.daily_limit:,} tokens). Try again tomorrow (UTC) or use "
                        "Browser AI Pipeline keys."
                    ),
                )
            specs, _, _ = build_hosted_specs_and_env(req.hosted_model_ids or None)
            if not specs:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "No free hosted models are configured on this server yet. "
                        "Use Browser AI Pipeline with your own free key (or Mock Handoff Demo)."
                    ),
                )
        else:
            specs, _ = _build_specs_and_env(req.connections)
            if not specs:
                raise HTTPException(status_code=400, detail="Enable at least one AI connection.")
            if user is not None:
                daily_limit = get_hosted_daily_token_limit()
                quota = _store_op(
                    lambda: session_store.get_user_usage(
                        user.user_id, email=user.email, default_limit=daily_limit
                    )
                )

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
        record = SessionRecord(
            session_id=session_id,
            goal=state.goal,
            status=state.status.value,
            step_count=0,
            handoff_count=0,
            user_id=user.user_id if user is not None else "",
            user_email=user.email if user is not None else "",
            run_mode=req_mode,
            state=state.model_dump(mode="json"),
            step_ctx=ctx.model_dump(mode="json"),
            handoff_markdown="",
            files={},
        )
        saved = _store_op(lambda: session_store.create(record))
        return {
            "started": True,
            **_serialize_record(saved, session_store.backend_name, quota=quota),
        }

    @app.post("/api/online/runs/{session_id}/step")
    def step_online_run(
        session_id: str,
        req: OnlineStepRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        record, user = _get_record_for_access(session_id, authorization)

        state = RunState.model_validate(record.state)
        ctx = (
            StepContext.model_validate(record.step_ctx)
            if record.step_ctx
            else StepContext(saw_limit_error=bool(state.exhausted_providers))
        )
        quota: TokenQuota | None = None
        daily_limit = get_hosted_daily_token_limit()

        if record.run_mode == "hosted":
            owner = user or _require_user(authorization)
            quota = _store_op(
                lambda: session_store.get_user_usage(
                    owner.user_id, email=owner.email, default_limit=daily_limit
                )
            )
            if record.status == RunStatus.RUNNING.value and quota.daily_remaining <= 0:
                state.status = RunStatus.PAUSED_LIMITS
                state.error_message = (
                    f"Daily free token allowance reached ({quota.daily_tokens_used:,} / "
                    f"{quota.daily_limit:,} tokens). Resume tomorrow (UTC) or switch to your own API key."
                )
                record.status = state.status.value
                record.state = state.model_dump(mode="json")
                record.state["workspace"] = f"session://{session_id}"
                saved = _store_op(lambda: session_store.update(record))
                return _serialize_record(saved, session_store.backend_name, quota=quota)

        if record.status != RunStatus.RUNNING.value or state.status != RunStatus.RUNNING:
            return _serialize_record(record, session_store.backend_name, quota=quota)

        multipliers: dict[str, float] = {}
        if record.run_mode == "hosted":
            env_overrides, multipliers = env_overrides_and_multipliers_for_hosted(state.providers)
        else:
            env_overrides = _env_overrides_for_specs(state.providers, req.connections)

        job_error = ""
        prev_turns = len(state.turns)
        prev_steps = state.step_count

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
                state, ctx = orch.step_once(state, ctx, max_retries=0)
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

        step_tokens: dict[str, Any] | None = None
        if user is not None:
            new_turns = state.turns[prev_turns:]
            turn_with_usage = next((t for t in new_turns if t.event_type in ("turn", "finish")), None)
            if turn_with_usage is not None:
                in_tok = turn_with_usage.usage.input_tokens
                out_tok = turn_with_usage.usage.output_tokens
                tot_tok = turn_with_usage.usage.total_tokens or (in_tok + out_tok)
                if tot_tok == 0 and state.step_count > prev_steps:
                    # Fallback if an obscure free provider omits usage metadata.
                    approx_out = max(20, len(turn_with_usage.assistant_text or "") // 4)
                    in_tok = 150
                    out_tok = approx_out
                    tot_tok = in_tok + out_tok
                matched_spec = next(
                    (
                        sp
                        for sp in state.providers
                        if (sp.label or sp.name) == turn_with_usage.provider
                        and sp.model == turn_with_usage.model
                    ),
                    None,
                )
                spec_key = (
                    f"{matched_spec.id}:{matched_spec.name}:{matched_spec.model}"
                    if matched_spec
                    else turn_with_usage.model
                )
                weight = multipliers.get(spec_key, multipliers.get(turn_with_usage.model, 1.0))
                weighted = max(1, round(tot_tok * weight)) if tot_tok > 0 else 0
                model_key = f"{turn_with_usage.provider}:{turn_with_usage.model}"
                quota = _store_op(
                    lambda: session_store.record_user_tokens(
                        user_id=user.user_id,
                        email=user.email,
                        model_key=model_key,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
                        weighted_tokens=weighted,
                        default_limit=daily_limit,
                    )
                )
                step_tokens = {
                    "model_key": model_key,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": tot_tok,
                    "weighted_tokens": weighted,
                }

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
        return _serialize_record(
            saved,
            session_store.backend_name,
            job_error=job_error,
            quota=quota,
            step_tokens=step_tokens,
        )

    @app.get("/api/online/runs/{session_id}")
    def get_online_run(
        session_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        record, _ = _get_record_for_access(session_id, authorization)
        return _serialize_record(record, session_store.backend_name)

    @app.post("/api/online/runs/{session_id}/stop")
    def stop_online_run(
        session_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        record, _ = _get_record_for_access(
            session_id, authorization, not_found_msg="Online session not found."
        )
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
    def read_online_file(
        session_id: str,
        path: str = Query(...),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        record, _ = _get_record_for_access(
            session_id, authorization, not_found_msg="Online session not found."
        )
        clean = Path(path).as_posix().lstrip("/")
        parts = Path(clean).parts
        if not clean or ".." in parts or (parts and parts[0] == ".bean") or clean not in record.files:
            raise HTTPException(status_code=404, detail="File not found.")
        content = record.files[clean]
        if len(content) > 80_000:
            content = content[:80_000] + "\n\n... [truncated]"
        return {"path": clean, "content": content}

    @app.get("/api/online/runs/{session_id}/download")
    def download_online_project(
        session_id: str,
        authorization: str | None = Header(default=None),
    ) -> Response:
        record, _ = _get_record_for_access(
            session_id, authorization, not_found_msg="Online session not found."
        )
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
