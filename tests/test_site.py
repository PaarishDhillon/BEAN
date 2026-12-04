"""Tests for public Bean download site, stateless online studio, and Supabase store."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from fastapi.testclient import TestClient

from bean.config import ConfigManager
from bean.models import ProviderSpec, RunState, RunStatus, StepContext, StrategyMode
from bean.orchestrator import ProjectOrchestrator
from bean.providers import create_adapter
from bean.providers.mock import MockProviderAdapter
from bean.site.app import create_site_app
from bean.site.auth import AuthUser, AuthVerifier, SupabaseAuthVerifier
from bean.site.store import (
    LocalFileSessionStore,
    SessionRecord,
    SupabaseSessionStore,
    create_session_store,
)


def _mock_factory(spec: ProviderSpec, config: ConfigManager):
    return MockProviderAdapter(model=spec.model, name=spec.name)


def test_download_zip_excludes_secrets_and_local_state(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='bean'\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Bean\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=SUPER_SECRET_LEAK\n", encoding="utf-8")
    (tmp_path / "bean.config.json").write_text('{"providers": []}', encoding="utf-8")
    (tmp_path / "bean").mkdir()
    (tmp_path / "bean" / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "bean" / "__pycache__").mkdir()
    (tmp_path / "bean" / "__pycache__" / "x.cpython-315.pyc").write_bytes(b"123")
    (tmp_path / "projects" / "secret_app").mkdir(parents=True)
    (tmp_path / "projects" / "secret_app" / "note.txt").write_text("private", encoding="utf-8")

    static_dir = tmp_path / "bean" / "site" / "static"
    static_dir.mkdir(parents=True)
    real_html = Path(__file__).resolve().parent.parent / "bean" / "site" / "static" / "index.html"
    (static_dir / "index.html").write_text(real_html.read_text(encoding="utf-8"), encoding="utf-8")

    app = create_site_app(
        root_dir=tmp_path,
        sessions_dir=tmp_path / "_sessions",
        adapter_factory=_mock_factory,
    )
    client = TestClient(app)

    info = client.get("/api/site/info")
    assert info.status_code == 200
    assert info.json()["file_count"] >= 4
    assert info.json()["storage_backend"] == "local"

    dl = client.get("/download/bean.zip")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        names = zf.namelist()
    assert "bean-orchestrator/pyproject.toml" in names
    assert "bean-orchestrator/bean/__init__.py" in names
    assert not any(".env" == Path(n).name for n in names)
    assert not any("bean.config.json" in n for n in names)
    assert not any("projects/" in n for n in names)
    assert not any("__pycache__" in n for n in names)
    assert not any(n.endswith(".exe") for n in names)


def test_online_studio_isolates_keys_disables_shell_and_exports_project_zip(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "HOST_SECRET_SHOULD_NOT_LEAK")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=HOST_FILE_SECRET\n", encoding="utf-8")

    sessions_dir = tmp_path / "_sessions"
    app = create_site_app(
        root_dir=tmp_path,
        sessions_dir=sessions_dir,
        adapter_factory=_mock_factory,
    )
    client = TestClient(app)

    real_app = create_site_app(
        root_dir=tmp_path,
        sessions_dir=sessions_dir,
        adapter_factory=create_adapter,
    )
    real_client = TestClient(real_app)
    leak_check = real_client.post(
        "/api/online/test-connection",
        json={"name": "gemini", "model": "gemini-3.5-flash-lite", "api_key": ""},
    )
    assert leak_check.status_code == 200
    assert leak_check.json()["ok"] is False
    assert "Missing API key" in leak_check.json()["message"]

    connections = [
        {"id": "m1", "label": "Mock 1", "name": "mock", "model": "mock-limit-demo", "enabled": True},
        {"id": "m2", "label": "Mock 2", "name": "mock", "model": "mock-project-builder", "enabled": True},
    ]
    start_res = client.post(
        "/api/online/runs",
        json={
            "goal": "Build a greeting app online",
            "strategy": "failover",
            "max_total_steps": 10,
            "connections": connections,
        },
    )
    assert start_res.status_code == 200
    sid = start_res.json()["session_id"]
    assert start_res.json()["running"] is True

    state_payload = None
    for _ in range(15):
        step_res = client.post(
            f"/api/online/runs/{sid}/step",
            json={"connections": connections},
        )
        assert step_res.status_code == 200
        state_payload = step_res.json()
        if state_payload["done"]:
            break

    assert state_payload is not None
    assert state_payload["done"] is True
    assert state_payload["state"]["status"] == "completed"
    assert state_payload["state"]["allow_commands"] is False
    assert len(state_payload["state"]["handoffs"]) == 1
    assert "app.py" in state_payload["files"]
    assert "README.md" in state_payload["files"]
    assert state_payload["state"]["workspace"] == f"session://{sid}"

    recent = client.get("/api/online/runs")
    assert recent.status_code == 200
    assert any(r["session_id"] == sid for r in recent.json()["runs"])

    f_res = client.get(f"/api/online/runs/{sid}/file", params={"path": "app.py"})
    assert f_res.status_code == 200
    assert "def greet" in f_res.json()["content"]

    assert client.get(f"/api/online/runs/{sid}/file", params={"path": ".bean/state.json"}).status_code == 404
    assert client.get(f"/api/online/runs/{sid}/file", params={"path": "../secret.txt"}).status_code == 404

    proj_zip = client.get(f"/api/online/runs/{sid}/download")
    assert proj_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(proj_zip.content)) as zf:
        proj_names = zf.namelist()
    assert f"bean-project-{sid}/app.py" in proj_names
    assert f"bean-project-{sid}/README.md" in proj_names
    assert not any(".bean" in n for n in proj_names)


def test_online_studio_stop_halts_step_loop(tmp_path: Path) -> None:
    app = create_site_app(
        root_dir=tmp_path,
        sessions_dir=tmp_path / "_sessions",
        adapter_factory=_mock_factory,
    )
    client = TestClient(app)
    conns = [
        {"id": "m1", "label": "Mock", "name": "mock", "model": "mock-project-builder", "enabled": True}
    ]
    start = client.post(
        "/api/online/runs",
        json={"goal": "Stop midway", "strategy": "failover", "max_total_steps": 10, "connections": conns},
    )
    sid = start.json()["session_id"]

    stop = client.post(f"/api/online/runs/{sid}/stop")
    assert stop.status_code == 200
    assert stop.json()["done"] is True
    assert stop.json()["state"]["status"] == "paused"

    after = client.post(f"/api/online/runs/{sid}/step", json={"connections": conns})
    assert after.status_code == 200
    assert after.json()["state"]["step_count"] == 0
    assert after.json()["done"] is True


def test_supabase_session_store_postgrest_roundtrip(tmp_path: Path, monkeypatch) -> None:
    db_rows: dict[str, dict[str, Any]] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["apikey"] == "supa-service-key"
        assert request.headers["Authorization"] == "Bearer supa-service-key"
        assert request.url.path == "/rest/v1/bean_online_sessions"
        qs = parse_qs(urlparse(str(request.url)).query)

        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            db_rows[body["session_id"]] = dict(body)
            return httpx.Response(201, json=[db_rows[body["session_id"]]])

        if request.method == "GET":
            if "session_id" in qs:
                sid = qs["session_id"][0].removeprefix("eq.")
                row = db_rows.get(sid)
                return httpx.Response(200, json=[row] if row else [])
            rows = sorted(db_rows.values(), key=lambda r: r["updated_at"], reverse=True)
            limit = int(qs.get("limit", ["20"])[0])
            return httpx.Response(200, json=rows[:limit])

        if request.method == "PATCH":
            sid = qs["session_id"][0].removeprefix("eq.")
            if sid not in db_rows:
                return httpx.Response(404, json=[])
            patch = json.loads(request.content.decode("utf-8"))
            db_rows[sid].update(patch)
            return httpx.Response(200, json=[db_rows[sid]])

        return httpx.Response(405, json={"error": "method not allowed"})

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    store = SupabaseSessionStore(
        supabase_url="https://example.supabase.co",
        api_key="supa-service-key",
        table="bean_online_sessions",
        client=mock_client,
    )

    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "supa-service-key")
    auto_store = create_session_store()
    assert isinstance(auto_store, SupabaseSessionStore)

    observed_keys: list[str | None] = []

    def _key_checking_factory(spec: ProviderSpec, config: ConfigManager):
        observed_keys.append(config.get_api_key(spec))
        return MockProviderAdapter(model=spec.model, name=spec.name)

    app = create_site_app(
        root_dir=tmp_path,
        store=store,
        adapter_factory=_key_checking_factory,
    )
    client = TestClient(app)
    assert client.get("/health").json()["storage_backend"] == "supabase"

    # Visitor sends a custom BYOK secret per-request; DB must NEVER persist it.
    conns = [
        {
            "id": "g1",
            "label": "Gemini Visitor",
            "name": "gemini",
            "model": "mock-project-builder",
            "api_key": "VISITOR_SECRET_NEVER_SAVED_TO_DB",
            "enabled": True,
        }
    ]
    start = client.post(
        "/api/online/runs",
        json={"goal": "Supabase test build", "strategy": "failover", "max_total_steps": 6, "connections": conns},
    )
    assert start.status_code == 200
    sid = start.json()["session_id"]
    assert "VISITOR_SECRET_NEVER_SAVED_TO_DB" not in json.dumps(db_rows[sid])

    final_payload = None
    for _ in range(10):
        step = client.post(f"/api/online/runs/{sid}/step", json={"connections": conns})
        assert step.status_code == 200
        final_payload = step.json()
        if final_payload["done"]:
            break

    assert final_payload is not None
    assert final_payload["storage_backend"] == "supabase"
    assert final_payload["state"]["status"] == "completed"
    assert "VISITOR_SECRET_NEVER_SAVED_TO_DB" in observed_keys
    assert "VISITOR_SECRET_NEVER_SAVED_TO_DB" not in json.dumps(db_rows[sid])
    assert "app.py" in db_rows[sid]["files"]

    reloaded = store.get(sid)
    assert isinstance(reloaded, SessionRecord)
    assert len(store.list_recent(limit=5)) == 1

    # Modern sb_secret_ keys must send apikey header without Bearer JWT header.
    sb_headers: dict[str, str] = {}

    def _sb_handler(request: httpx.Request) -> httpx.Response:
        sb_headers.update(dict(request.headers))
        return httpx.Response(200, json=[])

    sb_store = SupabaseSessionStore(
        supabase_url='"https://example.supabase.co/rest/v1/"',
        api_key='"sb_secret_modern_key"',
        table="public.bean_online_sessions",
        client=httpx.Client(transport=httpx.MockTransport(_sb_handler)),
    )
    assert sb_store.base_url == "https://example.supabase.co"
    assert sb_store.table == "bean_online_sessions"
    assert sb_store.get("abc") is None
    assert sb_headers.get("apikey") == "sb_secret_modern_key"
    assert "authorization" not in sb_headers

    # Missing table / upstream 404 returns structured 502 JSON instead of opaque 500
    def _err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"code": "PGRST205", "message": "Could not find table"})

    broken_store = SupabaseSessionStore(
        supabase_url="https://example.supabase.co",
        api_key="sb_secret_modern_key",
        client=httpx.Client(transport=httpx.MockTransport(_err_handler)),
    )
    broken_client = TestClient(create_site_app(root_dir=tmp_path, store=broken_store))
    hc = broken_client.get("/api/health", params={"check": "true"})
    assert hc.status_code == 200
    assert hc.json()["storage_ok"] is False
    assert "PGRST205" in hc.json()["detail"]

    runs_err = broken_client.get("/api/online/runs")
    assert runs_err.status_code == 502
    assert "PGRST205" in runs_err.json()["detail"]


def test_orchestrator_step_once_round_robin_handoff(tmp_path: Path) -> None:
    providers = [
        ProviderSpec(id="p1", label="AI One", name="mock", model="mock-project-builder", max_turns_per_slot=1),
        ProviderSpec(id="p2", label="AI Two", name="mock", model="mock-project-builder", max_turns_per_slot=1),
    ]
    state = RunState(
        run_id="rr-test",
        goal="Build greeting files with round robin",
        workspace=str(tmp_path),
        strategy=StrategyMode.ROUND_ROBIN,
        providers=providers,
        status=RunStatus.RUNNING,
        max_total_steps=6,
        allow_commands=False,
    )
    ctx = StepContext()

    for _ in range(6):
        orch = ProjectOrchestrator(
            workspace_dir=tmp_path,
            config=ConfigManager(tmp_path, isolated=True),
            adapter_factory=_mock_factory,
        )
        state, ctx = orch.step_once(state, ctx)
        # Simulate serverless JSON round-trip between steps.
        state = RunState.model_validate(state.model_dump(mode="json"))
        ctx = StepContext.model_validate(ctx.model_dump(mode="json"))
        if state.status != RunStatus.RUNNING:
            break

    assert state.status == RunStatus.COMPLETED
    assert len(state.handoffs) >= 1
    assert state.handoffs[0].from_provider == "AI One"
    assert state.handoffs[0].to_provider == "AI Two"


class _FakeVerifier(AuthVerifier):
    def __init__(self, users: dict[str, AuthUser]) -> None:
        self.users = users

    def verify(self, access_token: str) -> AuthUser:
        if access_token not in self.users:
            raise PermissionError("Invalid test token")
        return self.users[access_token]


def test_hosted_free_models_google_auth_token_metering_and_isolation(
    tmp_path: Path, monkeypatch
) -> None:
    # Personal local keys in env must stay separate; only HOSTED_* env vars power hosted pool.
    monkeypatch.setenv("HOSTED_GEMINI_API_KEY", "HOSTED_SECRET_GEMINI")
    monkeypatch.setenv("HOSTED_GEMINI_MODEL", "mock-limit-demo")
    monkeypatch.setenv("HOSTED_GEMINI_MULTIPLIER", "1.0")
    monkeypatch.setenv("HOSTED_OPENROUTER_API_KEY", "HOSTED_SECRET_OPENROUTER")
    monkeypatch.setenv("HOSTED_OPENROUTER_MODEL", "mock-project-builder")
    monkeypatch.setenv("HOSTED_OPENROUTER_MULTIPLIER", "2.0")
    monkeypatch.setenv("HOSTED_DAILY_TOKEN_LIMIT", "1200")
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "public-anon-key-safe")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "super-secret-service-role")

    verifier = _FakeVerifier(
        {
            "alice-jwt": AuthUser(user_id="uid_alice", email="alice@gmail.com", name="Alice"),
            "bob-jwt": AuthUser(user_id="uid_bob", email="bob@gmail.com", name="Bob"),
        }
    )

    seen_hosted_keys: list[str | None] = []

    def _hosted_mock_factory(spec: ProviderSpec, config: ConfigManager):
        seen_hosted_keys.append(config.get_api_key(spec))
        return MockProviderAdapter(model=spec.model, name=spec.name)

    app = create_site_app(
        root_dir=tmp_path,
        store=LocalFileSessionStore(tmp_path / "_sessions"),
        auth_verifier=verifier,
        adapter_factory=_hosted_mock_factory,
    )
    client = TestClient(app)

    # /api/site/info exposes hosted model metadata & anon key, NEVER server secrets.
    info = client.get("/api/site/info")
    assert info.status_code == 200
    info_json = info.json()
    assert info_json["auth_enabled"] is True
    assert info_json["supabase_anon_key"] == "public-anon-key-safe"
    assert "HOSTED_SECRET_GEMINI" not in json.dumps(info_json)
    assert "super-secret-service-role" not in json.dumps(info_json)
    assert [m["id"] for m in info_json["hosted_models"]] == ["hosted_gemini", "hosted_openrouter"]

    # Unauthenticated visitor cannot run hosted backend models
    anon_start = client.post(
        "/api/online/runs",
        json={"goal": "Hosted build", "mode": "hosted", "hosted_model_ids": ["hosted_gemini"]},
    )
    assert anon_start.status_code == 401

    alice_hdr = {"Authorization": "Bearer alice-jwt"}
    bob_hdr = {"Authorization": "Bearer bob-jwt"}

    me = client.get("/api/online/me", headers=alice_hdr)
    assert me.status_code == 200
    assert me.json()["authenticated"] is True
    assert me.json()["quota"]["daily_limit"] == 1200

    # Alice starts a hosted free multi-AI failover build with zero browser API keys
    start = client.post(
        "/api/online/runs",
        headers=alice_hdr,
        json={
            "goal": "Build app using hosted free pool",
            "mode": "hosted",
            "hosted_model_ids": ["hosted_gemini", "hosted_openrouter"],
            "max_total_steps": 10,
        },
    )
    assert start.status_code == 200
    sid = start.json()["session_id"]

    # Bob cannot access, step, or download Alice's run
    assert client.get(f"/api/online/runs/{sid}", headers=bob_hdr).status_code == 403
    assert client.post(f"/api/online/runs/{sid}/step", headers=bob_hdr, json={}).status_code == 403
    assert client.get(f"/api/online/runs/{sid}/download", headers=bob_hdr).status_code == 403
    assert client.get("/api/online/runs", headers=bob_hdr).json()["runs"] == []

    # Alice drives the hosted run to completion across Gemini -> OpenRouter handoff
    last_payload = None
    for _ in range(10):
        step = client.post(f"/api/online/runs/{sid}/step", headers=alice_hdr, json={})
        assert step.status_code == 200
        last_payload = step.json()
        if last_payload["done"]:
            break

    assert last_payload is not None
    assert last_payload["state"]["status"] == "completed"
    assert "HOSTED_SECRET_GEMINI" in seen_hosted_keys
    assert "HOSTED_SECRET_OPENROUTER" in seen_hosted_keys

    # Quota reflects exact model token counts + multiplier (gemini=200*1, openrouter=460*2 = 1120 used)
    quota = last_payload["quota"]
    assert quota["total_tokens_used"] == 660
    assert quota["daily_tokens_used"] == 1120
    assert quota["daily_remaining"] == 80
    assert "Gemini Free:mock-limit-demo" in quota["usage_by_model"]
    assert "OpenRouter Free:mock-project-builder" in quota["usage_by_model"]
    assert quota["usage_by_model"]["OpenRouter Free:mock-project-builder"]["weighted_tokens"] == 920

    # Download works with Alice's Authorization header
    dl = client.get(f"/api/online/runs/{sid}/download", headers=alice_hdr)
    assert dl.status_code == 200

    # Exhaust Alice's remaining 80 tokens -> next hosted run returns 429, while Mock/BYOK still works
    monkeypatch.setenv("HOSTED_DAILY_TOKEN_LIMIT", "1120")
    blocked = client.post(
        "/api/online/runs",
        headers=alice_hdr,
        json={"goal": "Exceed quota", "mode": "hosted", "hosted_model_ids": ["hosted_gemini"]},
    )
    assert blocked.status_code == 429

    byok_fallback = client.post(
        "/api/online/runs",
        headers=alice_hdr,
        json={
            "goal": "Fallback mock",
            "mode": "mock",
            "connections": [{"name": "mock", "model": "mock-project-builder", "enabled": True}],
        },
    )
    assert byok_fallback.status_code == 200


def test_supabase_user_usage_and_auth_verifier_roundtrip() -> None:
    usage_rows: dict[str, dict[str, Any]] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/v1/user":
            if request.headers.get("Authorization") == "Bearer valid-google-jwt":
                return httpx.Response(
                    200,
                    json={
                        "id": "usr_123",
                        "email": "dev@gmail.com",
                        "user_metadata": {"full_name": "Dev User"},
                    },
                )
            return httpx.Response(401, json={"error": "invalid"})

        if request.url.path == "/rest/v1/bean_user_usage":
            qs = parse_qs(urlparse(str(request.url)).query)
            if request.method == "GET":
                uid = qs["user_id"][0].removeprefix("eq.")
                row = usage_rows.get(uid)
                return httpx.Response(200, json=[row] if row else [])
            if request.method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                usage_rows[body["user_id"]] = dict(body)
                return httpx.Response(201, json=[usage_rows[body["user_id"]]])
            if request.method == "PATCH":
                uid = qs["user_id"][0].removeprefix("eq.")
                patch = json.loads(request.content.decode("utf-8"))
                usage_rows[uid].update(patch)
                return httpx.Response(200, json=[usage_rows[uid]])

        return httpx.Response(404, json={})

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    verifier = SupabaseAuthVerifier(
        supabase_url="https://example.supabase.co/rest/v1",
        api_key="sb_secret_key",
        client=mock_client,
    )
    user = verifier.verify("valid-google-jwt")
    assert user.user_id == "usr_123"
    assert user.email == "dev@gmail.com"

    store = SupabaseSessionStore(
        supabase_url="https://example.supabase.co",
        api_key="sb_secret_key",
        client=mock_client,
    )
    q1 = store.record_user_tokens(
        user_id="usr_123",
        email="dev@gmail.com",
        model_key="gemini:gemini-3.5-flash-lite",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        weighted_tokens=150,
        default_limit=50000,
    )
    assert q1.daily_tokens_used == 150
    q2 = store.record_user_tokens(
        user_id="usr_123",
        email="dev@gmail.com",
        model_key="openrouter:openrouter/free",
        input_tokens=200,
        output_tokens=100,
        total_tokens=300,
        weighted_tokens=450,
        default_limit=50000,
    )
    assert q2.total_tokens_used == 450
    assert q2.daily_tokens_used == 600
    assert q2.usage_by_model["openrouter:openrouter/free"]["weighted_tokens"] == 450


def test_supabase_legacy_schema_fallback_preserves_security(tmp_path: Path) -> None:
    """Pre-migration DBs (without user_id/run_mode) still run mock/BYOK, while hosted runs require schema.sql."""
    legacy_rows: dict[str, dict[str, Any]] = {}
    legacy_cols = {
        "session_id",
        "goal",
        "status",
        "step_count",
        "handoff_count",
        "state",
        "step_ctx",
        "handoff_markdown",
        "files",
        "created_at",
        "updated_at",
    }

    def _legacy_handler(request: httpx.Request) -> httpx.Response:
        qs = parse_qs(urlparse(str(request.url)).query)
        if request.method == "GET":
            if "user_id" in qs or "run_mode" in qs.get("select", [""])[0]:
                return httpx.Response(
                    400,
                    json={"code": "42703", "message": "column bean_online_sessions.run_mode does not exist"},
                )
            return httpx.Response(200, json=list(legacy_rows.values()))
        if request.method in ("POST", "PATCH"):
            body = json.loads(request.content.decode("utf-8"))
            unknown = set(body.keys()) - legacy_cols
            if unknown:
                bad = sorted(unknown)[0]
                return httpx.Response(
                    400,
                    json={
                        "code": "PGRST204",
                        "message": f"Could not find the '{bad}' column of 'bean_online_sessions' in the schema cache",
                    },
                )
            sid = body.get("session_id") or qs["session_id"][0].removeprefix("eq.")
            if request.method == "POST":
                legacy_rows[sid] = dict(body)
                return httpx.Response(201, json=[legacy_rows[sid]])
            legacy_rows[sid].update(body)
            return httpx.Response(200, json=[legacy_rows[sid]])
        return httpx.Response(404, json={})

    store = SupabaseSessionStore(
        supabase_url="https://example.supabase.co",
        api_key="sb_secret_legacy",
        client=httpx.Client(transport=httpx.MockTransport(_legacy_handler)),
    )
    app = create_site_app(
        root_dir=tmp_path,
        store=store,
        auth_verifier=_FakeVerifier({"alice-jwt": AuthUser(user_id="uid_a", email="a@gmail.com")}),
        adapter_factory=_mock_factory,
    )
    client = TestClient(app)

    assert client.get("/api/health", params={"check": "true"}).json()["storage_ok"] is True
    assert client.get("/api/online/runs").status_code == 200

    # Anonymous Mock demo works seamlessly even before running schema.sql migration
    conns = [{"name": "mock", "model": "mock-project-builder", "enabled": True}]
    start = client.post(
        "/api/online/runs",
        json={"goal": "Legacy DB mock build", "mode": "mock", "connections": conns},
    )
    assert start.status_code == 200
    sid = start.json()["session_id"]
    step = client.post(f"/api/online/runs/{sid}/step", json={"connections": conns})
    assert step.status_code == 200

    # Signed-in user listing MUST fail loudly asking for schema.sql instead of leaking rows
    user_list = client.get("/api/online/runs", headers={"Authorization": "Bearer alice-jwt"})
    assert user_list.status_code == 502
    assert "schema.sql" in user_list.json()["detail"]


def test_download_windows_executable_and_redirect(tmp_path: Path, monkeypatch) -> None:
    real_assets = (
        Path(__file__).resolve().parent.parent / "bean" / "site" / "assets" / "Bean-Setup.exe"
    )
    assert real_assets.is_file()

    app = create_site_app(
        root_dir=tmp_path,
        sessions_dir=tmp_path / "_sessions",
        adapter_factory=_mock_factory,
    )
    client = TestClient(app)

    info = client.get("/api/site/info").json()
    assert info["exe_name"] == "Bean-Setup.exe"
    assert info["exe_url"] == "/download/bean.exe"

    exe_resp = client.get("/download/bean.exe")
    assert exe_resp.status_code == 200
    assert exe_resp.content[:2] == b"MZ"
    assert "Bean-Setup.exe" in exe_resp.headers["content-disposition"]

    # Standalone dist/Bean-win-x64.exe takes precedence when present
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "Bean-win-x64.exe").write_bytes(b"MZ_FAKE_STANDALONE_EXE")
    standalone_resp = client.get("/download/bean.exe")
    assert standalone_resp.status_code == 200
    assert standalone_resp.content == b"MZ_FAKE_STANDALONE_EXE"
    assert "Bean-win-x64.exe" in standalone_resp.headers["content-disposition"]

    # BEAN_EXE_URL redirects straight to GitHub Release asset when configured
    monkeypatch.setenv("BEAN_EXE_URL", "https://github.com/PaarishDhillon/BEAN/releases/latest/download/Bean-win-x64.exe")
    redir = client.get("/download/bean.exe", follow_redirects=False)
    assert redir.status_code == 302
    assert "Bean-win-x64.exe" in redir.headers["location"]


def test_signed_in_byok_records_tokens_without_hosted_keys(
    tmp_path: Path, monkeypatch
) -> None:
    for var in (
        "HOSTED_GEMINI_API_KEY",
        "HOSTED_OPENROUTER_API_KEY",
        "HOSTED_GROQ_API_KEY",
        "HOSTED_OPENCODE_API_KEY",
        "HOSTED_OPENAI_API_KEY",
        "HOSTED_ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOSTED_DAILY_TOKEN_LIMIT", "100")
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "public-anon-key-safe")

    seen_keys: list[str | None] = []

    def _byok_mock_factory(spec: ProviderSpec, config: ConfigManager):
        seen_keys.append(config.get_api_key(spec))
        return MockProviderAdapter(model=spec.model, name=spec.name)

    app = create_site_app(
        root_dir=tmp_path,
        store=LocalFileSessionStore(tmp_path / "_sessions"),
        auth_verifier=_FakeVerifier(
            {"alice-jwt": AuthUser(user_id="uid_alice", email="alice@gmail.com")}
        ),
        adapter_factory=_byok_mock_factory,
    )
    client = TestClient(app)

    info = client.get("/api/site/info").json()
    assert info["auth_enabled"] is True
    assert info["hosted_models"] == []

    # Auto mode with empty connections rejects cleanly instead of prompting for hosted login
    empty_auto = client.post(
        "/api/online/runs",
        json={"goal": "Empty auto", "mode": "auto", "connections": []},
    )
    assert empty_auto.status_code == 400

    alice_hdr = {"Authorization": "Bearer alice-jwt"}
    user_conns = [
        {
            "id": "g1",
            "label": "My Free Gemini",
            "name": "gemini",
            "model": "mock-project-builder",
            "api_key": "USER_OWN_GEMINI_KEY",
            "enabled": True,
        }
    ]
    start = client.post(
        "/api/online/runs",
        headers=alice_hdr,
        json={"goal": "Build CLI using BYOK", "mode": "auto", "connections": user_conns},
    )
    assert start.status_code == 200
    assert start.json()["run_mode"] == "byok"
    assert start.json()["quota"] is not None
    sid = start.json()["session_id"]

    last_payload = None
    for _ in range(8):
        step = client.post(
            f"/api/online/runs/{sid}/step",
            headers=alice_hdr,
            json={"connections": user_conns},
        )
        assert step.status_code == 200
        last_payload = step.json()
        if last_payload["done"]:
            break

    assert last_payload is not None
    assert last_payload["state"]["status"] == "completed"
    assert seen_keys and all(k == "USER_OWN_GEMINI_KEY" for k in seen_keys)

    quota = last_payload["quota"]
    expected_tokens = sum(
        t["usage"]["total_tokens"]
        for t in last_payload["state"]["turns"]
        if t["event_type"] in ("turn", "finish")
    )
    assert quota["total_tokens_used"] == expected_tokens == 410
    assert "My Free Gemini:mock-project-builder" in quota["usage_by_model"]

    # Even though 460 > HOSTED_DAILY_TOKEN_LIMIT (100), another BYOK run is never blocked with 429
    second = client.post(
        "/api/online/runs",
        headers=alice_hdr,
        json={"goal": "Second BYOK build", "mode": "byok", "connections": user_conns},
    )
    assert second.status_code == 200

