"""Tests for FastAPI web dashboard endpoints and live mock handoff run."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from bean.config import ConfigManager
from bean.models import ProviderSpec
from bean.providers.mock import MockProviderAdapter
from bean.web.app import create_app


def _mock_factory(spec: ProviderSpec, config: ConfigManager):
    return MockProviderAdapter(model=spec.model, name=spec.name)


def test_web_dashboard_settings_run_and_file_browser(tmp_path: Path) -> None:
    app = create_app(root_dir=tmp_path, adapter_factory=_mock_factory)
    client = TestClient(app)

    # Index HTML loads cleanly
    res = client.get("/")
    assert res.status_code == 200
    assert "Bean" in res.text

    # Save API key and verify response masks secret
    res = client.post(
        "/api/settings/keys",
        json={"keys": {"gemini": "AIzaTopSecret1234"}},
    )
    assert res.status_code == 200
    providers = {p["name"]: p for p in res.json()["providers"]}
    assert providers["gemini"]["ready"] is True
    assert providers["gemini"]["masked_key"] == "AIza...1234"
    assert "AIzaTopSecret1234" not in res.text

    # Start a mock multi-AI handoff build
    res = client.post(
        "/api/runs",
        json={
            "goal": "Build a demo greeting app",
            "workspace": "projects/demo",
            "strategy": "failover",
            "providers": [
                {"name": "mock", "model": "mock-limit-demo", "enabled": True},
                {"name": "mock", "model": "mock-project-builder", "enabled": True},
            ],
        },
    )
    assert res.status_code == 200
    ws = res.json()["workspace"]

    # Poll until background build finishes
    state_data = None
    for _ in range(40):
        poll = client.get("/api/runs/state", params={"workspace": ws})
        assert poll.status_code == 200
        state_data = poll.json()
        if not state_data["running"] and state_data["state"]["status"] == "completed":
            break
        time.sleep(0.05)

    assert state_data is not None
    assert state_data["state"]["status"] == "completed"
    assert len(state_data["state"]["handoffs"]) == 1
    assert "app.py" in state_data["files"]
    assert "README.md" in state_data["files"]

    # Read generated workspace file
    file_res = client.get(
        "/api/workspace/file", params={"workspace": ws, "path": "app.py"}
    )
    assert file_res.status_code == 200
    assert "def greet" in file_res.json()["content"]

    # Path traversal rejected
    bad_res = client.get(
        "/api/workspace/file", params={"workspace": ws, "path": "../../secret.txt"}
    )
    assert bad_res.status_code == 404

    # Runs list includes the completed project
    runs_res = client.get("/api/runs")
    assert runs_res.status_code == 200
    assert len(runs_res.json()["runs"]) == 1

    # Inline key test uses provided override without mutating saved state
    test_res = client.post(
        "/api/providers/test",
        json={"name": "openrouter", "model": "openrouter/free", "api_key": "sk-or-inline"},
    )
    assert test_res.status_code == 200
    assert test_res.json()["ok"] is True


def test_stale_running_detection_and_stop_endpoint(tmp_path: Path) -> None:
    from bean.models import ProviderSpec, RunState, RunStatus
    from bean.orchestrator import ProjectOrchestrator

    stale_ws = tmp_path / "projects" / "stale_demo"
    orch = ProjectOrchestrator(stale_ws, config=ConfigManager(tmp_path))
    orch.save_state(
        RunState(
            run_id="stale1",
            goal="Demo",
            workspace=str(stale_ws),
            providers=[ProviderSpec(name="mock", model="mock-project-builder")],
            status=RunStatus.RUNNING,
            step_count=2,
        )
    )

    app = create_app(root_dir=tmp_path, adapter_factory=_mock_factory)
    client = TestClient(app)

    state_res = client.get("/api/runs/state", params={"workspace": str(stale_ws)})
    assert state_res.status_code == 200
    assert state_res.json()["running"] is False
    assert state_res.json()["state"]["status"] == "interrupted"

    stop_res = client.post("/api/runs/stop", json={"workspace": str(stale_ws)})
    assert stop_res.status_code == 200
    assert orch.load_state().status == RunStatus.PAUSED


def test_dynamic_unlimited_connections_and_modal_behavior(tmp_path: Path) -> None:
    app = create_app(root_dir=tmp_path, adapter_factory=_mock_factory)
    client = TestClient(app)

    # Fresh workspace starts with no hardcoded example accounts or example keys
    settings_res = client.get("/api/settings")
    assert settings_res.status_code == 200
    assert settings_res.json()["providers"] == []

    html = client.get("/").text
    assert "e.target === modal" in html
    assert "Escape" in html
    assert 'placeholder="AIza...' not in html
    assert 'placeholder="sk-ant-' not in html

    # Add multiple connections (even two of the same provider format)
    c1 = client.post(
        "/api/connections",
        json={
            "label": "Gemini Key 1",
            "name": "gemini",
            "model": "gemini-3.5-flash-lite",
            "api_key": "secret-gem-1111",
        },
    )
    assert c1.status_code == 200
    id1 = c1.json()["connection"]["id"]

    c2 = client.post(
        "/api/connections",
        json={
            "label": "Gemini Key 2",
            "name": "gemini",
            "model": "gemini-3.5-flash-lite",
            "api_key": "secret-gem-2222",
        },
    )
    assert c2.status_code == 200
    id2 = c2.json()["connection"]["id"]
    assert id1 != id2
    assert len(c2.json()["providers"]) == 2
    assert "secret-gem-2222" not in c2.text

    # Test specific connection by id
    t_res = client.post("/api/providers/test", json={"id": id2, "name": "gemini"})
    assert t_res.status_code == 200
    assert t_res.json()["ok"] is True

    # Delete first connection and verify key is removed
    d_res = client.delete(f"/api/connections/{id1}")
    assert d_res.status_code == 200
    remaining = d_res.json()["providers"]
    assert len(remaining) == 1
    assert remaining[0]["id"] == id2
    env_text = (tmp_path / ".env").read_text(encoding="utf-8")
    assert "secret-gem-1111" not in env_text
    assert "secret-gem-2222" in env_text

    # Fetch models endpoint works cleanly for mock and validates missing keys
    m_res = client.post("/api/providers/models", json={"name": "mock"})
    assert m_res.status_code == 200
    assert m_res.json()["ok"] is True
    assert "mock-project-builder" in m_res.json()["models"]

    no_key_models = client.post("/api/providers/models", json={"name": "opencode"})
    assert no_key_models.status_code == 200
    assert no_key_models.json()["ok"] is False


def test_auto_check_on_add_and_test_all_updates_status(tmp_path: Path) -> None:
    from bean.providers.base import AuthError

    def _selective_factory(spec: ProviderSpec, config: ConfigManager):
        if spec.label == "BadKey":
            raise AuthError(spec.name, "HTTP 401: Invalid key")
        return MockProviderAdapter(model=spec.model, name=spec.name)

    app = create_app(root_dir=tmp_path, adapter_factory=_selective_factory)
    client = TestClient(app)

    good = client.post(
        "/api/connections",
        json={"label": "GoodKey", "name": "gemini", "model": "gemini-3.5-flash-lite", "api_key": "ok-1"},
    )
    assert good.status_code == 200
    assert good.json()["check_ok"] is True
    assert good.json()["providers"][0]["check_status"] == "passed"
    assert good.json()["providers"][0]["ready"] is True

    bad = client.post(
        "/api/connections",
        json={"label": "BadKey", "name": "opencode", "model": "big-pickle", "api_key": "bad-1"},
    )
    assert bad.status_code == 200
    assert bad.json()["check_ok"] is False
    bad_summary = {p["label"]: p for p in bad.json()["providers"]}
    assert bad_summary["BadKey"]["check_status"] == "failed"
    assert bad_summary["BadKey"]["ready"] is False
    assert "Invalid key" in bad_summary["BadKey"]["check_message"]

    all_res = client.post("/api/providers/test-all")
    assert all_res.status_code == 200
    by_label = {p["label"]: p for p in all_res.json()["providers"]}
    assert by_label["GoodKey"]["check_status"] == "passed"
    assert by_label["BadKey"]["check_status"] == "failed"
    assert by_label["BadKey"]["ready"] is False
