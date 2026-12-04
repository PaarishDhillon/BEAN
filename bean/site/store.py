"""Session persistence backends for Bean Online Studio (Supabase REST + local fallback)."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from bean.models import utc_now_iso


class SessionRecord(BaseModel):
    """Persisted state for a single online Bean project-building session."""

    session_id: str
    goal: str
    status: str = "running"
    step_count: int = 0
    handoff_count: int = 0
    state: dict[str, Any] = Field(default_factory=dict)
    step_ctx: dict[str, Any] = Field(default_factory=dict)
    handoff_markdown: str = ""
    files: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "goal": self.goal,
            "status": self.status,
            "step_count": self.step_count,
            "handoff_count": self.handoff_count,
            "file_count": len(self.files),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class SessionStore(ABC):
    """Abstract store for online studio runs."""

    backend_name: str

    @abstractmethod
    def create(self, record: SessionRecord) -> SessionRecord:
        """Persist a new SessionRecord."""

    @abstractmethod
    def get(self, session_id: str) -> SessionRecord | None:
        """Fetch a SessionRecord by ID, or None if missing."""

    @abstractmethod
    def update(self, record: SessionRecord) -> SessionRecord:
        """Update an existing SessionRecord."""

    @abstractmethod
    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent online session summaries."""


class LocalFileSessionStore(SessionStore):
    """JSON file session store used locally when Supabase env vars are not set."""

    def __init__(self, base_dir: Path | str) -> None:
        self.backend_name = "local"
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, session_id: str) -> Path:
        safe = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        if not safe:
            raise ValueError("Invalid session id.")
        return self.base_dir / f"{safe}.json"

    def _write_atomic(self, target: Path, content: str) -> None:
        tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(content, encoding="utf-8")
        for attempt in range(4):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.02)

    def create(self, record: SessionRecord) -> SessionRecord:
        record.updated_at = utc_now_iso()
        self._write_atomic(self._path_for(record.session_id), record.model_dump_json(indent=2))
        return record

    def get(self, session_id: str) -> SessionRecord | None:
        path = self._path_for(session_id)
        if not path.exists():
            return None
        return SessionRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def update(self, record: SessionRecord) -> SessionRecord:
        record.updated_at = utc_now_iso()
        self._write_atomic(self._path_for(record.session_id), record.model_dump_json(indent=2))
        return record

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for path in self.base_dir.glob("*.json"):
            try:
                rec = SessionRecord.model_validate_json(path.read_text(encoding="utf-8"))
                summaries.append(rec.summary())
            except Exception:
                continue
        summaries.sort(key=lambda item: item["updated_at"], reverse=True)
        return summaries[:limit]


def _clean_env_value(value: str) -> str:
    return value.strip().strip('"').strip("'")


class SupabaseSessionStore(SessionStore):
    """Stateless PostgREST store backed by Supabase Postgres."""

    def __init__(
        self,
        supabase_url: str,
        api_key: str,
        table: str = "bean_online_sessions",
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        clean_url = _clean_env_value(supabase_url).rstrip("/")
        parsed = urlparse(clean_url)
        # Users often copy Data API URL (https://<ref>.supabase.co/rest/v1); keep origin only.
        if parsed.scheme in ("http", "https") and parsed.netloc:
            clean_path = parsed.path.rstrip("/")
            if clean_path in ("", "/rest/v1"):
                clean_url = f"{parsed.scheme}://{parsed.netloc}"
        clean_key = _clean_env_value(api_key)
        clean_table = _clean_env_value(table).strip("/")
        if clean_table.startswith("public."):
            clean_table = clean_table.removeprefix("public.")
        self.backend_name = "supabase"
        self.base_url = clean_url
        self.table = clean_table or "bean_online_sessions"
        self.timeout = timeout
        self._client = client
        self._headers = {
            "apikey": clean_key,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        # Supabase sb_secret_/sb_publishable_ keys are opaque tokens, not JWTs, so omit Bearer.
        if not clean_key.startswith(("sb_secret_", "sb_publishable_")):
            self._headers["Authorization"] = f"Bearer {clean_key}"

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        if not self.base_url.startswith(("http://", "https://")):
            raise RuntimeError(
                "Invalid SUPABASE_URL: must start with https:// (e.g. https://<project-ref>.supabase.co)."
            )
        url = f"{self.base_url}/rest/v1/{path}"
        try:
            if self._client is not None:
                resp = self._client.request(
                    method, url, headers=self._headers, params=params, json=json_body, timeout=self.timeout
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.request(method, url, headers=self._headers, params=params, json=json_body)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Supabase connection error ({type(exc).__name__}): {exc}") from exc
        if resp.status_code >= 400:
            raise RuntimeError(f"Supabase error ({resp.status_code}): {resp.text[:300]}")
        return resp

    def create(self, record: SessionRecord) -> SessionRecord:
        record.updated_at = utc_now_iso()
        resp = self._request("POST", self.table, json_body=record.model_dump(mode="json"))
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return SessionRecord.model_validate(rows[0])
        return record

    def get(self, session_id: str) -> SessionRecord | None:
        resp = self._request(
            "GET",
            self.table,
            params={"session_id": f"eq.{session_id}", "select": "*"},
        )
        rows = resp.json()
        if not rows:
            return None
        return SessionRecord.model_validate(rows[0])

    def update(self, record: SessionRecord) -> SessionRecord:
        record.updated_at = utc_now_iso()
        payload = record.model_dump(mode="json")
        payload.pop("session_id", None)
        payload.pop("created_at", None)
        resp = self._request(
            "PATCH",
            self.table,
            params={"session_id": f"eq.{record.session_id}"},
            json_body=payload,
        )
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return SessionRecord.model_validate(rows[0])
        return record

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        resp = self._request(
            "GET",
            self.table,
            params={
                "select": "session_id,goal,status,step_count,handoff_count,created_at,updated_at",
                "order": "updated_at.desc",
                "limit": str(limit),
            },
        )
        rows = resp.json()
        if not isinstance(rows, list):
            return []
        return rows


def create_session_store(sessions_dir: Path | str | None = None) -> SessionStore:
    """Instantiate SupabaseSessionStore when env vars are set, else LocalFileSessionStore."""
    supa_url = _clean_env_value(os.environ.get("SUPABASE_URL", ""))
    supa_key = (
        _clean_env_value(os.environ.get("SUPABASE_SERVICE_ROLE_KEY", ""))
        or _clean_env_value(os.environ.get("SUPABASE_KEY", ""))
        or _clean_env_value(os.environ.get("SUPABASE_ANON_KEY", ""))
    )
    if supa_url and supa_key:
        table = _clean_env_value(os.environ.get("SUPABASE_TABLE", "bean_online_sessions")) or "bean_online_sessions"
        return SupabaseSessionStore(supabase_url=supa_url, api_key=supa_key, table=table)

    fallback = (
        Path(sessions_dir)
        if sessions_dir
        else Path(tempfile.gettempdir()) / "bean_online_sessions"
    )
    return LocalFileSessionStore(fallback)
