"""Session and per-user token usage persistence backends (Supabase REST + local fallback)."""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from bean.models import utc_now_iso
from bean.site.auth import (
    TokenQuota,
    apply_token_delta,
    clean_env_value,
    normalize_supabase_origin,
    roll_quota_day,
    utc_today_str,
)


class SessionRecord(BaseModel):
    """Persisted state for a single online Bean project-building session."""

    session_id: str
    goal: str
    status: str = "running"
    step_count: int = 0
    handoff_count: int = 0
    user_id: str = ""
    user_email: str = ""
    run_mode: str = "byok"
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
            "run_mode": self.run_mode,
            "file_count": len(self.files),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class SessionStore(ABC):
    """Abstract store for online studio runs and user token quotas."""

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
    def list_recent(self, limit: int = 20, user_id: str | None = None) -> list[dict[str, Any]]:
        """List recent online session summaries scoped by user_id (or anonymous if None)."""

    @abstractmethod
    def get_user_usage(
        self,
        user_id: str,
        email: str = "",
        default_limit: int = 100_000,
    ) -> TokenQuota:
        """Fetch (or initialize) a signed-in user's daily/total token quota."""

    @abstractmethod
    def record_user_tokens(
        self,
        user_id: str,
        email: str,
        model_key: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        weighted_tokens: int,
        default_limit: int = 100_000,
    ) -> TokenQuota:
        """Increment token counts for a specific model and user."""


class LocalFileSessionStore(SessionStore):
    """JSON file session + usage store used locally when Supabase env vars are not set."""

    def __init__(self, base_dir: Path | str) -> None:
        self.backend_name = "local"
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.usage_dir = self.base_dir / "_usage"
        self.usage_dir.mkdir(parents=True, exist_ok=True)

    def _safe_id(self, raw_id: str) -> str:
        safe = "".join(c for c in raw_id if c.isalnum() or c in ("-", "_"))
        if not safe:
            raise ValueError("Invalid identifier.")
        return safe

    def _path_for(self, session_id: str) -> Path:
        return self.base_dir / f"{self._safe_id(session_id)}.json"

    def _usage_path_for(self, user_id: str) -> Path:
        return self.usage_dir / f"{self._safe_id(user_id)}.json"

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

    def list_recent(self, limit: int = 20, user_id: str | None = None) -> list[dict[str, Any]]:
        target_uid = user_id or ""
        summaries: list[dict[str, Any]] = []
        for path in self.base_dir.glob("*.json"):
            try:
                rec = SessionRecord.model_validate_json(path.read_text(encoding="utf-8"))
                if rec.user_id != target_uid:
                    continue
                summaries.append(rec.summary())
            except Exception:
                continue
        summaries.sort(key=lambda item: item["updated_at"], reverse=True)
        return summaries[:limit]

    def get_user_usage(
        self,
        user_id: str,
        email: str = "",
        default_limit: int = 100_000,
    ) -> TokenQuota:
        path = self._usage_path_for(user_id)
        if not path.exists():
            return TokenQuota(
                user_id=user_id,
                email=email,
                daily_limit=default_limit,
                daily_window=utc_today_str(),
            )
        quota = TokenQuota.model_validate_json(path.read_text(encoding="utf-8"))
        if email and not quota.email:
            quota.email = email
        return roll_quota_day(quota, default_limit=default_limit)

    def record_user_tokens(
        self,
        user_id: str,
        email: str,
        model_key: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        weighted_tokens: int,
        default_limit: int = 100_000,
    ) -> TokenQuota:
        quota = self.get_user_usage(user_id, email=email, default_limit=default_limit)
        updated = apply_token_delta(
            quota,
            model_key=model_key,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            weighted_tokens=weighted_tokens,
            email=email,
            default_limit=default_limit,
        )
        self._write_atomic(self._usage_path_for(user_id), updated.model_dump_json(indent=2))
        return updated


class SupabaseSessionStore(SessionStore):
    """Stateless PostgREST store backed by Supabase Postgres."""

    def __init__(
        self,
        supabase_url: str,
        api_key: str,
        table: str = "bean_online_sessions",
        usage_table: str = "bean_user_usage",
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        clean_url = normalize_supabase_origin(supabase_url)
        clean_key = clean_env_value(api_key)
        clean_table = clean_env_value(table).strip("/").removeprefix("public.")
        clean_usage_table = clean_env_value(usage_table).strip("/").removeprefix("public.")
        self.backend_name = "supabase"
        self.base_url = clean_url
        self.table = clean_table or "bean_online_sessions"
        self.usage_table = clean_usage_table or "bean_user_usage"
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

    @staticmethod
    def _is_missing_v2_column_err(exc: Exception) -> bool:
        msg = str(exc)
        return ("42703" in msg or "PGRST204" in msg) and any(
            col in msg for col in ("run_mode", "user_id", "user_email")
        )

    @staticmethod
    def _is_missing_usage_table_err(exc: Exception) -> bool:
        msg = str(exc)
        return "bean_user_usage" in msg and ("PGRST205" in msg or "42P01" in msg)

    def _write_session_row(
        self,
        method: str,
        params: dict[str, str] | None,
        payload: dict[str, Any],
        record: SessionRecord,
    ) -> SessionRecord:
        try:
            resp = self._request(method, self.table, params=params, json_body=payload)
        except RuntimeError as exc:
            if not self._is_missing_v2_column_err(exc):
                raise
            if record.user_id or record.run_mode == "hosted":
                raise RuntimeError(
                    "Supabase schema needs update: run supabase/schema.sql in Supabase SQL Editor."
                ) from exc
            legacy_payload = dict(payload)
            for col in ("user_id", "user_email", "run_mode"):
                legacy_payload.pop(col, None)
            resp = self._request(method, self.table, params=params, json_body=legacy_payload)
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return SessionRecord.model_validate(rows[0])
        return record

    def create(self, record: SessionRecord) -> SessionRecord:
        record.updated_at = utc_now_iso()
        return self._write_session_row("POST", None, record.model_dump(mode="json"), record)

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
        return self._write_session_row(
            "PATCH",
            {"session_id": f"eq.{record.session_id}"},
            payload,
            record,
        )

    def list_recent(self, limit: int = 20, user_id: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, str] = {
            "select": "session_id,goal,status,step_count,handoff_count,run_mode,created_at,updated_at",
            "user_id": f"eq.{user_id}" if user_id else "eq.",
            "order": "updated_at.desc",
            "limit": str(limit),
        }
        try:
            resp = self._request("GET", self.table, params=params)
        except RuntimeError as exc:
            if not self._is_missing_v2_column_err(exc):
                raise
            if user_id:
                raise RuntimeError(
                    "Supabase schema needs update: run supabase/schema.sql in Supabase SQL Editor."
                ) from exc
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

    def _fetch_usage_row(self, user_id: str) -> TokenQuota | None:
        try:
            resp = self._request(
                "GET",
                self.usage_table,
                params={"user_id": f"eq.{user_id}", "select": "*"},
            )
        except RuntimeError as exc:
            if self._is_missing_usage_table_err(exc):
                raise RuntimeError(
                    "Supabase table bean_user_usage is missing: run supabase/schema.sql in Supabase SQL Editor."
                ) from exc
            raise
        rows = resp.json()
        if not rows:
            return None
        return TokenQuota.model_validate(rows[0])

    def get_user_usage(
        self,
        user_id: str,
        email: str = "",
        default_limit: int = 100_000,
    ) -> TokenQuota:
        existing = self._fetch_usage_row(user_id)
        if existing is None:
            return TokenQuota(
                user_id=user_id,
                email=email,
                daily_limit=default_limit,
                daily_window=utc_today_str(),
            )
        if email and not existing.email:
            existing.email = email
        return roll_quota_day(existing, default_limit=default_limit)

    def record_user_tokens(
        self,
        user_id: str,
        email: str,
        model_key: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        weighted_tokens: int,
        default_limit: int = 100_000,
    ) -> TokenQuota:
        existing = self._fetch_usage_row(user_id)
        is_new = existing is None
        quota = existing or TokenQuota(
            user_id=user_id,
            email=email,
            daily_limit=default_limit,
            daily_window=utc_today_str(),
        )
        updated = apply_token_delta(
            quota,
            model_key=model_key,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            weighted_tokens=weighted_tokens,
            email=email,
            default_limit=default_limit,
        )
        payload = updated.model_dump(mode="json")
        payload["updated_at"] = utc_now_iso()
        if is_new:
            resp = self._request("POST", self.usage_table, json_body=payload)
        else:
            patch_body = dict(payload)
            patch_body.pop("user_id", None)
            resp = self._request(
                "PATCH",
                self.usage_table,
                params={"user_id": f"eq.{user_id}"},
                json_body=patch_body,
            )
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return TokenQuota.model_validate(rows[0])
        return updated


def create_session_store(sessions_dir: Path | str | None = None) -> SessionStore:
    """Instantiate SupabaseSessionStore when env vars are set, else LocalFileSessionStore."""
    supa_url = clean_env_value(os.environ.get("SUPABASE_URL", ""))
    supa_key = (
        clean_env_value(os.environ.get("SUPABASE_SERVICE_ROLE_KEY", ""))
        or clean_env_value(os.environ.get("SUPABASE_KEY", ""))
        or clean_env_value(os.environ.get("SUPABASE_ANON_KEY", ""))
    )
    if supa_url and supa_key:
        table = clean_env_value(os.environ.get("SUPABASE_TABLE", "bean_online_sessions")) or "bean_online_sessions"
        usage_table = clean_env_value(os.environ.get("SUPABASE_USAGE_TABLE", "bean_user_usage")) or "bean_user_usage"
        return SupabaseSessionStore(
            supabase_url=supa_url,
            api_key=supa_key,
            table=table,
            usage_table=usage_table,
        )

    fallback = (
        Path(sessions_dir)
        if sessions_dir
        else Path(tempfile.gettempdir()) / "bean_online_sessions"
    )
    return LocalFileSessionStore(fallback)
