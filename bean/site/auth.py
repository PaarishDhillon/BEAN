"""Google/Supabase JWT verification and per-user token quota models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field


def utc_today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def clean_env_value(value: str | None) -> str:
    return (value or "").strip().strip('"').strip("'")


def normalize_supabase_origin(url: str | None) -> str:
    """Normalize a Supabase project or Data API URL to its bare origin."""
    cleaned = clean_env_value(url).rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        clean_path = parsed.path.rstrip("/")
        if clean_path in ("", "/rest/v1", "/auth/v1"):
            return f"{parsed.scheme}://{parsed.netloc}"
    return cleaned


class AuthUser(BaseModel):
    """Verified signed-in user identity."""

    user_id: str
    email: str = ""
    name: str = ""
    avatar_url: str = ""


class TokenQuota(BaseModel):
    """Per-user cumulative & daily model-dependent token usage."""

    user_id: str
    email: str = ""
    daily_tokens_used: int = 0
    daily_limit: int = 100_000
    total_tokens_used: int = 0
    daily_window: str = Field(default_factory=utc_today_str)
    usage_by_model: dict[str, dict[str, int]] = Field(default_factory=dict)

    @property
    def daily_remaining(self) -> int:
        return max(0, self.daily_limit - self.daily_tokens_used)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "email": self.email,
            "daily_tokens_used": self.daily_tokens_used,
            "daily_limit": self.daily_limit,
            "daily_remaining": self.daily_remaining,
            "total_tokens_used": self.total_tokens_used,
            "daily_window": self.daily_window,
            "usage_by_model": self.usage_by_model,
        }


def roll_quota_day(quota: TokenQuota, default_limit: int) -> TokenQuota:
    """Reset daily_tokens_used when UTC date rolls over and sync current daily_limit."""
    today = utc_today_str()
    if quota.daily_window != today:
        quota.daily_window = today
        quota.daily_tokens_used = 0
    if default_limit > 0:
        quota.daily_limit = default_limit
    return quota


def apply_token_delta(
    quota: TokenQuota,
    model_key: str,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
    weighted_tokens: int,
    email: str = "",
    default_limit: int = 100_000,
) -> TokenQuota:
    """Apply real per-model token consumption + weighted allowance deduction."""
    roll_quota_day(quota, default_limit=default_limit)
    if email:
        quota.email = email
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    tot_tok = max(0, int(total_tokens)) or (in_tok + out_tok)
    w_tok = max(0, int(weighted_tokens))

    quota.daily_tokens_used += w_tok
    quota.total_tokens_used += tot_tok

    entry = dict(
        quota.usage_by_model.get(model_key)
        or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "weighted_tokens": 0, "turns": 0}
    )
    entry["input_tokens"] = int(entry.get("input_tokens", 0)) + in_tok
    entry["output_tokens"] = int(entry.get("output_tokens", 0)) + out_tok
    entry["total_tokens"] = int(entry.get("total_tokens", 0)) + tot_tok
    entry["weighted_tokens"] = int(entry.get("weighted_tokens", 0)) + w_tok
    entry["turns"] = int(entry.get("turns", 0)) + 1
    quota.usage_by_model[model_key] = entry
    return quota


class AuthVerifier(ABC):
    """Abstract verifier turning a Bearer access token into an AuthUser."""

    @abstractmethod
    def verify(self, access_token: str) -> AuthUser:
        """Validate token or raise PermissionError if invalid/expired."""


class SupabaseAuthVerifier(AuthVerifier):
    """Validates Supabase Auth JWTs (Google OAuth sessions) via /auth/v1/user."""

    def __init__(
        self,
        supabase_url: str,
        api_key: str,
        timeout: float = 10.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = normalize_supabase_origin(supabase_url)
        self.api_key = clean_env_value(api_key)
        self.timeout = timeout
        self._client = client

    def verify(self, access_token: str) -> AuthUser:
        token = access_token.strip()
        if not token:
            raise PermissionError("Missing Google sign-in token.")
        if not self.base_url.startswith(("http://", "https://")):
            raise RuntimeError("Invalid SUPABASE_URL configured for auth verification.")

        url = f"{self.base_url}/auth/v1/user"
        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {token}",
        }
        try:
            if self._client is not None:
                resp = self._client.get(url, headers=headers, timeout=self.timeout)
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Auth verification failed: {exc}") from exc

        if resp.status_code in (401, 403):
            raise PermissionError("Google sign-in session expired or invalid. Please sign in again.")
        if resp.status_code >= 400:
            raise RuntimeError(f"Supabase Auth error ({resp.status_code}): {resp.text[:250]}")

        data = resp.json()
        uid = str(data.get("id") or "").strip()
        if not uid:
            raise PermissionError("Invalid user record returned by Supabase Auth.")
        meta = data.get("user_metadata") or {}
        return AuthUser(
            user_id=uid,
            email=str(data.get("email") or ""),
            name=str(meta.get("full_name") or meta.get("name") or ""),
            avatar_url=str(meta.get("avatar_url") or meta.get("picture") or ""),
        )
