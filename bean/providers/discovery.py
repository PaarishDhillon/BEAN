"""Live model discovery helper shared by Bean local dashboard and public website."""

from __future__ import annotations

import httpx

from bean.providers.base import classify_http_error
from bean.providers.openai_compat import PROVIDER_DEFAULT_URLS


def fetch_provider_models(
    name: str,
    api_key: str | None,
    base_url: str | None = None,
    timeout: float = 15.0,
) -> tuple[bool, list[str], str]:
    """Query a provider's /models endpoint and return (ok, model_ids, message)."""
    provider_type = name.strip().lower()
    if provider_type == "mock":
        return True, ["mock-project-builder", "mock-limit-demo"], ""

    if not api_key or not api_key.strip():
        return False, [], "Enter an API key first to fetch models."

    clean_key = api_key.strip()
    try:
        if provider_type == "gemini":
            r = httpx.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": clean_key},
                timeout=timeout,
            )
            if r.status_code >= 400:
                raise classify_http_error("gemini", r.status_code, r.text, r.headers)
            models = [
                str(m["name"]).removeprefix("models/")
                for m in r.json().get("models", [])
                if "generateContent" in (m.get("supportedGenerationMethods") or [])
            ]
            return True, models[:150], ""

        if provider_type == "claude":
            r = httpx.get(
                "https://api.anthropic.com/v1/models",
                headers={"x-api-key": clean_key, "anthropic-version": "2023-06-01"},
                timeout=timeout,
            )
            if r.status_code >= 400:
                raise classify_http_error("claude", r.status_code, r.text, r.headers)
            models = [str(m["id"]) for m in r.json().get("data", []) if "id" in m]
            return True, models[:150], ""

        resolved_base = (base_url or PROVIDER_DEFAULT_URLS.get(provider_type, "")).strip().rstrip("/")
        if not resolved_base:
            return False, [], "Enter a Base URL first."

        r = httpx.get(
            f"{resolved_base}/models",
            headers={"Authorization": f"Bearer {clean_key}"},
            timeout=timeout,
        )
        if r.status_code >= 400:
            raise classify_http_error(provider_type, r.status_code, r.text, r.headers)
        models = [str(m["id"]) for m in r.json().get("data", []) if "id" in m]
        return True, models[:200], ""
    except Exception as exc:
        return False, [], str(exc)
