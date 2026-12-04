"""Hosted free-tier model registry and runtime key binding for Bean Online Studio."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from bean.models import ProviderSpec

DEFAULT_DAILY_TOKEN_LIMIT = 100_000


class HostedModelSpec(BaseModel):
    """Server-hosted free model entry (secret env name stays server-only)."""

    id: str
    label: str
    name: str
    model: str
    key_env: str
    base_url: str | None = None
    max_turns_per_slot: int = 4
    token_multiplier: float = 1.0

    def public_info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "name": self.name,
            "model": self.model,
            "max_turns_per_slot": self.max_turns_per_slot,
            "token_multiplier": self.token_multiplier,
            "free": True,
        }


def _clean(val: str | None) -> str:
    return (val or "").strip().strip('"').strip("'")


def get_hosted_daily_token_limit(env_map: Mapping[str, str] | None = None) -> int:
    source = env_map if env_map is not None else os.environ
    raw = _clean(source.get("HOSTED_DAILY_TOKEN_LIMIT"))
    if not raw:
        return DEFAULT_DAILY_TOKEN_LIMIT
    try:
        return max(1_000, int(raw))
    except ValueError:
        return DEFAULT_DAILY_TOKEN_LIMIT


def _default_hosted_candidates(source: Mapping[str, str]) -> list[HostedModelSpec]:
    return [
        HostedModelSpec(
            id="hosted_gemini",
            label="Gemini Free",
            name="gemini",
            model=_clean(source.get("HOSTED_GEMINI_MODEL")) or "gemini-3.5-flash-lite",
            key_env="HOSTED_GEMINI_API_KEY",
            max_turns_per_slot=4,
            token_multiplier=float(_clean(source.get("HOSTED_GEMINI_MULTIPLIER")) or 1.0),
        ),
        HostedModelSpec(
            id="hosted_openrouter",
            label="OpenRouter Free",
            name="openrouter",
            model=_clean(source.get("HOSTED_OPENROUTER_MODEL")) or "openrouter/free",
            key_env="HOSTED_OPENROUTER_API_KEY",
            max_turns_per_slot=4,
            token_multiplier=float(_clean(source.get("HOSTED_OPENROUTER_MULTIPLIER")) or 1.0),
        ),
        HostedModelSpec(
            id="hosted_groq",
            label="Groq Free",
            name="custom",
            model=_clean(source.get("HOSTED_GROQ_MODEL")) or "llama-3.3-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            key_env="HOSTED_GROQ_API_KEY",
            max_turns_per_slot=4,
            token_multiplier=float(_clean(source.get("HOSTED_GROQ_MULTIPLIER")) or 1.0),
        ),
        HostedModelSpec(
            id="hosted_opencode",
            label="OpenCode Free",
            name="opencode",
            model=_clean(source.get("HOSTED_OPENCODE_MODEL")) or "deepseek-v4.1-flash-free",
            key_env="HOSTED_OPENCODE_API_KEY",
            max_turns_per_slot=4,
            token_multiplier=float(_clean(source.get("HOSTED_OPENCODE_MULTIPLIER")) or 1.0),
        ),
        HostedModelSpec(
            id="hosted_custom",
            label=_clean(source.get("HOSTED_CUSTOM_LABEL")) or "Hosted Free Endpoint",
            name="custom",
            model=_clean(source.get("HOSTED_CUSTOM_MODEL")) or "default",
            base_url=_clean(source.get("HOSTED_CUSTOM_BASE_URL")) or None,
            key_env="HOSTED_CUSTOM_API_KEY",
            max_turns_per_slot=4,
            token_multiplier=float(_clean(source.get("HOSTED_CUSTOM_MULTIPLIER")) or 1.0),
        ),
    ]


def load_hosted_catalog(
    env_map: Mapping[str, str] | None = None,
) -> tuple[list[HostedModelSpec], dict[str, str]]:
    """Return configured server-side free models and their secret keys (never sent to client)."""
    source = env_map if env_map is not None else os.environ
    raw_json = _clean(source.get("HOSTED_MODELS_JSON"))
    candidates: list[HostedModelSpec] = []

    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        candidates.append(HostedModelSpec.model_validate(item))
        except Exception:
            candidates = []

    if not candidates:
        candidates = _default_hosted_candidates(source)

    available: list[HostedModelSpec] = []
    keys_by_id: dict[str, str] = {}
    for spec in candidates:
        if spec.name == "custom" and not spec.base_url:
            continue
        if spec.name == "mock":
            available.append(spec)
            keys_by_id[spec.id] = "mock-key"
            continue
        secret = _clean(source.get(spec.key_env))
        if secret:
            available.append(spec)
            keys_by_id[spec.id] = secret

    return available, keys_by_id


def build_hosted_specs_and_env(
    selected_ids: list[str] | None = None,
    env_map: Mapping[str, str] | None = None,
) -> tuple[list[ProviderSpec], dict[str, str], dict[str, float]]:
    """Build ProviderSpecs, isolated env overrides, and token multipliers for hosted runs."""
    available, keys_by_id = load_hosted_catalog(env_map)
    by_id = {m.id: m for m in available}

    if selected_ids:
        chosen = [by_id[mid] for mid in selected_ids if mid in by_id]
    else:
        chosen = available

    specs: list[ProviderSpec] = []
    env_overrides: dict[str, str] = {}
    multipliers: dict[str, float] = {}

    for idx, m in enumerate(chosen):
        env_var = f"HOSTED_RUNTIME_KEY_{idx}" if m.name != "mock" else None
        if env_var and keys_by_id.get(m.id):
            env_overrides[env_var] = keys_by_id[m.id]
        specs.append(
            ProviderSpec(
                id=m.id,
                label=m.label,
                name=m.name,
                model=m.model,
                enabled=True,
                max_turns_per_slot=max(1, min(15, m.max_turns_per_slot)),
                base_url=m.base_url,
                api_key_env=env_var,
            )
        )
        weight = max(0.1, float(m.token_multiplier))
        multipliers[f"{m.id}:{m.name}:{m.model}"] = weight
        multipliers[f"{m.name}:{m.model}"] = weight
        multipliers[m.model] = weight

    return specs, env_overrides, multipliers


def env_overrides_and_multipliers_for_hosted(
    specs: list[ProviderSpec],
    env_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, float]]:
    """Re-bind server HOSTED_* keys on stateless /step requests without reading DB secrets."""
    available, keys_by_id = load_hosted_catalog(env_map)
    by_id = {m.id: m for m in available}
    env_overrides: dict[str, str] = {}
    multipliers: dict[str, float] = {}

    for spec in specs:
        matched = by_id.get(spec.id)
        if matched is None:
            matched = next(
                (m for m in available if m.name == spec.name and m.model == spec.model),
                None,
            )
        if matched is None:
            continue
        if spec.api_key_env and keys_by_id.get(matched.id):
            env_overrides[spec.api_key_env] = keys_by_id[matched.id]
        weight = max(0.1, float(matched.token_multiplier))
        multipliers[f"{spec.id}:{spec.name}:{spec.model}"] = weight
        multipliers[f"{spec.name}:{spec.model}"] = weight
        multipliers[spec.model] = weight

    return env_overrides, multipliers
