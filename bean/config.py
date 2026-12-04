"""Configuration, .env management, and provider defaults for Bean."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from bean.models import ProviderSpec, StrategyMode, utc_now_iso

ENV_KEY_MAP: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "opencode": "OPENCODE_API_KEY",
    "custom": "CUSTOM_API_KEY",
}

DEFAULT_PROVIDER_SPECS: list[ProviderSpec] = [
    ProviderSpec(
        name="gemini",
        model="gemini-3.5-flash-lite",
        enabled=True,
        max_turns_per_slot=5,
        api_key_env="GEMINI_API_KEY",
    ),
    ProviderSpec(
        name="claude",
        model="claude-sonnet-4-20250514",
        enabled=True,
        max_turns_per_slot=5,
        api_key_env="ANTHROPIC_API_KEY",
    ),
    ProviderSpec(
        name="openai",
        model="gpt-4o",
        enabled=True,
        max_turns_per_slot=5,
        api_key_env="OPENAI_API_KEY",
    ),
    ProviderSpec(
        name="openrouter",
        model="openrouter/free",
        enabled=False,
        max_turns_per_slot=5,
        api_key_env="OPENROUTER_API_KEY",
    ),
    ProviderSpec(
        name="opencode",
        model="deepseek-v4.1-flash-free",
        enabled=False,
        max_turns_per_slot=5,
        base_url="https://opencode.ai/zen/v1",
        api_key_env="OPENCODE_API_KEY",
    ),
    ProviderSpec(
        name="custom",
        model="",
        enabled=False,
        max_turns_per_slot=5,
        base_url="",
        api_key_env="CUSTOM_API_KEY",
    ),
    ProviderSpec(
        name="mock",
        model="mock-project-builder",
        enabled=False,
        max_turns_per_slot=3,
    ),
]


class AppSettings(BaseModel):
    """Persisted Bean settings saved in bean.config.json."""

    strategy: StrategyMode = StrategyMode.FAILOVER
    max_total_steps: int = 40
    allow_commands: bool = True
    default_projects_dir: str = "projects"
    providers: list[ProviderSpec] = Field(default_factory=list)


def parse_env_file(env_path: Path) -> dict[str, str]:
    """Read key=value pairs from a .env file without modifying process env."""
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def write_env_updates(env_path: Path, updates: dict[str, str]) -> None:
    """Update or append keys in a .env file while preserving comments and other keys."""
    existing_lines = (
        env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    )
    remaining = {k: v for k, v in updates.items() if v is not None}
    output_lines: list[str] = []

    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            output_lines.append(raw_line)
            continue
        key, _ = stripped.split("=", 1)
        key = key.strip()
        if key in remaining:
            val = remaining.pop(key)
            output_lines.append(f"{key}={val}")
        else:
            output_lines.append(raw_line)

    for key, val in remaining.items():
        output_lines.append(f"{key}={val}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def delete_env_keys(env_path: Path, keys_to_remove: set[str]) -> None:
    """Remove specified keys from a .env file while preserving other entries."""
    if not env_path.exists() or not keys_to_remove:
        return
    output_lines: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in keys_to_remove:
                continue
        output_lines.append(raw_line)
    env_path.write_text(
        ("\n".join(output_lines) + "\n") if output_lines else "",
        encoding="utf-8",
    )


def mask_secret(secret: str | None) -> str:
    """Return a masked display string for an API key."""
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


class ConfigManager:
    """Loads and saves Bean settings and API credentials from a root directory."""

    def __init__(
        self,
        root_dir: Path | str | None = None,
        env_overrides: dict[str, str] | None = None,
        isolated: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir or Path.cwd()).resolve()
        self.env_path = self.root_dir / ".env"
        self.config_path = self.root_dir / "bean.config.json"
        self._env_overrides = dict(env_overrides or {})
        self._isolated = isolated

    def load_env(self) -> dict[str, str]:
        """Return merged env variables (.env -> os.environ -> explicit overrides)."""
        if self._isolated:
            return {k: v for k, v in self._env_overrides.items() if v}
        file_env = parse_env_file(self.env_path)
        merged = dict(file_env)
        for key, value in os.environ.items():
            if value:
                merged[key] = value
        for key, value in self._env_overrides.items():
            if value:
                merged[key] = value
        return merged

    def get_api_key(self, provider: ProviderSpec) -> str | None:
        """Resolve the API key for a provider spec from environment or .env."""
        if provider.name == "mock":
            return "mock-key"
        env_name = provider.api_key_env or ENV_KEY_MAP.get(provider.name, "")
        if not env_name:
            return None
        env_map = self.load_env()
        value = env_map.get(env_name, "").strip()
        return value or None

    def get_base_url(self, provider: ProviderSpec) -> str | None:
        """Resolve optional custom base URL from provider spec or environment."""
        if provider.base_url:
            return provider.base_url.strip()
        if provider.name == "custom":
            env_map = self.load_env()
            val = env_map.get("CUSTOM_API_BASE_URL", "").strip()
            return val or None
        return None

    def load_settings(self) -> AppSettings:
        """Load bean.config.json or initialize from any real keys present in .env."""
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                return AppSettings.model_validate(data)
            except Exception:
                return AppSettings()

        env_map = parse_env_file(self.env_path)
        detected: list[ProviderSpec] = []
        for template in DEFAULT_PROVIDER_SPECS:
            if template.name == "mock":
                continue
            env_name = template.api_key_env or ENV_KEY_MAP.get(template.name, "")
            if env_name and env_map.get(env_name, "").strip():
                spec = template.model_copy(deep=True)
                spec.id = spec.name
                spec.label = spec.name.capitalize()
                spec.enabled = True
                if spec.name == "custom":
                    spec.base_url = env_map.get("CUSTOM_API_BASE_URL", "").strip()
                detected.append(spec)
        return AppSettings(providers=detected)

    def save_settings(self, settings: AppSettings) -> None:
        """Persist AppSettings to bean.config.json."""
        self.config_path.write_text(
            settings.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def upsert_connection(
        self,
        name: str,
        model: str,
        label: str = "",
        api_key: str | None = None,
        base_url: str | None = None,
        enabled: bool = True,
        max_turns_per_slot: int = 5,
        conn_id: str | None = None,
    ) -> ProviderSpec:
        """Create or update a user-added AI connection and store its secret in .env."""
        settings = self.load_settings()
        provider_type = name.strip().lower()
        clean_id = (conn_id or "").strip() or f"conn_{uuid.uuid4().hex[:8]}"
        clean_label = label.strip() or provider_type.capitalize()
        clean_model = model.strip()
        if not clean_model:
            clean_model = next(
                (p.model for p in DEFAULT_PROVIDER_SPECS if p.name == provider_type),
                provider_type,
            )

        existing = next(
            (p for p in settings.providers if (p.id or p.name) == clean_id),
            None,
        )
        env_var = (
            existing.api_key_env
            if existing and existing.api_key_env
            else f"BEAN_KEY_{clean_id.upper()}"
        )
        if provider_type == "mock":
            env_var = None

        spec = ProviderSpec(
            id=clean_id,
            label=clean_label,
            name=provider_type,
            model=clean_model,
            enabled=enabled,
            max_turns_per_slot=max(1, max_turns_per_slot),
            base_url=base_url.strip() if base_url else (existing.base_url if existing else None),
            api_key_env=env_var,
        )

        if env_var and api_key is not None and api_key.strip():
            write_env_updates(self.env_path, {env_var: api_key.strip()})
            os.environ[env_var] = api_key.strip()

        if existing is not None:
            idx = settings.providers.index(existing)
            settings.providers[idx] = spec
        else:
            settings.providers.append(spec)

        self.save_settings(settings)
        return spec

    def delete_connection(self, conn_id: str) -> bool:
        """Remove a user-added connection and clean up its unreferenced .env key."""
        settings = self.load_settings()
        removed: ProviderSpec | None = None
        kept: list[ProviderSpec] = []
        for spec in settings.providers:
            if (spec.id or spec.name) == conn_id and removed is None:
                removed = spec
            else:
                kept.append(spec)
        if removed is None:
            return False

        settings.providers = kept
        self.save_settings(settings)

        if removed.api_key_env:
            still_used = any(p.api_key_env == removed.api_key_env for p in kept)
            if not still_used:
                delete_env_keys(self.env_path, {removed.api_key_env})
                os.environ.pop(removed.api_key_env, None)
        return True

    def update_connection_check(self, conn_id: str, ok: bool, message: str) -> None:
        """Persist live connection test result for a connection id."""
        settings = self.load_settings()
        updated = False
        for spec in settings.providers:
            if (spec.id or spec.name) == conn_id:
                spec.check_status = "passed" if ok else "failed"
                spec.check_message = message[:400]
                spec.checked_at = utc_now_iso()
                updated = True
                break
        if updated:
            self.save_settings(settings)

    def save_keys(self, key_updates: dict[str, str], custom_base_url: str | None = None) -> None:
        """Save API key updates into .env and update current process os.environ."""
        env_updates: dict[str, str] = {}
        for provider_name, raw_key in key_updates.items():
            env_var = ENV_KEY_MAP.get(provider_name, provider_name)
            env_updates[env_var] = raw_key.strip()
        if custom_base_url is not None:
            env_updates["CUSTOM_API_BASE_URL"] = custom_base_url.strip()

        write_env_updates(self.env_path, env_updates)
        for env_var, value in env_updates.items():
            if value:
                os.environ[env_var] = value
            elif env_var in os.environ and env_updates[env_var] == "":
                os.environ.pop(env_var, None)

    def provider_status_summary(self) -> list[dict[str, Any]]:
        """Return safe, masked status info for all configured providers."""
        settings = self.load_settings()
        summary: list[dict[str, Any]] = []
        for spec in settings.providers:
            key = self.get_api_key(spec)
            base_url = self.get_base_url(spec)
            configured = spec.name == "mock" or (
                bool(key) and (spec.name != "custom" or bool(base_url))
            )
            ready = configured and spec.check_status != "failed"
            summary.append(
                {
                    "id": spec.id or spec.name,
                    "label": spec.label or spec.name,
                    "name": spec.name,
                    "model": spec.model,
                    "enabled": spec.enabled,
                    "max_turns_per_slot": spec.max_turns_per_slot,
                    "base_url": base_url or "",
                    "api_key_env": spec.api_key_env or ENV_KEY_MAP.get(spec.name, ""),
                    "has_key": bool(key),
                    "masked_key": mask_secret(key) if spec.name != "mock" else "local-mock",
                    "ready": ready,
                    "check_status": spec.check_status,
                    "check_message": spec.check_message,
                    "checked_at": spec.checked_at,
                }
            )
        return summary

    def build_provider_list(
        self,
        provider_names: list[str] | None = None,
        model_overrides: dict[str, str] | None = None,
    ) -> list[ProviderSpec]:
        """Resolve an ordered list of ProviderSpecs from settings + CLI/UI overrides."""
        settings = self.load_settings()
        by_name = {p.name: p.model_copy(deep=True) for p in settings.providers}
        overrides = model_overrides or {}

        if provider_names:
            specs: list[ProviderSpec] = []
            for raw_item in provider_names:
                item = raw_item.strip()
                if not item:
                    continue
                inline_model = ""
                if ":" in item:
                    raw_name, inline_model = item.split(":", 1)
                    name = raw_name.strip().lower()
                    inline_model = inline_model.strip()
                else:
                    name = item.lower()

                if name in by_name:
                    spec = by_name[name].model_copy(deep=True)
                    spec.enabled = True
                else:
                    spec = next(
                        (p.model_copy(deep=True) for p in DEFAULT_PROVIDER_SPECS if p.name == name),
                        ProviderSpec(name=name, model=name, enabled=True),
                    )
                if inline_model:
                    spec.model = inline_model
                elif name in overrides and overrides[name].strip():
                    spec.model = overrides[name].strip()
                specs.append(spec)
            return specs

        return [p for p in settings.providers if p.enabled]
