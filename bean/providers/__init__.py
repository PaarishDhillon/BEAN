"""Provider adapter factory and registry."""

from __future__ import annotations

from bean.config import ConfigManager
from bean.models import ProviderSpec
from bean.providers.anthropic import AnthropicAdapter
from bean.providers.base import AuthError, ProviderAdapter
from bean.providers.gemini import GeminiAdapter
from bean.providers.mock import MockProviderAdapter
from bean.providers.openai_compat import OpenAICompatAdapter


def create_adapter(spec: ProviderSpec, config: ConfigManager) -> ProviderAdapter:
    """Instantiate the concrete ProviderAdapter for a ProviderSpec."""
    name = spec.name.lower()

    if name == "mock":
        return MockProviderAdapter(model=spec.model, name="mock")

    api_key = config.get_api_key(spec)
    if not api_key:
        env_hint = spec.api_key_env or f"{name.upper()}_API_KEY"
        raise AuthError(
            provider=name,
            message=f"Missing API key for '{name}'. Set {env_hint} in .env or Settings.",
        )

    if name == "gemini":
        return GeminiAdapter(model=spec.model, api_key=api_key)
    if name == "claude":
        return AnthropicAdapter(model=spec.model, api_key=api_key)
    if name in ("openai", "openrouter", "opencode"):
        return OpenAICompatAdapter(
            name=name,
            model=spec.model,
            api_key=api_key,
            base_url=spec.base_url,
        )
    if name == "custom":
        base_url = config.get_base_url(spec)
        if not base_url:
            raise AuthError(
                provider="custom",
                message="Missing CUSTOM_API_BASE_URL for custom OpenAI-compatible provider.",
            )
        return OpenAICompatAdapter(
            name="custom",
            model=spec.model,
            api_key=api_key,
            base_url=base_url,
        )

    raise ValueError(f"Unsupported provider '{spec.name}'.")
