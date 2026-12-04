"""Base adapter interface, normalized error hierarchy, and HTTP error classifier."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Callable

import httpx

from bean.models import Message, ProviderResponse


class ProviderError(Exception):
    """Base error raised by an AI provider adapter."""

    def __init__(self, provider: str, message: str, status_code: int | None = None) -> None:
        self.provider = provider
        self.status_code = status_code
        self.message = message
        super().__init__(f"[{provider}] {message}")


class RateLimitOrQuotaError(ProviderError):
    """Raised when a provider hits rate limits, quota exhaustion, or empty credit balance."""

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        self.retry_after = retry_after
        super().__init__(provider, message, status_code=status_code)


class ContextLimitError(ProviderError):
    """Raised when the conversation exceeds the model's context window."""


class TransientProviderError(ProviderError):
    """Raised on temporary upstream outages, 5xx spikes, or request timeouts."""


class AuthError(ProviderError):
    """Raised when API authentication fails or credentials are missing."""


def extract_error_message(body_text: str) -> str:
    """Extract a readable message from JSON or raw text API error payloads."""
    try:
        payload = json.loads(body_text)
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err.get("status") or body_text)
            if isinstance(err, str):
                return err
            if "message" in payload:
                return str(payload["message"])
    except Exception:
        pass
    stripped = body_text.strip()
    lower = stripped.lower()
    if lower.startswith("<!doctype") or lower.startswith("<html"):
        return "Endpoint returned HTML instead of JSON (check your Base URL /v1 path and Model ID)"
    return stripped[:400] or "Endpoint returned empty error response (check Base URL and Model ID)"


def parse_retry_after(headers: Any) -> float | None:
    """Parse Retry-After header seconds if present."""
    if not headers:
        return None
    val = headers.get("retry-after") or headers.get("Retry-After")
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def classify_http_error(
    provider: str,
    status_code: int,
    body_text: str,
    headers: Any = None,
) -> ProviderError:
    """Map HTTP status codes and vendor payloads to normalized Bean provider errors."""
    msg = extract_error_message(body_text)
    lower = msg.lower()
    retry_after = parse_retry_after(headers)

    # Rate limit, quota, overload, or depleted credits across OpenAI/Anthropic/Gemini/OpenRouter
    limit_keywords = (
        "rate limit",
        "rate_limit",
        "quota",
        "resource_exhausted",
        "insufficient_quota",
        "credit balance",
        "too many requests",
        "overloaded",
        "credits",
        "billing",
        "usage limit",
    )
    if status_code in (402, 429, 529) or any(k in lower for k in limit_keywords):
        return RateLimitOrQuotaError(
            provider=provider,
            message=f"HTTP {status_code}: {msg}",
            status_code=status_code,
            retry_after=retry_after,
        )

    context_keywords = (
        "context_length",
        "context length",
        "maximum context",
        "too long",
        "token limit",
        "exceeds the maximum number of tokens",
    )
    if status_code == 400 and any(k in lower for k in context_keywords):
        return ContextLimitError(provider=provider, message=f"HTTP {status_code}: {msg}", status_code=status_code)

    if status_code in (401, 403):
        return AuthError(provider=provider, message=f"HTTP {status_code}: {msg}", status_code=status_code)

    transient_keywords = (
        "high demand",
        "temporarily unavailable",
        "try again later",
        "service unavailable",
        "bad gateway",
        "gateway timeout",
    )
    if status_code in (408, 500, 502, 503, 504) or any(k in lower for k in transient_keywords):
        return TransientProviderError(
            provider=provider, message=f"HTTP {status_code}: {msg}", status_code=status_code
        )

    return ProviderError(provider=provider, message=f"HTTP {status_code}: {msg}", status_code=status_code)


def post_json_with_deadline(
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float = 90.0,
    client: httpx.Client | None = None,
) -> httpx.Response:
    """POST JSON with both socket timeouts and a strict wall-clock deadline."""
    if client is not None:
        try:
            return client.post(url, headers=headers, json=payload, timeout=timeout_seconds)
        except httpx.TimeoutException as exc:
            raise TransientProviderError(
                provider, f"Request timed out after {timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise TransientProviderError(
                provider, f"Network error calling {provider} API: {exc}"
            ) from exc

    http_timeout = httpx.Timeout(
        connect=min(15.0, timeout_seconds),
        read=min(60.0, timeout_seconds),
        write=30.0,
        pool=15.0,
    )
    owned_client = httpx.Client(timeout=http_timeout)

    def _do_post() -> httpx.Response:
        return owned_client.post(url, headers=headers, json=payload)

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_do_post)
    try:
        return future.result(timeout=timeout_seconds)
    except FutureTimeoutError as exc:
        owned_client.close()
        raise TransientProviderError(
            provider, f"Request exceeded {timeout_seconds:.0f}s wall-clock deadline."
        ) from exc
    except httpx.TimeoutException as exc:
        raise TransientProviderError(
            provider, f"Request timed out: {exc}"
        ) from exc
    except httpx.HTTPError as exc:
        raise TransientProviderError(
            provider, f"Network error calling {provider} API: {exc}"
        ) from exc
    finally:
        # Don't block waiting for a hung keepalive socket thread if it timed out.
        executor.shutdown(wait=False, cancel_futures=True)
        try:
            owned_client.close()
        except Exception:
            pass


class ProviderAdapter(ABC):
    """Abstract adapter implemented by every AI provider backend."""

    name: str
    model: str

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        """Send messages and tool definitions to the model and return a normalized response."""

    def check_connection(self) -> tuple[bool, str]:
        """Verify credentials/reachability with a tiny non-destructive probe."""
        try:
            resp = self.generate(
                messages=[Message(role="user", content="Reply with OK.")],
                tools=[],
                max_tokens=16,
            )
            return True, f"Connected ({self.model}): {resp.text.strip()[:80] or 'OK'}"
        except ProviderError as exc:
            return False, exc.message
        except Exception as exc:
            return False, str(exc)
