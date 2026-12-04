"""Tests for Gemini, Anthropic, and OpenAI-compatible provider adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from bean.models import Message, ToolCall
from bean.providers.anthropic import AnthropicAdapter
from bean.providers.base import (
    AuthError,
    ContextLimitError,
    RateLimitOrQuotaError,
    TransientProviderError,
)
from bean.providers.gemini import GeminiAdapter
from bean.providers.openai_compat import OpenAICompatAdapter


def test_gemini_adapter_tool_calls_and_thought_signature() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        assert request.headers["x-goog-api-key"] == "gem-key"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Creating file now."},
                                {
                                    "functionCall": {
                                        "name": "write_file",
                                        "args": {"path": "a.py", "content": "x=1"},
                                    },
                                    "thoughtSignature": "sig_abc123",
                                },
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 20,
                    "totalTokenCount": 70,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GeminiAdapter(model="gemini-2.5-flash", api_key="gem-key", client=client)

    resp = adapter.generate(
        messages=[
            Message(role="system", content="Be concise."),
            Message(role="user", content="Build a.py"),
            Message(
                role="assistant",
                content="Checking",
                tool_calls=[
                    ToolCall(
                        id="tc1",
                        name="list_files",
                        arguments={},
                        metadata={"thoughtSignature": "prev_sig"},
                    )
                ],
            ),
            Message(role="tool", content=".", tool_call_id="tc1", tool_name="list_files"),
        ],
        tools=[
            {
                "name": "write_file",
                "description": "Write file",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    )

    assert resp.text == "Creating file now."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "write_file"
    assert resp.tool_calls[0].metadata["thoughtSignature"] == "sig_abc123"
    assert resp.usage.total_tokens == 70
    assert seen_payloads[0]["system_instruction"]["parts"][0]["text"] == "Be concise."
    assert (
        seen_payloads[0]["contents"][1]["parts"][1]["thoughtSignature"] == "prev_sig"
    )


def test_gemini_adapter_rate_limit_classification() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "12"},
            json={"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GeminiAdapter(model="gemini-2.5-flash", api_key="gem-key", client=client)
    with pytest.raises(RateLimitOrQuotaError) as exc_info:
        adapter.generate([Message(role="user", content="hi")], [])
    assert exc_info.value.retry_after == 12.0


def test_anthropic_adapter_tool_roundtrip_and_credit_exhausted() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "text", "text": "Inspecting workspace."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "list_files",
                            "input": {"path": "."},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 30, "output_tokens": 15},
                },
            )
        return httpx.Response(
            400,
            json={"error": {"type": "invalid_request_error", "message": "Your credit balance is too low"}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = AnthropicAdapter(model="claude-sonnet-4-20250514", api_key="ant-key", client=client)

    resp = adapter.generate(
        messages=[Message(role="system", content="Sys"), Message(role="user", content="Hi")],
        tools=[{"name": "list_files", "description": "List", "parameters": {"type": "object"}}],
    )
    assert resp.tool_calls[0].id == "toolu_1"
    assert resp.usage.total_tokens == 45
    assert seen[0]["system"] == "Sys"

    with pytest.raises(RateLimitOrQuotaError):
        adapter.generate([Message(role="user", content="next")], [])


def test_openai_compat_max_completion_tokens_fallback_and_errors() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls == 1 and "max_tokens" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'."}},
            )
        if calls == 2:
            assert "max_completion_tokens" in body
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Done",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "finish_project",
                                            "arguments": '{"summary": "Built app"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                },
            )
        if calls == 3:
            return httpx.Response(402, json={"error": {"message": "Insufficient credits"}})
        if calls == 4:
            return httpx.Response(400, json={"error": {"message": "context_length_exceeded"}})
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatAdapter(name="openai", model="gpt-5", api_key="sk-test", client=client)

    resp = adapter.generate([Message(role="user", content="build")], [])
    assert resp.tool_calls[0].name == "finish_project"
    assert resp.tool_calls[0].arguments["summary"] == "Built app"

    with pytest.raises(RateLimitOrQuotaError):
        adapter.generate([Message(role="user", content="build")], [])

    with pytest.raises(ContextLimitError):
        adapter.generate([Message(role="user", content="build")], [])

    with pytest.raises(AuthError):
        adapter.generate([Message(role="user", content="build")], [])


def test_gemini_503_classified_as_transient_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"error": {"code": 503, "message": "This model is currently experiencing high demand."}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GeminiAdapter(model="gemini-3.5-flash-lite", api_key="gem-key", client=client)
    with pytest.raises(TransientProviderError):
        adapter.generate([Message(role="user", content="hi")], [])


def test_opencode_adapter_default_url_and_html_405_hint(tmp_path) -> None:
    from bean.config import ConfigManager
    from bean.models import ProviderSpec
    from bean.providers import create_adapter
    from bean.providers.base import ProviderError

    cfg = ConfigManager(tmp_path)
    cfg.save_keys({"opencode": "oc_test_key"})
    adapter = create_adapter(
        ProviderSpec(name="opencode", model="deepseek-v4.1-flash-free"), cfg
    )
    assert adapter.base_url == "https://opencode.ai/zen/v1"

    def html_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(405, text="<!doctype html><html><body>Method Not Allowed</body></html>")

    bad_client = httpx.Client(transport=httpx.MockTransport(html_handler))
    custom = OpenAICompatAdapter(
        name="custom",
        model="local-model",
        api_key="oc_test_key",
        base_url="https://opencode.ai",
        client=bad_client,
    )
    with pytest.raises(ProviderError) as exc_info:
        custom.generate([Message(role="user", content="hi")], [])
    assert "HTML instead of JSON" in exc_info.value.message
