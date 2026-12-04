"""OpenAI, OpenRouter, and OpenAI-compatible REST adapter."""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from bean.models import Message, ProviderResponse, TokenUsage, ToolCall
from bean.providers.base import (
    ProviderAdapter,
    ProviderError,
    classify_http_error,
    post_json_with_deadline,
)

PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "opencode": "https://opencode.ai/zen/v1",
}


class OpenAICompatAdapter(ProviderAdapter):
    """Adapter for OpenAI / ChatGPT, OpenRouter, and custom OpenAI-compatible APIs."""

    def __init__(
        self,
        name: str,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.api_key = api_key
        resolved_base = (base_url or PROVIDER_DEFAULT_URLS.get(name, "")).rstrip("/")
        if not resolved_base:
            raise ValueError(f"Missing base_url for OpenAI-compatible provider '{name}'.")
        self.base_url = resolved_base
        self.timeout = timeout
        self._client = client

    def _build_payload(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int,
        use_max_completion_tokens: bool = False,
    ) -> dict[str, Any]:
        converted: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role in ("system", "user"):
                converted.append({"role": msg.role, "content": msg.content})
            elif msg.role == "assistant":
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content if msg.content else None,
                }
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                elif entry["content"] is None:
                    entry["content"] = ""
                converted.append(entry)
            elif msg.role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "tool_call",
                        "content": msg.content,
                    }
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": converted,
        }
        if use_max_completion_tokens:
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens

        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
        return payload

    def _post(self, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        url = f"{self.base_url}/chat/completions"
        return post_json_with_deadline(
            provider=self.name,
            url=url,
            headers=headers,
            payload=payload,
            timeout_seconds=self.timeout,
            client=self._client,
        )

    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/bean-orchestrator"
            headers["X-Title"] = "Bean Multi-AI Orchestrator"

        payload = self._build_payload(messages, tools, max_tokens, use_max_completion_tokens=False)
        resp = self._post(payload, headers)
        # Newer OpenAI reasoning/GPT-5 models require max_completion_tokens instead of max_tokens.
        if resp.status_code == 400 and "max_completion_tokens" in resp.text:
            payload = self._build_payload(
                messages, tools, max_tokens, use_max_completion_tokens=True
            )
            resp = self._post(payload, headers)

        if resp.status_code >= 400:
            raise classify_http_error(self.name, resp.status_code, resp.text, resp.headers)

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(self.name, f"No choices returned: {data}")

        choice = choices[0]
        message = choice.get("message") or {}
        text = str(message.get("content") or "").strip()
        tool_calls: list[ToolCall] = []

        for raw_tc in message.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}
            tool_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"{self.name}_{uuid.uuid4().hex[:10]}"),
                    name=str(fn.get("name") or ""),
                    arguments=parsed_args if isinstance(parsed_args, dict) else {},
                )
            )

        finish_reason = str(choice.get("finish_reason") or "stop")
        usage_raw = data.get("usage") or {}
        in_tok = int(usage_raw.get("prompt_tokens", 0))
        out_tok = int(usage_raw.get("completion_tokens", 0))
        tot_tok = int(usage_raw.get("total_tokens", in_tok + out_tok))

        return ProviderResponse(
            text=text,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok),
            raw_metadata={"finish_reason": finish_reason},
        )
