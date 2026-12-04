"""Anthropic Claude Messages API adapter."""

from __future__ import annotations

from typing import Any

import httpx

from bean.models import Message, ProviderResponse, TokenUsage, ToolCall
from bean.providers.base import (
    ProviderAdapter,
    classify_http_error,
    post_json_with_deadline,
)

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicAdapter(ProviderAdapter):
    """Calls Anthropic's Claude Messages API using httpx."""

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = "claude"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._client = client

    def _build_payload(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                idx += 1
                continue

            if msg.role == "user":
                converted.append({"role": "user", "content": msg.content})
                idx += 1
                continue

            if msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                converted.append({"role": "assistant", "content": blocks})
                idx += 1
                continue

            if msg.role == "tool":
                # Anthropic expects tool_result blocks grouped inside a single user turn.
                result_blocks: list[dict[str, Any]] = []
                while idx < len(messages) and messages[idx].role == "tool":
                    tmsg = messages[idx]
                    result_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tmsg.tool_call_id or "tool_call",
                            "content": tmsg.content,
                        }
                    )
                    idx += 1
                converted.append({"role": "user", "content": result_blocks})
                continue

            idx += 1

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": converted,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]
        return payload

    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        payload = self._build_payload(messages, tools, max_tokens)
        resp = post_json_with_deadline(
            provider="claude",
            url=ANTHROPIC_URL,
            headers=headers,
            payload=payload,
            timeout_seconds=self.timeout,
            client=self._client,
        )

        if resp.status_code >= 400:
            raise classify_http_error("claude", resp.status_code, resp.text, resp.headers)

        data = resp.json()
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in data.get("content", []):
            btype = block.get("type")
            if btype == "text":
                text_chunks.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id", "")),
                        name=str(block.get("name", "")),
                        arguments=dict(block.get("input") or {}),
                    )
                )

        stop_reason = str(data.get("stop_reason") or "end_turn")
        finish_reason = "length" if stop_reason == "max_tokens" else stop_reason

        usage_raw = data.get("usage") or {}
        in_tok = int(usage_raw.get("input_tokens", 0))
        out_tok = int(usage_raw.get("output_tokens", 0))

        return ProviderResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=in_tok + out_tok),
            raw_metadata={"stop_reason": stop_reason},
        )
