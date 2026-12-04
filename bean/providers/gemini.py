"""Google Gemini REST API adapter."""

from __future__ import annotations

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

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiAdapter(ProviderAdapter):
    """Calls Google's Gemini generateContent API using httpx."""

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = "gemini"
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
        contents: list[dict[str, Any]] = []

        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                idx += 1
                continue

            if msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
                idx += 1
                continue

            if msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    fc_part: dict[str, Any] = {
                        "functionCall": {"name": tc.name, "args": tc.arguments}
                    }
                    thought_sig = tc.metadata.get("thoughtSignature")
                    if thought_sig:
                        fc_part["thoughtSignature"] = thought_sig
                    parts.append(fc_part)
                if not parts:
                    parts.append({"text": ""})
                contents.append({"role": "model", "parts": parts})
                idx += 1
                continue

            if msg.role == "tool":
                # Gemini requires all tool responses for a turn grouped in one user/function entry.
                tool_parts: list[dict[str, Any]] = []
                while idx < len(messages) and messages[idx].role == "tool":
                    tmsg = messages[idx]
                    tool_parts.append(
                        {
                            "functionResponse": {
                                "name": tmsg.tool_name or "tool",
                                "response": {"result": tmsg.content},
                            }
                        }
                    )
                    idx += 1
                contents.append({"role": "user", "parts": tool_parts})
                continue

            idx += 1

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        if system_parts:
            payload["system_instruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": t["parameters"],
                        }
                        for t in tools
                    ]
                }
            ]
        return payload

    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        url = f"{GEMINI_BASE_URL}/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = self._build_payload(messages, tools, max_tokens)
        resp = post_json_with_deadline(
            provider="gemini",
            url=url,
            headers=headers,
            payload=payload,
            timeout_seconds=self.timeout,
            client=self._client,
        )

        if resp.status_code >= 400:
            raise classify_http_error("gemini", resp.status_code, resp.text, resp.headers)

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            prompt_fb = data.get("promptFeedback", {})
            raise ProviderError("gemini", f"No candidates returned: {prompt_fb}")

        cand = candidates[0]
        raw_parts = cand.get("content", {}).get("parts", [])
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in raw_parts:
            if "text" in part and part["text"] is not None:
                text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"]
                meta: dict[str, Any] = {}
                if "thoughtSignature" in part:
                    meta["thoughtSignature"] = part["thoughtSignature"]
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_{uuid.uuid4().hex[:10]}",
                        name=str(fc.get("name", "")),
                        arguments=dict(fc.get("args") or {}),
                        metadata=meta,
                    )
                )

        raw_finish = str(cand.get("finishReason", "STOP")).upper()
        finish_reason = "length" if raw_finish == "MAX_TOKENS" else raw_finish.lower()

        usage_meta = data.get("usageMetadata") or {}
        in_tok = int(usage_meta.get("promptTokenCount", 0))
        out_tok = int(usage_meta.get("candidatesTokenCount", 0))
        tot_tok = int(usage_meta.get("totalTokenCount", in_tok + out_tok))

        return ProviderResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok),
            raw_metadata={"finishReason": raw_finish},
        )
