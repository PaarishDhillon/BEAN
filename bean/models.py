"""Core data models for Bean multi-AI orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class StrategyMode(str, Enum):
    """How Bean selects and rotates across configured AI providers."""

    FAILOVER = "failover"
    ROUND_ROBIN = "round_robin"


class RunStatus(str, Enum):
    """Lifecycle states for an orchestration run."""

    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    PAUSED_LIMITS = "paused_limits"
    FAILED = "failed"


class ProviderSpec(BaseModel):
    """Configuration for a single AI provider slot in the pipeline."""

    id: str = ""
    label: str = ""
    name: str
    model: str
    enabled: bool = True
    max_turns_per_slot: int = 4
    base_url: str | None = None
    api_key_env: str | None = None
    check_status: str = "untested"  # "untested" | "passed" | "failed"
    check_message: str = ""
    checked_at: str = ""


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by any AI provider."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Normalized tool execution result sent back to the AI provider."""

    tool_call_id: str
    name: str
    output: str
    is_error: bool = False


class Message(BaseModel):
    """Normalized chat message shared across provider adapters."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class TokenUsage(BaseModel):
    """Token consumption reported by a provider for one response."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens


class ProviderResponse(BaseModel):
    """Normalized response returned by a provider adapter."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class HandoffEvent(BaseModel):
    """Record of a handoff between two AI providers."""

    timestamp: str = Field(default_factory=utc_now_iso)
    from_provider: str
    from_model: str
    to_provider: str | None = None
    to_model: str | None = None
    reason: str
    last_response_excerpt: str = ""
    next_steps: str = ""
    files_snapshot: list[str] = Field(default_factory=list)


class TurnLogEntry(BaseModel):
    """Structured event logged for every orchestrator step."""

    step: int
    timestamp: str = Field(default_factory=utc_now_iso)
    provider: str
    model: str
    event_type: str = "turn"  # "turn" | "handoff" | "error" | "finish"
    assistant_text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    note: str = ""


class CommandRecord(BaseModel):
    """Summary of a shell command executed by an AI during a run."""

    timestamp: str = Field(default_factory=utc_now_iso)
    provider: str
    command: str
    exit_code: int
    output_excerpt: str = ""


class RunState(BaseModel):
    """Persistent state of a multi-AI project build, stored in .bean/state.json."""

    run_id: str
    goal: str
    workspace: str
    strategy: StrategyMode = StrategyMode.FAILOVER
    providers: list[ProviderSpec] = Field(default_factory=list)
    active_provider_index: int = 0
    exhausted_providers: dict[str, str] = Field(default_factory=dict)
    status: RunStatus = RunStatus.PENDING
    step_count: int = 0
    max_total_steps: int = 40
    allow_commands: bool = True
    final_result: str = ""
    last_ai_response: str = ""
    last_provider: str = ""
    pending_next_steps: str = ""
    files_touched: list[str] = Field(default_factory=list)
    commands_run: list[CommandRecord] = Field(default_factory=list)
    handoffs: list[HandoffEvent] = Field(default_factory=list)
    turns: list[TurnLogEntry] = Field(default_factory=list)
    usage_by_provider: dict[str, TokenUsage] = Field(default_factory=dict)
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class StepContext(BaseModel):
    """Serializable per-turn execution context for stateless step-by-step runs."""

    messages: list[Message] = Field(default_factory=list)
    active_provider_key: str = ""
    slot_turns: int = 0
    consecutive_text_only: int = 0
    length_retries: int = 0
    context_retries: int = 0
    saw_limit_error: bool = False
    cooldowns: dict[str, float] = Field(default_factory=dict)
