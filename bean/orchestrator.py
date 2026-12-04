"""Multi-AI project orchestration engine with automatic limit-based handoffs."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from bean.config import ConfigManager
from bean.handoff import (
    SYSTEM_PROMPT,
    build_handoff_markdown,
    build_provider_initial_prompt,
)
from bean.models import (
    HandoffEvent,
    Message,
    ProviderSpec,
    RunState,
    RunStatus,
    StepContext,
    StrategyMode,
    TokenUsage,
    TurnLogEntry,
    utc_now_iso,
)
from bean.providers import create_adapter
from bean.providers.base import (
    AuthError,
    ContextLimitError,
    ProviderAdapter,
    ProviderError,
    RateLimitOrQuotaError,
    TransientProviderError,
)
from bean.tools import WorkspaceTools, get_tool_schemas, scan_workspace_files

AdapterFactory = Callable[[ProviderSpec, ConfigManager], ProviderAdapter]
EventCallback = Callable[[dict[str, Any]], None]


class ProjectOrchestrator:
    """Drives multiple AI providers sequentially across a shared project workspace."""

    def __init__(
        self,
        workspace_dir: Path | str,
        config: ConfigManager | None = None,
        adapter_factory: AdapterFactory = create_adapter,
        event_callback: EventCallback | None = None,
        cancel_event: threading.Event | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.bean_dir = self.workspace_dir / ".bean"
        self.bean_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.bean_dir / "state.json"
        self.handoff_path = self.bean_dir / "HANDOFF.md"
        self.config = config or ConfigManager()
        self.adapter_factory = adapter_factory
        self.event_callback = event_callback
        self.cancel_event = cancel_event
        self.sleep_fn = sleep_fn

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.event_callback is not None:
            self.event_callback({"type": event_type, "timestamp": utc_now_iso(), **data})

    @staticmethod
    def _atomic_write_text(target: Path, content: str) -> None:
        tmp_path = target.with_name(f"{target.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp_path.write_text(content, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)

    def load_state(self) -> RunState | None:
        """Load saved RunState from <workspace>/.bean/state.json if present."""
        if not self.state_path.exists():
            return None
        for attempt in range(4):
            try:
                text = self.state_path.read_text(encoding="utf-8")
                if not text.strip():
                    raise ValueError("Empty state file")
                raw = json.loads(text)
                return RunState.model_validate(raw)
            except (json.JSONDecodeError, ValueError, PermissionError):
                if attempt == 3:
                    raise
                time.sleep(0.02)
        return None

    def save_state(self, state: RunState, handoff_reason: str = "") -> None:
        """Persist state.json and HANDOFF.md atomically for live polling and resume."""
        state.updated_at = utc_now_iso()
        self._atomic_write_text(self.state_path, state.model_dump_json(indent=2))
        handoff_md = build_handoff_markdown(state, self.workspace_dir, reason=handoff_reason)
        self._atomic_write_text(self.handoff_path, handoff_md)

    @staticmethod
    def _provider_key(spec: ProviderSpec) -> str:
        if spec.id:
            return f"{spec.id}:{spec.name}:{spec.model}"
        return f"{spec.name}:{spec.model}"

    @staticmethod
    def _provider_display(spec: ProviderSpec) -> str:
        return spec.label.strip() or spec.name

    def _is_eligible(
        self,
        state: RunState,
        spec: ProviderSpec,
        cooldowns: dict[str, float] | None = None,
    ) -> bool:
        if not spec.enabled:
            return False
        pkey = self._provider_key(spec)
        if pkey in state.exhausted_providers:
            return False
        if cooldowns and time.time() < cooldowns.get(pkey, 0.0):
            return False
        return True

    def _find_next_provider_index(
        self,
        state: RunState,
        start_after: int,
        allow_same: bool = False,
        cooldowns: dict[str, float] | None = None,
    ) -> int | None:
        total = len(state.providers)
        if total == 0:
            return None
        for offset in range(1, total + 1):
            idx = (start_after + offset) % total
            if idx == start_after and not allow_same:
                continue
            if self._is_eligible(state, state.providers[idx], cooldowns):
                return idx
        return None

    def _select_active_provider(
        self,
        state: RunState,
        cooldowns: dict[str, float] | None = None,
    ) -> tuple[int, ProviderSpec] | None:
        total = len(state.providers)
        if total == 0:
            return None
        start = state.active_provider_index % total
        for offset in range(total):
            idx = (start + offset) % total
            spec = state.providers[idx]
            if self._is_eligible(state, spec, cooldowns):
                state.active_provider_index = idx
                return idx, spec
        return None

    def _record_usage(self, state: RunState, provider_name: str, usage: TokenUsage) -> None:
        if provider_name not in state.usage_by_provider:
            state.usage_by_provider[provider_name] = TokenUsage()
        state.usage_by_provider[provider_name].add(usage)

    def _record_handoff(
        self,
        state: RunState,
        from_spec: ProviderSpec,
        next_idx: int | None,
        reason: str,
        next_steps: str = "",
    ) -> None:
        to_spec = state.providers[next_idx] if next_idx is not None else None
        from_disp = self._provider_display(from_spec)
        to_disp = self._provider_display(to_spec) if to_spec else None
        event = HandoffEvent(
            from_provider=from_disp,
            from_model=from_spec.model,
            to_provider=to_disp,
            to_model=to_spec.model if to_spec else None,
            reason=reason,
            last_response_excerpt=state.last_ai_response[:800],
            next_steps=next_steps,
            files_snapshot=scan_workspace_files(self.workspace_dir, max_files=60),
        )
        state.handoffs.append(event)
        state.turns.append(
            TurnLogEntry(
                step=state.step_count,
                provider=from_disp,
                model=from_spec.model,
                event_type="handoff",
                assistant_text=state.last_ai_response[:400],
                note=f"Handoff to {to_disp if to_disp else 'paused'}: {reason}",
            )
        )
        self._emit(
            "handoff",
            {
                "from_provider": from_disp,
                "from_model": from_spec.model,
                "to_provider": to_disp,
                "to_model": to_spec.model if to_spec else None,
                "reason": reason,
            },
        )

    def _build_final_summary(
        self,
        state: RunState,
        summary: str,
        verification: str = "",
    ) -> str:
        files = scan_workspace_files(self.workspace_dir, max_files=80)
        lines = [summary.strip()]
        if verification:
            lines.extend(["", "### Verification", verification.strip()])
        if files:
            lines.extend(["", "### Workspace Files", *(f"- `{f}`" for f in files)])
        if state.handoffs:
            lines.extend(
                [
                    "",
                    f"### Multi-AI Handoffs ({len(state.handoffs)})",
                    *(
                        f"- `{h.from_provider}` -> `{h.to_provider or 'paused'}`: {h.reason}"
                        for h in state.handoffs
                    ),
                ]
            )
        return "\n".join(lines).strip()

    def run_project(
        self,
        goal: str,
        providers: list[ProviderSpec],
        strategy: StrategyMode = StrategyMode.FAILOVER,
        max_total_steps: int = 40,
        allow_commands: bool = True,
    ) -> RunState:
        """Start and execute a new multi-AI project build."""
        if not providers:
            raise ValueError("At least one AI provider must be configured.")

        state = RunState(
            run_id=uuid.uuid4().hex[:12],
            goal=goal.strip(),
            workspace=str(self.workspace_dir),
            strategy=strategy,
            providers=[p.model_copy(deep=True) for p in providers],
            status=RunStatus.RUNNING,
            max_total_steps=max_total_steps,
            allow_commands=allow_commands,
        )
        self.save_state(state)
        self._emit("run_started", {"run_id": state.run_id, "goal": state.goal})
        return self._execute_loop(state)

    def resume_project(
        self,
        providers: list[ProviderSpec] | None = None,
        reset_exhausted: bool = True,
        extra_steps: int = 20,
        max_total_steps: int | None = None,
    ) -> RunState:
        """Resume an interrupted or limit-paused run from .bean/state.json."""
        state = self.load_state()
        if state is None:
            raise FileNotFoundError(f"No saved Bean state found in {self.state_path}.")
        if state.status == RunStatus.COMPLETED:
            return state
        if providers:
            state.providers = [p.model_copy(deep=True) for p in providers]
            state.active_provider_index = 0
        if reset_exhausted:
            state.exhausted_providers.clear()
        if max_total_steps is not None and max_total_steps > state.step_count:
            state.max_total_steps = max_total_steps
        elif state.step_count >= state.max_total_steps:
            state.max_total_steps = state.step_count + max(1, extra_steps)

        state.status = RunStatus.RUNNING
        state.error_message = ""
        self.save_state(state, handoff_reason="Manual resume requested by user")
        self._emit("run_resumed", {"run_id": state.run_id, "step_count": state.step_count})
        return self._execute_loop(state)

    def _check_cancelled(self, state: RunState) -> bool:
        if self.cancel_event is None or not self.cancel_event.is_set():
            return False
        state.status = RunStatus.PAUSED
        state.error_message = (
            "Build stopped by user. Click Resume Handoff (or run `bean resume`) to continue."
        )
        self.save_state(state, handoff_reason="Stopped by user")
        self._emit(
            "run_stopped",
            {"status": state.status.value, "error": state.error_message},
        )
        return True

    def _failover_on_error(
        self,
        state: RunState,
        current_idx: int,
        spec: ProviderSpec,
        reason: str,
        raw_error: str,
        cooldowns: dict[str, float] | None = None,
        cooldown_seconds: float = 0.0,
    ) -> None:
        pkey = self._provider_key(spec)
        if cooldown_seconds > 0 and cooldowns is not None:
            cooldowns[pkey] = time.time() + cooldown_seconds
            # Check if another provider can run right now; if not, record failure so run pauses cleanly.
            next_idx = self._find_next_provider_index(
                state, current_idx, allow_same=False, cooldowns=cooldowns
            )
            if next_idx is None:
                state.exhausted_providers[pkey] = raw_error
        else:
            state.exhausted_providers[pkey] = raw_error
            next_idx = self._find_next_provider_index(
                state, current_idx, allow_same=False, cooldowns=cooldowns
            )

        disp = self._provider_display(spec)
        state.turns.append(
            TurnLogEntry(
                step=state.step_count,
                provider=disp,
                model=spec.model,
                event_type="error",
                note=reason,
            )
        )
        self._record_handoff(state, spec, next_idx, reason=reason)
        if next_idx is not None:
            state.active_provider_index = next_idx
        self.save_state(state, handoff_reason=reason)

    def _generate_with_retries(
        self,
        adapter: ProviderAdapter,
        messages: list[Message],
        tool_schemas: list[dict[str, Any]],
        max_retries: int = 2,
    ):
        for attempt in range(max_retries + 1):
            try:
                return adapter.generate(messages=messages, tools=tool_schemas)
            except TransientProviderError:
                if attempt >= max_retries or (
                    self.cancel_event is not None and self.cancel_event.is_set()
                ):
                    raise
                self.sleep_fn(1.5 * (attempt + 1))

    def step_once(
        self,
        state: RunState,
        ctx: StepContext | None = None,
        max_retries: int = 2,
    ) -> tuple[RunState, StepContext]:
        """Advance an orchestration run by one AI turn and persist state."""
        ctx = ctx or StepContext(saw_limit_error=bool(state.exhausted_providers))
        if state.status != RunStatus.RUNNING:
            return state, ctx
        if self._check_cancelled(state):
            return state, ctx

        tools = WorkspaceTools(self.workspace_dir, allow_commands=state.allow_commands)
        tools.files_touched = list(state.files_touched)
        tools.commands_run = list(state.commands_run)
        tool_schemas = get_tool_schemas(allow_commands=state.allow_commands)

        for _ in range(2):
            if state.step_count >= state.max_total_steps:
                state.status = RunStatus.PAUSED_LIMITS
                state.error_message = (
                    f"Reached max_total_steps ({state.max_total_steps}). "
                    "Run `bean resume` or click Resume to continue."
                )
                self.save_state(state, handoff_reason=state.error_message)
                self._emit("run_stopped", {"status": state.status.value, "error": state.error_message})
                return state, ctx

            selected = self._select_active_provider(state, cooldowns=ctx.cooldowns)
            if selected is None:
                state.status = (
                    RunStatus.PAUSED_LIMITS if ctx.saw_limit_error else RunStatus.FAILED
                )
                details = "\n".join(
                    f"- {k}: {v}" for k, v in state.exhausted_providers.items()
                )
                state.error_message = (
                    "All configured AI providers hit limits or returned errors:\n"
                    f"{details}\n\n"
                    "Fix the provider/model/credits above and click Resume (or run `bean resume`)."
                ).strip()
                self.save_state(state, handoff_reason=state.error_message)
                self._emit(
                    "run_stopped",
                    {"status": state.status.value, "error": state.error_message},
                )
                return state, ctx

            current_idx, spec = selected
            pkey = self._provider_key(spec)

            # Check if the active provider finished its round-robin turn slot.
            if (
                ctx.active_provider_key == pkey
                and state.strategy == StrategyMode.ROUND_ROBIN
                and ctx.slot_turns >= max(1, spec.max_turns_per_slot)
            ):
                next_idx = self._find_next_provider_index(
                    state, current_idx, allow_same=False, cooldowns=ctx.cooldowns
                )
                if next_idx is not None:
                    reason = f"Round-robin turn slot ({ctx.slot_turns} turns) completed."
                    self._record_handoff(
                        state,
                        spec,
                        next_idx,
                        reason=reason,
                        next_steps=state.pending_next_steps,
                    )
                    state.active_provider_index = next_idx
                    ctx.messages = []
                    ctx.active_provider_key = ""
                    ctx.slot_turns = 0
                    ctx.consecutive_text_only = 0
                    ctx.length_retries = 0
                    self.save_state(state, handoff_reason=reason)
                    continue

            if ctx.active_provider_key != pkey or not ctx.messages:
                ctx.messages = [
                    Message(role="system", content=SYSTEM_PROMPT),
                    Message(
                        role="user",
                        content=build_provider_initial_prompt(state, self.workspace_dir),
                    ),
                ]
                ctx.active_provider_key = pkey
                ctx.slot_turns = 0
                ctx.consecutive_text_only = 0
                ctx.length_retries = 0
                self._emit(
                    "provider_active",
                    {"provider": spec.name, "model": spec.model, "step": state.step_count},
                )

            try:
                adapter = self.adapter_factory(spec, self.config)
            except Exception as exc:
                self._failover_on_error(
                    state,
                    current_idx,
                    spec,
                    reason=str(exc),
                    raw_error=str(exc),
                    cooldowns=ctx.cooldowns,
                )
                ctx.messages = []
                ctx.active_provider_key = ""
                return state, ctx

            try:
                resp = self._generate_with_retries(
                    adapter, ctx.messages, tool_schemas, max_retries=max_retries
                )
            except RateLimitOrQuotaError as exc:
                ctx.saw_limit_error = True
                self._failover_on_error(
                    state,
                    current_idx,
                    spec,
                    reason=f"Rate/quota limit reached: {exc.message}",
                    raw_error=exc.message,
                    cooldowns=ctx.cooldowns,
                )
                ctx.messages = []
                ctx.active_provider_key = ""
                return state, ctx
            except TransientProviderError as exc:
                ctx.saw_limit_error = True
                self._failover_on_error(
                    state,
                    current_idx,
                    spec,
                    reason=f"Temporary provider outage/timeout (cooldown 45s): {exc.message}",
                    raw_error=exc.message,
                    cooldowns=ctx.cooldowns,
                    cooldown_seconds=45.0,
                )
                ctx.messages = []
                ctx.active_provider_key = ""
                return state, ctx
            except ContextLimitError as exc:
                ctx.saw_limit_error = True
                ctx.context_retries += 1
                reason = f"Context window limit reached: {exc.message}"
                next_idx = self._find_next_provider_index(
                    state, current_idx, allow_same=False, cooldowns=ctx.cooldowns
                )
                if next_idx is None and ctx.context_retries > 2:
                    state.exhausted_providers[pkey] = exc.message
                self._record_handoff(state, spec, next_idx, reason=reason)
                if next_idx is not None:
                    state.active_provider_index = next_idx
                ctx.messages = []
                ctx.active_provider_key = ""
                self.save_state(state, handoff_reason=reason)
                return state, ctx
            except (AuthError, ProviderError, Exception) as exc:
                self._failover_on_error(
                    state,
                    current_idx,
                    spec,
                    reason=f"Provider error: {exc}",
                    raw_error=str(exc),
                    cooldowns=ctx.cooldowns,
                )
                ctx.messages = []
                ctx.active_provider_key = ""
                return state, ctx

            # Successful turn from adapter
            disp = self._provider_display(spec)
            state.step_count += 1
            ctx.slot_turns += 1
            self._record_usage(state, disp, resp.usage)

            if resp.text:
                state.last_ai_response = resp.text
                state.last_provider = f"{disp} ({spec.model})"

            ctx.messages.append(
                Message(
                    role="assistant",
                    content=resp.text,
                    tool_calls=resp.tool_calls,
                )
            )

            if resp.tool_calls:
                ctx.consecutive_text_only = 0
                ctx.length_retries = 0
                tool_results = []
                handoff_signal: dict[str, Any] | None = None
                finish_signal: dict[str, Any] | None = None

                for tc in resp.tool_calls:
                    result, signal = tools.execute(tc, provider_name=disp)
                    tool_results.append(result)
                    ctx.messages.append(
                        Message(
                            role="tool",
                            content=result.output,
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                        )
                    )
                    if signal.get("action") == "handoff":
                        handoff_signal = signal
                    elif signal.get("action") == "finish":
                        finish_signal = signal

                state.files_touched = list(tools.files_touched)
                state.commands_run = list(tools.commands_run)
                state.turns.append(
                    TurnLogEntry(
                        step=state.step_count,
                        provider=disp,
                        model=spec.model,
                        event_type="finish" if finish_signal else "turn",
                        assistant_text=resp.text,
                        tool_calls=resp.tool_calls,
                        tool_results=tool_results,
                        usage=resp.usage,
                    )
                )
                self._emit(
                    "turn",
                    {
                        "step": state.step_count,
                        "provider": disp,
                        "model": spec.model,
                        "tools": [tc.name for tc in resp.tool_calls],
                        "text_excerpt": resp.text[:200],
                    },
                )

                if finish_signal is not None:
                    state.status = RunStatus.COMPLETED
                    state.final_result = self._build_final_summary(
                        state,
                        summary=finish_signal.get("summary") or resp.text or "Project completed.",
                        verification=finish_signal.get("verification", ""),
                    )
                    self.save_state(state)
                    self._emit("run_completed", {"run_id": state.run_id, "step_count": state.step_count})
                    return state, ctx

                if handoff_signal is not None:
                    summary = handoff_signal.get("summary", "").strip()
                    next_steps = handoff_signal.get("next_steps", "").strip()
                    if summary:
                        state.last_ai_response = summary
                    state.pending_next_steps = next_steps
                    next_idx = self._find_next_provider_index(
                        state, current_idx, allow_same=True, cooldowns=ctx.cooldowns
                    )
                    reason = f"{spec.name} requested explicit handoff."
                    self._record_handoff(
                        state, spec, next_idx, reason=reason, next_steps=next_steps
                    )
                    if next_idx is not None:
                        state.active_provider_index = next_idx
                    ctx.messages = []
                    ctx.active_provider_key = ""
                    ctx.slot_turns = 0
                    self.save_state(state, handoff_reason=reason)
                    return state, ctx

                self.save_state(state)
                return state, ctx

            # No tool calls returned
            state.turns.append(
                TurnLogEntry(
                    step=state.step_count,
                    provider=disp,
                    model=spec.model,
                    event_type="turn",
                    assistant_text=resp.text,
                    usage=resp.usage,
                    note=f"text-only response (finish_reason={resp.finish_reason})",
                )
            )
            self._emit(
                "turn",
                {
                    "step": state.step_count,
                    "provider": disp,
                    "model": spec.model,
                    "tools": [],
                    "text_excerpt": resp.text[:200],
                },
            )

            if resp.finish_reason == "length":
                ctx.length_retries += 1
                if ctx.length_retries >= 2:
                    next_idx = self._find_next_provider_index(
                        state, current_idx, allow_same=False, cooldowns=ctx.cooldowns
                    )
                    if next_idx is not None:
                        reason = f"{spec.name} output hit max_tokens twice."
                        self._record_handoff(state, spec, next_idx, reason=reason)
                        state.active_provider_index = next_idx
                        ctx.messages = []
                        ctx.active_provider_key = ""
                        self.save_state(state, handoff_reason=reason)
                        return state, ctx
                ctx.messages.append(
                    Message(
                        role="user",
                        content=(
                            "Your output was truncated at max_tokens. Continue building in the "
                            "workspace using your file tools, or call `finish_project`."
                        ),
                    )
                )
                self.save_state(state)
                return state, ctx

            ctx.consecutive_text_only += 1
            if ctx.consecutive_text_only == 1:
                ctx.messages.append(
                    Message(
                        role="user",
                        content=(
                            "Please use the workspace tools (`write_file`, `edit_file`, "
                            "`run_command`) to create/verify files, or call `finish_project` "
                            "if your response is already the complete final output."
                        ),
                    )
                )
                self.save_state(state)
                return state, ctx

            state.status = RunStatus.COMPLETED
            state.final_result = self._build_final_summary(
                state,
                summary=resp.text or state.last_ai_response or "Completed.",
            )
            self.save_state(state)
            self._emit("run_completed", {"run_id": state.run_id, "step_count": state.step_count})
            return state, ctx

        return state, ctx

    def _execute_loop(self, state: RunState) -> RunState:
        ctx = StepContext(saw_limit_error=bool(state.exhausted_providers))
        while state.status == RunStatus.RUNNING:
            state, ctx = self.step_once(state, ctx)
        return state
