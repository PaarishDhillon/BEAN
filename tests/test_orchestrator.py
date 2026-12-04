"""Integration tests for multi-AI orchestration, limit handoff, round-robin, and resume."""

from __future__ import annotations

from pathlib import Path

from bean.config import ConfigManager
from bean.models import ProviderResponse, ProviderSpec, RunStatus, StrategyMode, TokenUsage, ToolCall
from bean.orchestrator import ProjectOrchestrator
from bean.providers.base import ProviderAdapter, RateLimitOrQuotaError, TransientProviderError


class ScriptedAdapter(ProviderAdapter):
    """Test adapter driven by a list of callables or responses."""

    def __init__(self, name: str, model: str, steps: list) -> None:
        self.name = name
        self.model = model
        self._steps = list(steps)
        self.seen_prompts: list[str] = []

    def generate(self, messages, tools, max_tokens=4096) -> ProviderResponse:
        user_text = "\n".join(m.content for m in messages if m.role == "user")
        self.seen_prompts.append(user_text)
        action = self._steps.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


def test_failover_handoff_captures_last_response_and_continues_project(tmp_path: Path) -> None:
    ws = tmp_path / "app"
    gemini = ScriptedAdapter(
        "gemini",
        "gemini-2.5-flash",
        [
            ProviderResponse(
                text="Created core calculator module in calc.py.",
                tool_calls=[
                    ToolCall(
                        id="g1",
                        name="write_file",
                        arguments={"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"},
                    )
                ],
                usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
            ),
            RateLimitOrQuotaError("gemini", "HTTP 429: RESOURCE_EXHAUSTED", status_code=429),
        ],
    )
    claude = ScriptedAdapter(
        "claude",
        "claude-sonnet-4",
        [
            ProviderResponse(
                text="Saw calc.py from Gemini. Writing unit tests now.",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={
                            "path": "test_calc.py",
                            "content": "from calc import add\nassert add(2, 3) == 5\n",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=80, output_tokens=30, total_tokens=110),
            ),
            ProviderResponse(
                text="Verified and complete.",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="finish_project",
                        arguments={
                            "summary": "Built calc.py and test_calc.py cleanly.",
                            "verification": "Assertions pass.",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=60, output_tokens=25, total_tokens=85),
            ),
        ],
    )
    adapters = {"gemini": gemini, "claude": claude}

    orch = ProjectOrchestrator(
        workspace_dir=ws,
        config=ConfigManager(tmp_path),
        adapter_factory=lambda spec, _: adapters[spec.name],
    )
    state = orch.run_project(
        goal="Build a tiny calculator module with tests.",
        providers=[
            ProviderSpec(name="gemini", model="gemini-2.5-flash"),
            ProviderSpec(name="claude", model="claude-sonnet-4"),
        ],
        strategy=StrategyMode.FAILOVER,
    )

    assert state.status == RunStatus.COMPLETED
    assert (ws / "calc.py").exists()
    assert (ws / "test_calc.py").exists()
    assert len(state.handoffs) == 1
    assert state.handoffs[0].from_provider == "gemini"
    assert state.handoffs[0].to_provider == "claude"
    assert "Created core calculator module in calc.py." in state.handoffs[0].last_response_excerpt

    # Confirm Claude actually received the compiled handoff brief containing Gemini's work
    claude_prompt = claude.seen_prompts[0]
    assert "HANDOFF BRIEF" in claude_prompt
    assert "Created core calculator module in calc.py." in claude_prompt
    assert "calc.py" in claude_prompt
    assert "Build a tiny calculator module with tests." in claude_prompt
    assert state.usage_by_provider["gemini"].total_tokens == 60
    assert state.usage_by_provider["claude"].total_tokens == 195


def test_pause_when_all_providers_hit_limits_and_resume_later(tmp_path: Path) -> None:
    ws = tmp_path / "resumable"
    first_pass = {
        "gemini": ScriptedAdapter(
            "gemini",
            "gemini-2.5-flash",
            [
                ProviderResponse(
                    text="Wrote step 1 file.",
                    tool_calls=[
                        ToolCall(id="g1", name="write_file", arguments={"path": "one.txt", "content": "1"})
                    ],
                ),
                RateLimitOrQuotaError("gemini", "HTTP 429 limit"),
            ],
        ),
        "openai": ScriptedAdapter(
            "openai",
            "gpt-4o",
            [RateLimitOrQuotaError("openai", "HTTP 429 insufficient_quota")],
        ),
    }

    orch = ProjectOrchestrator(
        workspace_dir=ws,
        config=ConfigManager(tmp_path),
        adapter_factory=lambda spec, _: first_pass[spec.name],
    )
    paused = orch.run_project(
        goal="Create one.txt and two.txt",
        providers=[
            ProviderSpec(name="gemini", model="gemini-2.5-flash"),
            ProviderSpec(name="openai", model="gpt-4o"),
        ],
    )
    assert paused.status == RunStatus.PAUSED_LIMITS
    assert (ws / "one.txt").exists()
    assert (ws / ".bean" / "HANDOFF.md").exists()

    # Later user resumes after quota resets
    second_pass = {
        "gemini": ScriptedAdapter(
            "gemini",
            "gemini-2.5-flash",
            [
                ProviderResponse(
                    text="Added two.txt and finished.",
                    tool_calls=[
                        ToolCall(id="g2", name="write_file", arguments={"path": "two.txt", "content": "2"}),
                        ToolCall(id="g3", name="finish_project", arguments={"summary": "Both files ready."}),
                    ],
                )
            ],
        ),
        "openai": ScriptedAdapter("openai", "gpt-4o", []),
    }
    resumed_orch = ProjectOrchestrator(
        workspace_dir=ws,
        config=ConfigManager(tmp_path),
        adapter_factory=lambda spec, _: second_pass[spec.name],
    )
    done = resumed_orch.resume_project()
    assert done.status == RunStatus.COMPLETED
    assert (ws / "two.txt").exists()
    assert "Both files ready." in done.final_result


def test_round_robin_collaboration_rotates_providers_one_by_one(tmp_path: Path) -> None:
    ws = tmp_path / "rr_app"
    gemini = ScriptedAdapter(
        "gemini",
        "gemini-2.5-flash",
        [
            ProviderResponse(
                text="Gemini created config.py",
                tool_calls=[
                    ToolCall(id="g1", name="write_file", arguments={"path": "config.py", "content": "PORT=8080\n"})
                ],
            )
        ],
    )
    claude = ScriptedAdapter(
        "claude",
        "claude-sonnet-4",
        [
            ProviderResponse(
                text="Claude created server.py and finished.",
                tool_calls=[
                    ToolCall(id="c1", name="write_file", arguments={"path": "server.py", "content": "import config\n"}),
                    ToolCall(id="c2", name="finish_project", arguments={"summary": "Server built in 2 turns."}),
                ],
            )
        ],
    )
    adapters = {"gemini": gemini, "claude": claude}

    orch = ProjectOrchestrator(
        workspace_dir=ws,
        config=ConfigManager(tmp_path),
        adapter_factory=lambda spec, _: adapters[spec.name],
    )
    state = orch.run_project(
        goal="Build config and server sequentially.",
        providers=[
            ProviderSpec(name="gemini", model="gemini-2.5-flash", max_turns_per_slot=1),
            ProviderSpec(name="claude", model="claude-sonnet-4", max_turns_per_slot=2),
        ],
        strategy=StrategyMode.ROUND_ROBIN,
    )

    assert state.status == RunStatus.COMPLETED
    assert (ws / "config.py").exists()
    assert (ws / "server.py").exists()
    assert len(state.handoffs) == 1
    assert "Round-robin" in state.handoffs[0].reason
    assert "Gemini created config.py" in claude.seen_prompts[0]


def test_transient_503_retries_and_cooldown_handoff_without_permanent_exhaustion(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "transient_app"
    # Gemini fails 3 times (initial + 2 retries) -> goes on cooldown and hands off to openrouter
    gemini = ScriptedAdapter(
        "gemini",
        "gemini-3.5-flash-lite",
        [
            TransientProviderError("gemini", "HTTP 503 high demand", status_code=503),
            TransientProviderError("gemini", "HTTP 503 high demand", status_code=503),
            TransientProviderError("gemini", "HTTP 503 high demand", status_code=503),
        ],
    )
    openrouter = ScriptedAdapter(
        "openrouter",
        "openrouter/free",
        [
            # First call recovers from one transient blip via retry!
            TransientProviderError("openrouter", "HTTP 502 bad gateway", status_code=502),
            ProviderResponse(
                text="OpenRouter wrote index.html and finished.",
                tool_calls=[
                    ToolCall(id="o1", name="write_file", arguments={"path": "index.html", "content": "<h1>Hi</h1>"}),
                    ToolCall(id="o2", name="finish_project", arguments={"summary": "Done after transient recovery."}),
                ],
            ),
        ],
    )
    adapters = {"gemini": gemini, "openrouter": openrouter}
    sleeps: list[float] = []

    orch = ProjectOrchestrator(
        workspace_dir=ws,
        config=ConfigManager(tmp_path),
        adapter_factory=lambda spec, _: adapters[spec.name],
        sleep_fn=lambda s: sleeps.append(s),
    )
    state = orch.run_project(
        goal="Create index.html",
        providers=[
            ProviderSpec(name="gemini", model="gemini-3.5-flash-lite"),
            ProviderSpec(name="openrouter", model="openrouter/free"),
        ],
    )

    assert state.status == RunStatus.COMPLETED
    assert (ws / "index.html").exists()
    # Gemini went on temporary cooldown, NOT permanent exhausted_providers
    assert "gemini:gemini-3.5-flash-lite" not in state.exhausted_providers
    assert len(state.handoffs) == 1
    assert "Temporary provider outage" in state.handoffs[0].reason
    assert len(sleeps) >= 3


def test_cooperative_cancel_pauses_cleanly(tmp_path: Path) -> None:
    import threading

    ws = tmp_path / "cancel_app"
    cancel_ev = threading.Event()

    class CancellingAdapter(ProviderAdapter):
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def generate(self, messages, tools, max_tokens=4096) -> ProviderResponse:
            cancel_ev.set()
            return ProviderResponse(
                text="Wrote partial file before pause.",
                tool_calls=[
                    ToolCall(id="g1", name="write_file", arguments={"path": "part.py", "content": "x = 1\n"})
                ],
            )

    orch = ProjectOrchestrator(
        workspace_dir=ws,
        config=ConfigManager(tmp_path),
        adapter_factory=lambda spec, _: CancellingAdapter(),
        cancel_event=cancel_ev,
    )
    state = orch.run_project(
        goal="Build app",
        providers=[ProviderSpec(name="gemini", model="gemini-3.5-flash-lite")],
    )
    assert state.status == RunStatus.PAUSED
    assert (ws / "part.py").exists()
    assert "Stopped by user" in (ws / ".bean" / "HANDOFF.md").read_text(encoding="utf-8")


def test_multi_account_same_provider_and_model_failover(tmp_path: Path) -> None:
    ws = tmp_path / "multi_acc"
    acc1 = ScriptedAdapter(
        "gemini",
        "gemini-3.5-flash-lite",
        [
            ProviderResponse(
                text="Account 1 created step1.py.",
                tool_calls=[
                    ToolCall(id="a1", name="write_file", arguments={"path": "step1.py", "content": "x = 1\n"})
                ],
            ),
            RateLimitOrQuotaError("gemini", "HTTP 429 quota exceeded on account 1", status_code=429),
        ],
    )
    acc2 = ScriptedAdapter(
        "gemini",
        "gemini-3.5-flash-lite",
        [
            ProviderResponse(
                text="Account 2 finished step2.py.",
                tool_calls=[
                    ToolCall(id="a2", name="write_file", arguments={"path": "step2.py", "content": "y = 2\n"}),
                    ToolCall(id="a3", name="finish_project", arguments={"summary": "Finished via backup account."}),
                ],
            )
        ],
    )
    adapters_by_id = {"acc_1": acc1, "acc_2": acc2}

    orch = ProjectOrchestrator(
        workspace_dir=ws,
        config=ConfigManager(tmp_path),
        adapter_factory=lambda spec, _: adapters_by_id[spec.id],
    )
    state = orch.run_project(
        goal="Test multiple accounts on same model",
        providers=[
            ProviderSpec(id="acc_1", label="Gemini Main", name="gemini", model="gemini-3.5-flash-lite"),
            ProviderSpec(id="acc_2", label="Gemini Backup", name="gemini", model="gemini-3.5-flash-lite"),
        ],
    )

    assert state.status == RunStatus.COMPLETED
    assert (ws / "step1.py").exists()
    assert (ws / "step2.py").exists()
    assert len(state.handoffs) == 1
    assert state.handoffs[0].from_provider == "Gemini Main"
    assert state.handoffs[0].to_provider == "Gemini Backup"
