"""Tests for ReActRuntime multi-turn tool calling loop (Issue #19)."""

from __future__ import annotations

from typing import Any, Dict, List, Type

import pytest
from contracts.models import (
    ContextBundle,
    LLMResponse,
    Persona,
    RequestEnvelope,
    RouteDecision,
    SurfaceContext,
    TokenUsage,
    ToolSpec,
)
from personas_runtime import ReActRuntime, RuntimeRegistry
from personas_tools_core.enforcer import ToolScopeEnforcer
from personas_tools_core.executor import ToolExecutor
from personas_tools_core.registry import ToolRegistry
from personas_tools_impl.echo_tool import register_default_tools
from safety_approval.manager import ApprovalManagerRegistry
from safety_risk_classifier.classifier import RuleBasedRiskClassifier


class ScriptedSequenceLLM:
    """Fake LLMProvider returning a scripted sequence of LLMResponse steps."""

    def __init__(self, responses: List[LLMResponse]) -> None:
        self._responses = list(responses)
        self.prompts: List[str] = []

    async def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        return LLMResponse(text="unused")

    async def structured(
        self,
        prompt: str,
        schema: Type[Any] | Dict[str, Any],
        system: str = "",
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> LLMResponse:
        self.prompts.append(prompt)
        if not self._responses:
            raise RuntimeError("No more scripted responses")
        return self._responses.pop(0)


def _make_persona() -> Persona:
    return Persona(
        id="coder",
        name="Coder",
        description="Coder persona",
        system_prompt="You are Coder.",
        allowed_tools=["echo", "destructive_wipe"],
        default_autonomy="semi",
    )


def _make_envelope(text: str = "Echo hello then answer") -> RequestEnvelope:
    return RequestEnvelope(
        message_id="msg-react-1",
        session_id="sess-react-1",
        user_id="user-1",
        raw_text=text,
        surface_context=SurfaceContext(surface_type="cli", client_id="cli-1"),
    )


def _make_context(budget: int = 2048) -> ContextBundle:
    return ContextBundle(
        persona_prompt="You are Coder.",
        history=[{"user_text": "prev", "reply_text": "ok"}],
        memory=[],
        tool_specs=[ToolSpec(name="echo", description="Echoes message")],
        token_budget=budget,
        estimated_tokens=50,
    )


class TestReActRuntime:
    @pytest.mark.asyncio
    async def test_multi_turn_tool_execution_and_usage_accumulation(self) -> None:
        ToolRegistry.reset()
        register_default_tools()
        ApprovalManagerRegistry.register_defaults()
        executor = ToolExecutor(
            ToolScopeEnforcer(),
            RuleBasedRiskClassifier(),
            ApprovalManagerRegistry.get("auto_approve"),
        )

        llm = ScriptedSequenceLLM(
            [
                LLMResponse(
                    parsed={
                        "thought": "I should echo hello first.",
                        "action": "echo",
                        "action_input": {"message": "hello"},
                    },
                    usage=TokenUsage(prompt_tokens=100, completion_tokens=20, estimated=False),
                ),
                LLMResponse(
                    parsed={
                        "thought": "Got echo output, now answer.",
                        "action": None,
                        "final_answer": "Echoed: hello",
                    },
                    usage=TokenUsage(prompt_tokens=150, completion_tokens=30, estimated=False),
                ),
            ]
        )

        runtime = ReActRuntime(llm_provider=llm, max_turns=5)
        decision = RouteDecision(
            persona="coder",
            tool_scope=["echo"],
            autonomy="semi",
            confidence=0.95,
            reasoning="Test ReAct",
        )
        res = await runtime.execute(
            envelope=_make_envelope(),
            decision=decision,
            persona=_make_persona(),
            tool_executor=executor,
            context=_make_context(),
        )
        assert res.reply_text == "Echoed: hello"
        assert len(res.tool_results) == 1
        assert res.tool_results[0].ok is True
        assert res.tool_results[0].output == {"echoed": "hello", "extra": {}}
        assert res.usage.prompt_tokens == 250
        assert res.usage.completion_tokens == 50
        assert res.usage.total_tokens == 300
        # Turn 2 prompt must include observation from Turn 1
        assert "Observation:" in llm.prompts[1]
        assert "hello" in llm.prompts[1]

    @pytest.mark.asyncio
    async def test_stops_immediately_on_pending_approval(self) -> None:
        ToolRegistry.reset()
        register_default_tools()
        ApprovalManagerRegistry.register_defaults()
        executor = ToolExecutor(
            ToolScopeEnforcer(),
            RuleBasedRiskClassifier(),
            ApprovalManagerRegistry.get("pending"),
        )

        llm = ScriptedSequenceLLM(
            [
                LLMResponse(
                    parsed={
                        "thought": "Need to wipe target.",
                        "action": "destructive_wipe",
                        "action_input": {"target": "cache"},
                    },
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=15, estimated=False),
                ),
                LLMResponse(
                    parsed={"final_answer": "Should never reach turn 2"},
                ),
            ]
        )
        runtime = ReActRuntime(llm_provider=llm, max_turns=5)
        decision = RouteDecision(
            persona="ops",
            tool_scope=["destructive_wipe"],
            autonomy="supervised",
            confidence=0.9,
            reasoning="Destructive action",
        )
        res = await runtime.execute(
            envelope=_make_envelope("Wipe cache"),
            decision=decision,
            persona=_make_persona(),
            tool_executor=executor,
            context=_make_context(),
        )
        assert res.pending_approval is not None
        assert res.pending_approval.action.tool_name == "destructive_wipe"
        assert len(res.tool_results) == 1
        assert res.tool_results[0].pending is True
        assert len(llm.prompts) == 1

    @pytest.mark.asyncio
    async def test_enforces_token_budget_and_max_turns(self) -> None:
        llm = ScriptedSequenceLLM(
            [
                LLMResponse(
                    parsed={
                        "thought": "Step 1",
                        "action": "echo",
                        "action_input": {"message": "1"},
                    },
                    usage=TokenUsage(prompt_tokens=120, completion_tokens=20, estimated=False),
                ),
                LLMResponse(
                    parsed={
                        "thought": "Step 2",
                        "action": "echo",
                        "action_input": {"message": "2"},
                    },
                    usage=TokenUsage(prompt_tokens=120, completion_tokens=20, estimated=False),
                ),
            ]
        )
        runtime = ReActRuntime(llm_provider=llm, max_turns=5)
        decision = RouteDecision(
            persona="coder",
            tool_scope=["echo"],
            autonomy="semi",
            confidence=0.9,
            reasoning="Budget test",
        )
        res = await runtime.execute(
            envelope=_make_envelope(),
            decision=decision,
            persona=_make_persona(),
            context=_make_context(budget=100),
        )
        # Budget 100 exceeded after turn 1 (140 tokens), so turn 2 is not called
        assert len(llm.prompts) == 1
        assert res.usage.total_tokens == 140

    def test_registered_in_runtime_registry(self) -> None:
        from personas_runtime.base import LLMProviderRegistry

        RuntimeRegistry.reset()
        LLMProviderRegistry.register_defaults()
        RuntimeRegistry.register_defaults()
        rt = RuntimeRegistry.get("react")
        assert isinstance(rt, ReActRuntime)
        RuntimeRegistry.reset()

    @pytest.mark.asyncio
    async def test_mock_llm_fallback_and_streaming(self) -> None:
        from personas_runtime.mock_llm import MockLLMProvider

        runtime = ReActRuntime(llm_provider=MockLLMProvider(canned_response="Hello from MockLLM"))
        decision = RouteDecision(
            persona="coder",
            tool_scope=["echo"],
            autonomy="semi",
            confidence=0.9,
            reasoning="Streaming & mock fallback test",
        )
        chunks: List[str] = []
        async for chunk in runtime.stream(
            envelope=_make_envelope("Explain ReAct"),
            decision=decision,
            persona=_make_persona(),
            context=_make_context(),
        ):
            chunks.append(chunk)

        assert len(chunks) == 3
        assert "".join(chunks) == "Hello from MockLLM"

    def test_persona_configs_have_comprehensive_system_prompts(self) -> None:
        from personas_registry.registry import PersonaRegistry

        registry = PersonaRegistry("config/personas")
        for persona_id in ("coder", "ops", "researcher", "writer"):
            persona = registry.get(persona_id)
            assert persona is not None, f"Missing persona '{persona_id}'"
            assert len(persona.system_prompt.strip()) > 80
            assert "Thought -> Action -> Observation" in persona.system_prompt
