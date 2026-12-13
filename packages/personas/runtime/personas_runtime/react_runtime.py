"""Multi-turn ReAct tool-calling AgentRuntime implementation (Issue #19).

Owner: C2
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from contracts.models import (
    ActionRequest,
    ApprovalRequest,
    ContextBundle,
    LLMResponse,
    Persona,
    RequestEnvelope,
    RouteDecision,
    RuntimeResult,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from pydantic import BaseModel, Field

from personas_runtime.base import LLMProvider, LLMProviderRegistry

logger = logging.getLogger(__name__)


class _ReActStep(BaseModel):
    """Structured reasoning step returned by the LLM in each ReAct turn."""

    thought: str = Field(default="", description="Reasoning trace for this step.")
    action: Optional[str] = Field(
        default=None,
        description="Name of the tool to invoke, or null when ready to answer.",
    )
    action_input: Dict[str, Any] = Field(
        default_factory=dict,
        description="JSON arguments object for the selected tool.",
    )
    final_answer: Optional[str] = Field(
        default=None,
        description="Final user-facing answer when no further tool calls are needed.",
    )


def _accumulate_usage(acc: TokenUsage, step_usage: Optional[TokenUsage]) -> TokenUsage:
    if step_usage is None:
        return acc
    prompt = acc.prompt_tokens + step_usage.prompt_tokens
    completion = acc.completion_tokens + step_usage.completion_tokens
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        estimated=acc.estimated and step_usage.estimated,
    )


def _parse_step(raw: Any) -> _ReActStep:
    payload = raw
    if isinstance(raw, LLMResponse):
        payload = raw.parsed if raw.parsed is not None else raw.payload
    if isinstance(payload, _ReActStep):
        return payload
    if isinstance(payload, dict):
        if "final_answer" not in payload and "action" not in payload and "result" in payload:
            # Handle generic MockLLMProvider fallback dict gracefully
            return _ReActStep(thought="Fallback", final_answer=str(payload["result"]))
        return _ReActStep(**payload)
    if isinstance(payload, str):
        text = payload.strip()
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return _ReActStep(**data)
        except json.JSONDecodeError:
            pass
        return _ReActStep(thought="Direct text response", final_answer=text)
    raise ValueError(f"ReActRuntime: unexpected LLM structured output type: {type(raw)}")


class ReActRuntime:
    """Multi-turn ReAct (Reason + Act) AgentRuntime implementing ``AgentRuntime``."""

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        max_turns: int = 5,
        temperature: float = 0.0,
    ) -> None:
        self._llm: LLMProvider = llm_provider or LLMProviderRegistry.get("default")
        self._max_turns = max(1, max_turns)
        self._temperature = temperature

    async def execute(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        persona: Persona,
        session_history: Optional[List[Dict[str, Any]]] = None,
        tool_executor: Optional[Any] = None,
        context: Optional[ContextBundle] = None,
        **kwargs: Any,
    ) -> RuntimeResult:
        """Run up to ``max_turns`` ReAct steps and return ``RuntimeResult``."""
        system_prompt = context.persona_prompt if context is not None else persona.system_prompt
        history = context.history if context is not None else (session_history or [])
        memory = context.memory if context is not None else []
        tool_specs = context.tool_specs if context is not None else []
        token_budget = context.token_budget if context is not None else 4096

        tool_results: List[ToolResult] = []
        scratchpad: List[str] = []
        total_usage = TokenUsage(
            prompt_tokens=0, completion_tokens=0, total_tokens=0, estimated=True
        )

        for turn in range(1, self._max_turns + 1):
            if total_usage.total_tokens >= token_budget:
                logger.info(
                    "ReActRuntime: stopping before turn %d (token usage %d >= budget %d)",
                    turn,
                    total_usage.total_tokens,
                    token_budget,
                )
                break

            prompt = self._build_turn_prompt(
                envelope=envelope,
                history=history,
                memory=memory,
                tool_specs=tool_specs,
                scratchpad=scratchpad,
                turn=turn,
            )

            try:
                raw_resp = await self._llm.structured(
                    prompt=prompt,
                    schema=_ReActStep,
                    system=system_prompt,
                    temperature=self._temperature,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("ReActRuntime: LLM call failed on turn %d: %s", turn, exc)
                return RuntimeResult(
                    reply_text=f"Runtime failed during reasoning step {turn}: {exc}",
                    tool_results=tool_results,
                    pending_approval=None,
                    error=str(exc),
                    usage=total_usage,
                )

            if isinstance(raw_resp, LLMResponse):
                total_usage = _accumulate_usage(total_usage, raw_resp.usage)

            try:
                step = _parse_step(raw_resp)
            except Exception as exc:  # noqa: BLE001
                logger.warning("ReActRuntime: failed to parse step on turn %d: %s", turn, exc)
                return RuntimeResult(
                    reply_text=f"Unable to parse agent reasoning step: {exc}",
                    tool_results=tool_results,
                    pending_approval=None,
                    error=str(exc),
                    usage=total_usage,
                )

            if step.final_answer is not None and not step.action:
                return RuntimeResult(
                    reply_text=step.final_answer,
                    tool_results=tool_results,
                    pending_approval=None,
                    error=None,
                    usage=total_usage,
                )

            if not step.action:
                # Fallback to text completion when structured() returns no action or final_answer
                try:
                    comp_resp = await self._llm.complete(
                        prompt=prompt,
                        system=system_prompt,
                        temperature=self._temperature,
                    )
                    total_usage = _accumulate_usage(total_usage, comp_resp.usage)
                    return RuntimeResult(
                        reply_text=comp_resp.text or "",
                        tool_results=tool_results,
                        pending_approval=None,
                        error=None,
                        usage=total_usage,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("ReActRuntime: completion fallback failed: %s", exc)
                    break

            if tool_executor is None:
                scratchpad.append(
                    f"Turn {turn} Thought: {step.thought}\n"
                    f"Action: {step.action}({json.dumps(step.action_input)})\n"
                    f"Observation: No tool_executor configured."
                )
                continue

            call_id = f"react-{envelope.message_id}-{turn}"
            tool_call = ToolCall(
                call_id=call_id,
                tool_name=step.action,
                arguments=step.action_input,
            )
            result: ToolResult = await tool_executor.execute(
                tool_call=tool_call,
                decision=decision,
                caller_persona=persona.id,
            )
            tool_results.append(result)

            if result.pending:
                req_id = f"appr-{tool_call.call_id}"
                pending_approval: Optional[ApprovalRequest] = None
                app_mgr = getattr(tool_executor, "approval_manager", None)
                if app_mgr and hasattr(app_mgr, "get_pending"):
                    pending_approval = await app_mgr.get_pending(req_id)
                if pending_approval is None:
                    pending_approval = ApprovalRequest(
                        request_id=req_id,
                        action=ActionRequest(
                            call_id=tool_call.call_id,
                            tool_name=step.action,
                            arguments=step.action_input,
                            caller_persona=persona.id,
                        ),
                        reason=result.error or f"Action '{step.action}' requires human approval.",
                    )
                return RuntimeResult(
                    reply_text=(
                        f"Action '{step.action}' is paused awaiting approval "
                        f"(request_id={pending_approval.request_id})."
                    ),
                    tool_results=tool_results,
                    pending_approval=pending_approval,
                    error=None,
                    usage=total_usage,
                )

            obs = (
                json.dumps(result.output)
                if result.ok
                else f"Tool '{result.tool_name}' error: {result.error}"
            )
            scratchpad.append(
                f"Turn {turn} Thought: {step.thought}\n"
                f"Action: {step.action}({json.dumps(step.action_input)})\n"
                f"Observation: {obs}"
            )

        # Max turns or token budget reached without explicit final_answer
        summary_obs = scratchpad[-1] if scratchpad else "No steps completed."
        return RuntimeResult(
            reply_text=f"Completed {len(tool_results)} tool step(s). Latest state:\n{summary_obs}",
            tool_results=tool_results,
            pending_approval=None,
            error=None,
            usage=total_usage,
        )

    async def stream(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        persona: Persona,
        session_history: Optional[List[Dict[str, Any]]] = None,
        tool_executor: Optional[Any] = None,
        context: Optional[ContextBundle] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Execute ReAct loop and stream the final reply in word chunks."""
        res = await self.execute(
            envelope=envelope,
            decision=decision,
            persona=persona,
            session_history=session_history,
            tool_executor=tool_executor,
            context=context,
            **kwargs,
        )
        words = res.reply_text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

    def _build_turn_prompt(
        self,
        envelope: RequestEnvelope,
        history: List[Dict[str, Any]],
        memory: List[Any],
        tool_specs: List[Any],
        scratchpad: List[str],
        turn: int,
    ) -> str:
        parts: List[str] = [f"=== ReAct Turn {turn}/{self._max_turns} ==="]
        if tool_specs:
            parts.append("Available tools:")
            for spec in tool_specs:
                parts.append(f"- {spec.name}: {spec.description}")
        if memory:
            parts.append("Relevant memories:")
            for node in memory:
                parts.append(f"- [{node.surface}/{node.persona}] {node.summary}")
        if history:
            parts.append("Recent conversation history:")
            for item in history[-5:]:
                parts.append(f"- {item}")
        if scratchpad:
            parts.append("Previous reasoning steps:\n" + "\n\n".join(scratchpad))
        parts.append(f"User request: {envelope.raw_text}")
        parts.append(
            "Respond with JSON matching {thought, action, action_input, final_answer}. "
            "Set action=null and provide final_answer when finished."
        )
        return "\n".join(parts)
