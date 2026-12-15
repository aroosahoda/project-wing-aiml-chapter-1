"""Comprehensive tests for ProductionContextBuilder (Issue #23)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest
from contracts.models import (
    MemoryNode,
    Persona,
    PolicyEvaluation,
    RequestEnvelope,
    RouteDecision,
    SessionState,
    SurfaceContext,
)
from personas_context_builder import (
    CharRatioTokenCounter,
    ContextBuilderRegistry,
    PassthroughContextBuilder,
    ProductionContextBuilder,
)


def _make_persona(prompt: str = "You are a helpful specialist.") -> Persona:
    return Persona(
        id="coder",
        name="Coder",
        description="Software engineer",
        system_prompt=prompt,
        allowed_tools=["echo", "doc_lookup"],
        default_autonomy="semi",
    )


def _make_envelope(text: str = "Help me refactor auth middleware") -> RequestEnvelope:
    return RequestEnvelope(
        message_id="msg-1",
        session_id="sess-1",
        user_id="user-1",
        raw_text=text,
        surface_context=SurfaceContext(
            surface_type="cli",
            client_id="cli-1",
            is_interactive=True,
            supports_markdown=True,
        ),
    )


def _make_decision(tools: List[str] | None = None) -> RouteDecision:
    return RouteDecision(
        persona="coder",
        tool_scope=tools if tools is not None else ["echo"],
        autonomy="semi",
        confidence=0.95,
        reasoning="Test routing",
    )


def _make_policy(budget: int = 1024) -> PolicyEvaluation:
    return PolicyEvaluation(
        default_autonomy="semi",
        urgency="normal",
        is_urgent=False,
        max_tokens_budget=budget,
    )


class TestHistoryTrimming:
    @pytest.mark.asyncio
    async def test_trims_oldest_turns_and_preserves_order(self) -> None:
        builder = ProductionContextBuilder()
        history: List[Dict[str, Any]] = [
            {"user_text": f"Turn {i} " + ("x" * 120), "reply_text": "ok"} for i in range(10)
        ]
        session = SessionState(session_id="sess-1", history=history)

        bundle = await builder.build(
            envelope=_make_envelope("hi"),
            decision=_make_decision(),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=180),
            session_state=session,
            memory=[],
        )
        assert bundle.estimated_tokens <= bundle.token_budget
        assert len(bundle.history) < 10
        assert len(bundle.history) >= 1
        assert bundle.dropped_items > 0
        # Newest turn must be preserved at the end
        assert bundle.history[-1]["user_text"].startswith("Turn 9")

    @pytest.mark.asyncio
    async def test_drops_incomplete_tool_call_pairs_and_keeps_complete_pairs(self) -> None:
        builder = ProductionContextBuilder()
        history: List[Dict[str, Any]] = [
            {"role": "tool", "tool_call_id": "orphan-res", "content": "stale result"},
            {"role": "assistant", "tool_calls": [{"id": "c1"}], "content": "calling tool"},
            {"role": "tool", "tool_call_id": "c1", "content": "tool output"},
            {"role": "assistant", "tool_calls": [{"id": "dangling"}], "content": "no result"},
            {"user_text": "latest question", "reply_text": "latest answer"},
        ]
        session = SessionState(session_id="sess-1", history=history)

        bundle = await builder.build(
            envelope=_make_envelope("continue"),
            decision=_make_decision(),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=2048),
            session_state=session,
            memory=[],
        )
        # Orphaned tool result + dangling tool call = 2 dropped
        assert bundle.dropped_items == 2
        assert len(bundle.history) == 3
        assert bundle.history[0]["role"] == "assistant"
        assert bundle.history[1]["role"] == "tool"
        assert bundle.history[2]["user_text"] == "latest question"

    @pytest.mark.asyncio
    async def test_oversized_single_message_is_truncated_safely(self) -> None:
        builder = ProductionContextBuilder()
        huge_turn = {"user_text": "A" * 2000, "reply_text": "ok"}
        session = SessionState(session_id="sess-1", history=[huge_turn])

        bundle = await builder.build(
            envelope=_make_envelope("hi"),
            decision=_make_decision(),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=120),
            session_state=session,
            memory=[],
        )
        assert bundle.estimated_tokens <= bundle.token_budget
        assert len(bundle.history) == 1
        assert bundle.history[0]["user_text"].endswith("...")
        assert any("Truncated oversized" in n for n in bundle.notes)


class TestMemoryRanking:
    @pytest.mark.asyncio
    async def test_ranks_by_embedding_similarity_when_available(self) -> None:
        builder = ProductionContextBuilder()
        now = datetime.now(timezone.utc)
        mem_low = MemoryNode(
            node_id="m-low",
            user_id="user-1",
            surface="cli",
            persona="coder",
            summary="Unrelated gardening notes " + ("x" * 160),
            embedding=[0.0, 1.0],
            timestamp=now,
        )
        mem_high = MemoryNode(
            node_id="m-high",
            user_id="user-1",
            surface="cli",
            persona="coder",
            summary="Auth middleware uses JWT tokens " + ("y" * 160),
            embedding=[1.0, 0.0],
            timestamp=now - timedelta(days=3),
        )
        # Budget large enough for 1 memory node (~50 tokens in 35% of remaining)
        bundle = await builder.build(
            envelope=_make_envelope("auth middleware"),
            decision=_make_decision(),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=200),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[mem_low, mem_high],
            query_embedding=[1.0, 0.0],
        )
        assert len(bundle.memory) == 1
        assert bundle.memory[0].node_id == "m-high"
        assert bundle.dropped_items >= 1

    @pytest.mark.asyncio
    async def test_deterministic_lexical_and_recency_fallback_without_embeddings(self) -> None:
        builder = ProductionContextBuilder()
        now = datetime.now(timezone.utc)
        old_unrelated = MemoryNode(
            node_id="m-old",
            user_id="user-1",
            surface="cli",
            persona="coder",
            summary="Old unrelated item",
            timestamp=now - timedelta(days=30),
        )
        recent_relevant = MemoryNode(
            node_id="m-rel",
            user_id="user-1",
            surface="cli",
            persona="coder",
            summary="Refactor auth middleware to async",
            timestamp=now - timedelta(minutes=5),
            metadata={"importance": 0.9},
        )
        bundle = await builder.build(
            envelope=_make_envelope("refactor auth"),
            decision=_make_decision(),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=1024),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[old_unrelated, recent_relevant],
        )
        assert [m.node_id for m in bundle.memory] == ["m-rel", "m-old"]

    @pytest.mark.asyncio
    async def test_privacy_and_surface_isolation_excludes_restricted_memories(self) -> None:
        builder = ProductionContextBuilder()
        private_other = MemoryNode(
            node_id="m-priv",
            user_id="other-user",
            surface="cli",
            persona="coder",
            summary="Secret note",
            metadata={"private": True},
        )
        slack_only = MemoryNode(
            node_id="m-slack",
            user_id="user-1",
            surface="slack",
            persona="coder",
            summary="Slack-only context",
            metadata={"surface_only": True},
        )
        allowed = MemoryNode(
            node_id="m-ok",
            user_id="user-1",
            surface="cli",
            persona="coder",
            summary="Allowed context",
        )
        bundle = await builder.build(
            envelope=_make_envelope("help"),
            decision=_make_decision(),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=1024),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[private_other, slack_only, allowed],
        )
        assert [m.node_id for m in bundle.memory] == ["m-ok"]
        assert bundle.dropped_items == 2
        assert any("privacy/surface policy" in n for n in bundle.notes)


class TestRepoContextBuilder:
    @pytest.mark.asyncio
    async def test_reads_permitted_repo_paths_and_blocks_secrets_and_traversal(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "guide.md").write_text("Architecture overview.", encoding="utf-8")
        (tmp_path / ".env").write_text("SECRET_KEY=supersecret", encoding="utf-8")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "config").write_text("[core]", encoding="utf-8")

        builder = ProductionContextBuilder(
            repo_root=tmp_path,
            allowed_repo_paths=("docs",),
        )
        bundle = await builder.build(
            envelope=_make_envelope("Explain architecture"),
            decision=_make_decision(tools=["doc_lookup"]),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=2048),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[],
            repo_paths=[
                "docs/guide.md",
                ".env",
                "../outside.txt",
                ".git/config",
                "docs/missing.md",
            ],
        )
        assert "Architecture overview." in bundle.persona_prompt
        assert "SECRET_KEY" not in bundle.persona_prompt
        assert any("Blocked restricted" in n for n in bundle.notes)
        assert any("not found" in n for n in bundle.notes)

    @pytest.mark.asyncio
    async def test_handles_missing_repo_root_and_permission_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing_builder = ProductionContextBuilder(repo_root=tmp_path / "does-not-exist")
        bundle_missing = await missing_builder.build(
            envelope=_make_envelope("hi"),
            decision=_make_decision(tools=["doc_lookup"]),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=1024),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[],
            repo_paths=["docs/a.md"],
        )
        assert any("Repository root not found" in n for n in bundle_missing.notes)

        (tmp_path / "docs").mkdir()
        target = tmp_path / "docs" / "locked.md"
        target.write_text("locked", encoding="utf-8")

        def raise_perm(*args: Any, **kwargs: Any) -> str:
            raise PermissionError("Access denied")

        monkeypatch.setattr(Path, "read_text", raise_perm)
        perm_builder = ProductionContextBuilder(repo_root=tmp_path, allowed_repo_paths=("docs",))
        bundle_perm = await perm_builder.build(
            envelope=_make_envelope("hi"),
            decision=_make_decision(tools=["doc_lookup"]),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=1024),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[],
            repo_paths=["docs/locked.md"],
        )
        assert any("Failed to read" in n for n in bundle_perm.notes)


class TestContextBuilderRegistryAndCompatibility:
    def setup_method(self) -> None:
        ContextBuilderRegistry.reset()

    def test_registry_registers_production_and_preserves_passthrough(self) -> None:
        ContextBuilderRegistry.register_defaults()
        assert isinstance(ContextBuilderRegistry.get("passthrough"), PassthroughContextBuilder)
        assert isinstance(ContextBuilderRegistry.get("default"), PassthroughContextBuilder)
        assert isinstance(ContextBuilderRegistry.get("production"), ProductionContextBuilder)
        assert isinstance(ContextBuilderRegistry.get("budgeted"), ProductionContextBuilder)

    def test_char_ratio_token_counter(self) -> None:
        counter = CharRatioTokenCounter()
        assert counter.count("") == 0
        assert counter.count("hi") == 1
        assert counter.count("a" * 40) == 10

    @pytest.mark.asyncio
    async def test_wildcard_tool_scope_resolves_specs(self) -> None:
        from contracts.models import ToolSpec

        specs = [
            ToolSpec(name="echo", description="Echo", required_scopes=["basic"]),
            ToolSpec(name="github_pr", description="Open PR", required_scopes=["git:write"]),
            ToolSpec(name="doc_lookup", description="Lookup docs", required_scopes=["docs:read"]),
        ]
        builder = ProductionContextBuilder()

        bundle_all = await builder.build(
            envelope=_make_envelope("hi"),
            decision=_make_decision(tools=["*"]),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=1024),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[],
            tool_specs=specs,
        )
        assert [s.name for s in bundle_all.tool_specs] == ["echo", "github_pr", "doc_lookup"]

        bundle_git = await builder.build(
            envelope=_make_envelope("hi"),
            decision=_make_decision(tools=["git:*"]),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=1024),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[],
            tool_specs=specs,
        )
        assert [s.name for s in bundle_git.tool_specs] == ["github_pr"]

    @pytest.mark.asyncio
    async def test_doc_lookup_uses_path_or_url_in_context_header(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_doc_lookup(**kwargs: Any) -> Dict[str, Any]:
            return {
                "results": [
                    {
                        "path_or_url": "docs/decisions/ADR-012.md",
                        "snippet": "ContextBundle tracks token budget.",
                    }
                ]
            }

        monkeypatch.setattr("personas_tools_impl.echo_tool.doc_lookup_handler", fake_doc_lookup)
        builder = ProductionContextBuilder()
        bundle = await builder.build(
            envelope=_make_envelope("Tell me about ADR-012"),
            decision=_make_decision(tools=["doc_lookup"]),
            persona=_make_persona("Sys"),
            policy=_make_policy(budget=2048),
            session_state=SessionState(session_id="s1", history=[]),
            memory=[],
        )
        assert "--- docs/decisions/ADR-012.md ---" in bundle.persona_prompt
        assert "ContextBundle tracks token budget." in bundle.persona_prompt

    def teardown_method(self) -> None:
        ContextBuilderRegistry.reset()
