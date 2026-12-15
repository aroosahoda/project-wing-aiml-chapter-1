"""Production ContextBuilder with history trimming, memory ranking, and repo context.

Issue: #23 – [C2/E3-Ext] History Trimming, Memory Relevance Ranking & Repo Context Builder
Owner IDs: C2 (Runtime Owner) + E3 (Memory Owner)
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from contracts.models import (
    ContextBundle,
    MemoryNode,
    Persona,
    PolicyEvaluation,
    RequestEnvelope,
    RouteDecision,
    SessionState,
    ToolSpec,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token counting abstraction
# ---------------------------------------------------------------------------


class TokenCounter(Protocol):
    """Minimal token counting interface for context budgeting."""

    def count(self, text: str) -> int:
        """Estimate token count for *text*."""
        ...


class CharRatioTokenCounter:
    """Heuristic token counter (~4 characters per token).

    Limitation: approximates BPE/SentencePiece tokenization using character
    length; actual vendor token counts may vary by +/-20% depending on language
    and punctuation density.
    """

    def __init__(self, chars_per_token: int = 4) -> None:
        self._chars_per_token = max(1, chars_per_token)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // self._chars_per_token)


# ---------------------------------------------------------------------------
# Helpers: tool-call pairing, similarity, and safe repo paths
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9_]+")

_FORBIDDEN_PATH_PARTS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
    }
)
_FORBIDDEN_FILE_NAMES: frozenset[str] = frozenset(
    {".env", "id_rsa", "id_ed25519", "credentials.json", "secrets.yaml"}
)
_FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".env"})


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return cosine similarity in [-1.0, 1.0], or 0.0 for mismatched/zero vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _lexical_overlap(query: str, text: str) -> float:
    """Compute normalized token overlap between *query* and *text* in [0.0, 1.0]."""
    q_tokens = set(_WORD_RE.findall(query.lower()))
    if not q_tokens:
        return 0.0
    t_tokens = set(_WORD_RE.findall(text.lower()))
    if not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def _is_tool_call_turn(turn: Dict[str, Any]) -> bool:
    return bool(
        turn.get("tool_calls")
        or turn.get("type") == "tool_call"
        or (turn.get("role") == "assistant" and "tool_call_id" in turn)
    )


def _is_tool_result_turn(turn: Dict[str, Any]) -> bool:
    return bool(
        turn.get("role") == "tool"
        or turn.get("type") == "tool_result"
        or ("tool_call_id" in turn and turn.get("role") != "assistant")
    )


def _group_atomic_history_blocks(
    history: List[Dict[str, Any]],
) -> Tuple[List[List[Dict[str, Any]]], int]:
    """Group tool-call/tool-result turns into atomic blocks and drop orphans.

    Returns ``(blocks, dropped_orphan_count)`` preserving chronological order.
    """
    blocks: List[List[Dict[str, Any]]] = []
    dropped_orphans = 0
    i = 0
    n = len(history)

    while i < n:
        turn = history[i]
        if _is_tool_result_turn(turn):
            # Orphaned tool result with no preceding tool call — drop safely.
            dropped_orphans += 1
            i += 1
            continue

        if _is_tool_call_turn(turn):
            # Must be followed by at least one tool result turn to form a valid pair.
            j = i + 1
            while j < n and _is_tool_result_turn(history[j]):
                j += 1
            if j == i + 1:
                # Incomplete tool call without a matching result — drop safely.
                dropped_orphans += 1
                i += 1
            else:
                blocks.append(history[i:j])
                i = j
            continue

        blocks.append([turn])
        i += 1

    return blocks, dropped_orphans


def _is_safe_repo_path(candidate: Path, repo_root: Path, allowed_prefixes: Sequence[str]) -> bool:
    """Return True iff *candidate* resolves inside *repo_root* and an allowed prefix without secrets."""
    try:
        resolved_root = repo_root.resolve()
        resolved = candidate.resolve()
    except OSError:
        return False

    try:
        rel = resolved.relative_to(resolved_root)
    except ValueError:
        return False

    parts = rel.parts
    if not parts:
        return False
    if any(p in _FORBIDDEN_PATH_PARTS for p in parts):
        return False
    name_lower = resolved.name.lower()
    if name_lower in _FORBIDDEN_FILE_NAMES or name_lower.startswith(".env"):
        return False
    if resolved.suffix.lower() in _FORBIDDEN_SUFFIXES:
        return False

    if allowed_prefixes:
        rel_posix = rel.as_posix()
        if not any(
            rel_posix == prefix.rstrip("/") or rel_posix.startswith(prefix.rstrip("/") + "/")
            for prefix in allowed_prefixes
        ):
            return False

    return True


# ---------------------------------------------------------------------------
# ProductionContextBuilder
# ---------------------------------------------------------------------------


class ProductionContextBuilder:
    """Budget-aware ContextBuilder with history trimming, memory ranking, and safe repo context.

    Owner IDs: C2 + E3
    """

    def __init__(
        self,
        tool_registry: Optional[Any] = None,
        token_counter: Optional[TokenCounter] = None,
        repo_root: Optional[Path | str] = None,
        allowed_repo_paths: Optional[Sequence[str]] = None,
        max_repo_budget_ratio: float = 0.25,
    ) -> None:
        self.tool_registry = tool_registry
        self._counter: TokenCounter = token_counter or CharRatioTokenCounter()
        self._repo_root: Path = Path(repo_root) if repo_root is not None else Path.cwd()
        self._allowed_repo_paths: Tuple[str, ...] = tuple(
            allowed_repo_paths
            if allowed_repo_paths is not None
            else ("docs", "README.md", "packages", "apps")
        )
        self._max_repo_budget_ratio = max(0.0, min(0.5, max_repo_budget_ratio))

    async def build(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        persona: Persona,
        policy: PolicyEvaluation,
        session_state: SessionState,
        memory: List[MemoryNode],
        **kwargs: Any,
    ) -> ContextBundle:
        """Assemble a token-budgeted ``ContextBundle`` for agent execution."""
        notes: List[str] = []
        dropped_items = 0
        budget = max(1, policy.max_tokens_budget)

        # 1. Resolve permitted ToolSpecs strictly from decision.tool_scope
        tool_specs = self._resolve_tool_specs(decision, kwargs)

        # 2. Reserve tokens for mandatory system prompt, user message, and tool specs
        base_tokens = (
            self._counter.count(persona.system_prompt)
            + self._counter.count(envelope.raw_text)
            + sum(
                self._counter.count(s.name) + self._counter.count(s.description) for s in tool_specs
            )
        )
        remaining_budget = max(0, budget - base_tokens)

        # 3. Allocate sub-budgets: repo context (optional), memory, and history
        repo_budget = int(remaining_budget * self._max_repo_budget_ratio)
        repo_context_str, repo_tokens = self._build_repo_context(
            envelope=envelope,
            decision=decision,
            repo_budget=repo_budget,
            notes=notes,
            kwargs=kwargs,
        )
        remaining_budget = max(0, remaining_budget - repo_tokens)

        # Give up to 35% of remaining budget to ranked memory, rest to recent history
        memory_budget = int(remaining_budget * 0.35)
        selected_memory, mem_tokens, mem_dropped = self._rank_and_select_memory(
            envelope=envelope,
            memory=memory,
            memory_budget=memory_budget,
            query_embedding=kwargs.get("query_embedding"),
            notes=notes,
        )
        dropped_items += mem_dropped
        history_budget = max(0, remaining_budget - mem_tokens)

        # 4. Trim history from newest to oldest while keeping tool-call pairs intact
        selected_history, hist_tokens, hist_dropped = self._trim_history(
            history=session_state.history,
            history_budget=history_budget,
            notes=notes,
        )
        dropped_items += hist_dropped

        persona_prompt = persona.system_prompt
        if repo_context_str:
            persona_prompt = f"{persona.system_prompt}\n\n[Repository Context]\n{repo_context_str}"

        estimated_tokens = base_tokens + repo_tokens + mem_tokens + hist_tokens

        return ContextBundle(
            persona_prompt=persona_prompt,
            history=selected_history,
            memory=selected_memory,
            tool_specs=tool_specs,
            token_budget=budget,
            estimated_tokens=estimated_tokens,
            dropped_items=dropped_items,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_tool_specs(
        self, decision: RouteDecision, kwargs: Dict[str, Any]
    ) -> List[ToolSpec]:
        if not decision.tool_scope:
            return []

        enforcer: Optional[Any] = None
        try:
            from personas_tools_core.enforcer import ToolScopeEnforcer

            enforcer = ToolScopeEnforcer()
        except ImportError:
            enforcer = None

        def _spec_allowed(spec: ToolSpec) -> bool:
            if enforcer is not None:
                if enforcer.is_allowed(spec.name, decision.tool_scope):
                    return True
                return any(
                    enforcer.is_allowed(req, decision.tool_scope) for req in spec.required_scopes
                )
            allowed = {name.lower() for name in decision.tool_scope}
            return "*" in allowed or spec.name.lower() in allowed

        candidate_specs: Optional[List[ToolSpec]] = kwargs.get("tool_specs") or kwargs.get(
            "available_tools"
        )
        if candidate_specs is not None:
            return [spec for spec in candidate_specs if _spec_allowed(spec)]

        registry = self.tool_registry
        if registry is None:
            try:
                from personas_tools_core.registry import ToolRegistry

                registry = ToolRegistry
            except ImportError:
                registry = None

        if registry is None:
            return []

        if hasattr(registry, "list_specs"):
            return [spec for spec in registry.list_specs() if _spec_allowed(spec)]

        specs: List[ToolSpec] = []
        for name in decision.tool_scope:
            spec = registry.get_spec(name)
            if spec is not None:
                specs.append(spec)
        return specs

    def _trim_history(
        self,
        history: List[Dict[str, Any]],
        history_budget: int,
        notes: List[str],
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        if not history:
            return [], 0, 0

        blocks, orphan_drops = _group_atomic_history_blocks(history)
        if orphan_drops:
            notes.append(f"Dropped {orphan_drops} incomplete tool-call/tool-result turn(s).")

        selected_blocks: List[List[Dict[str, Any]]] = []
        used_tokens = 0
        dropped = orphan_drops

        for block in reversed(blocks):
            block_tokens = sum(self._counter.count(str(t)) for t in block)
            if used_tokens + block_tokens <= history_budget:
                selected_blocks.append(block)
                used_tokens += block_tokens
            elif len(block) == 1 and not selected_blocks and history_budget >= 16:
                # Safely truncate an oversized single message if nothing else fits yet.
                truncated = self._truncate_turn(block[0], history_budget)
                if truncated is not None:
                    t_tokens = self._counter.count(str(truncated))
                    selected_blocks.append([truncated])
                    used_tokens += t_tokens
                    notes.append("Truncated oversized history turn to fit token budget.")
                else:
                    dropped += 1
            else:
                dropped += len(block)

        selected_blocks.reverse()
        flattened = [turn for block in selected_blocks for turn in block]
        if dropped > orphan_drops:
            notes.append(
                f"Trimmed {dropped - orphan_drops} older history turn(s) to fit budget ({history_budget} tokens)."
            )
        return flattened, used_tokens, dropped

    def _truncate_turn(self, turn: Dict[str, Any], token_budget: int) -> Optional[Dict[str, Any]]:
        max_chars = token_budget * 4
        if max_chars < 40:
            return None
        copied = dict(turn)
        for key in ("user_text", "reply_text", "content", "text"):
            val = copied.get(key)
            if isinstance(val, str) and len(val) > max_chars // 2:
                copied[key] = val[: max(16, max_chars // 2 - 3)] + "..."
        if self._counter.count(str(copied)) <= token_budget:
            return copied
        return None

    def _rank_and_select_memory(
        self,
        envelope: RequestEnvelope,
        memory: List[MemoryNode],
        memory_budget: int,
        query_embedding: Optional[Sequence[float]],
        notes: List[str],
    ) -> Tuple[List[MemoryNode], int, int]:
        if not memory:
            return [], 0, 0

        now = datetime.now(timezone.utc)
        scored: List[Tuple[float, MemoryNode]] = []
        excluded = 0

        for node in memory:
            meta = node.metadata or {}
            # Respect privacy / surface-isolation policies
            if meta.get("private") is True and node.user_id != envelope.user_id:
                excluded += 1
                continue
            if (
                meta.get("surface_only") is True
                and node.surface != envelope.surface_context.surface_type
            ):
                excluded += 1
                continue

            lexical = _lexical_overlap(
                envelope.raw_text,
                f"{node.summary} {node.project_tag or ''}",
            )

            ts = node.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_hours = max(0.0, (now - ts).total_seconds() / 3600.0)
            recency = 1.0 / (1.0 + age_hours / 24.0)

            importance = float(meta.get("importance", meta.get("confidence", 0.5)))
            importance = max(0.0, min(1.0, importance))

            if query_embedding is not None and node.embedding is not None:
                sim = max(0.0, _cosine_similarity(query_embedding, node.embedding))
                score = 0.50 * sim + 0.25 * lexical + 0.15 * recency + 0.10 * importance
            else:
                score = 0.55 * lexical + 0.30 * recency + 0.15 * importance

            scored.append((score, node))

        if excluded:
            notes.append(f"Excluded {excluded} memory node(s) due to privacy/surface policy.")

        scored.sort(key=lambda item: item[0], reverse=True)

        selected: List[MemoryNode] = []
        used_tokens = 0
        dropped = excluded

        for _, node in scored:
            node_tokens = self._counter.count(node.summary)
            if used_tokens + node_tokens <= memory_budget:
                selected.append(node)
                used_tokens += node_tokens
            else:
                dropped += 1

        if dropped > excluded:
            notes.append(f"Dropped {dropped - excluded} lower-ranked memory node(s) due to budget.")
        return selected, used_tokens, dropped

    def _build_repo_context(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        repo_budget: int,
        notes: List[str],
        kwargs: Dict[str, Any],
    ) -> Tuple[str, int]:
        if repo_budget <= 0:
            return "", 0

        requested_paths: Optional[Sequence[str]] = kwargs.get("repo_paths")
        has_repo_tool = any(t.lower() in ("doc_lookup", "github_pr") for t in decision.tool_scope)
        if not requested_paths and not has_repo_tool:
            return "", 0

        if not self._repo_root.exists():
            notes.append(f"Repository root not found: {self._repo_root}")
            return "", 0

        snippets: List[str] = []
        used_tokens = 0

        if requested_paths:
            for rel_str in requested_paths:
                candidate = self._repo_root / rel_str
                if not _is_safe_repo_path(candidate, self._repo_root, self._allowed_repo_paths):
                    notes.append(f"Blocked restricted or unsafe repository path: {rel_str}")
                    continue
                if not candidate.is_file():
                    notes.append(f"Repository path not found or not a file: {rel_str}")
                    continue
                try:
                    content = candidate.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    notes.append(f"Failed to read repository file '{rel_str}': {exc}")
                    continue

                max_chars = max(0, (repo_budget - used_tokens) * 4)
                if max_chars < 32:
                    break
                excerpt = content[:max_chars]
                entry = f"--- {rel_str} ---\n{excerpt}"
                entry_tokens = self._counter.count(entry)
                if used_tokens + entry_tokens <= repo_budget:
                    snippets.append(entry)
                    used_tokens += entry_tokens
                else:
                    break
        elif has_repo_tool:
            # Delegate to existing doc_lookup_handler when available for safe docs retrieval.
            try:
                from personas_tools_impl.echo_tool import doc_lookup_handler

                res = doc_lookup_handler(query=envelope.raw_text[:200], source="docs", top_k=2)
                for match in res.get("results", []):
                    path_str = str(match.get("path_or_url") or match.get("file", "docs"))
                    snippet = str(match.get("snippet", ""))
                    if not snippet:
                        continue
                    entry = f"--- {path_str} ---\n{snippet}"
                    entry_tokens = self._counter.count(entry)
                    if used_tokens + entry_tokens <= repo_budget:
                        snippets.append(entry)
                        used_tokens += entry_tokens
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Repository doc lookup skipped: {exc}")

        if not snippets:
            return "", 0
        return "\n".join(snippets), used_tokens
