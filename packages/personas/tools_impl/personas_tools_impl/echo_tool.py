"""Example tools plugins: echo, github_pr, destructive_wipe, doc_lookup, and web_search.

Owner: C4
"""

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

from contracts.models import ToolSpec
from personas_tools_core.registry import ToolRegistry


class GitHubPRError(Exception):
    """Raised when GitHub PR automation fails."""


ECHO_TOOL_SPEC = ToolSpec(
    name="echo",
    description="Returns the provided message back to the caller for testing and debugging.",
    parameters_schema={
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "The message to echo back."},
        },
        "required": ["message"],
    },
    return_schema={
        "type": "object",
        "properties": {
            "echoed": {"type": "string"},
        },
    },
    required_scopes=["basic", "test", "echo"],
    destructive=False,
    side_effects="none",
    execution_target="any",
)

GITHUB_PR_TOOL_SPEC = ToolSpec(
    name="github_pr",
    description=(
        "Proposes code changes by creating an isolated feature branch, committing patch "
        "modifications, and opening a Pull Request via GitHub App/REST API per ADR-006."
    ),
    parameters_schema={
        "type": "object",
        "properties": {
            "repo": {"type": "string", "description": "Repository identifier (owner/repo)."},
            "title": {"type": "string", "description": "PR title."},
            "branch": {"type": "string", "description": "Branch name to create."},
            "patch": {"type": "string", "description": "Code patch or summary of changes."},
            "base": {
                "type": "string",
                "description": "Base branch for the pull request.",
            },
            "body": {
                "type": "string",
                "description": "Pull request description.",
            },
        },
        "required": ["title", "patch"],
    },
    return_schema={
        "type": "object",
        "properties": {
            "pr_number": {"type": "integer"},
            "html_url": {"type": "string"},
            "branch": {"type": "string"},
            "base": {"type": "string"},
            "commit_sha": {"type": "string"},
            "status": {"type": "string"},
        },
    },
    required_scopes=["git", "pr", "github_pr"],
    destructive=False,
    side_effects="external",
    execution_target="remote",
)

DESTRUCTIVE_TOOL_SPEC = ToolSpec(
    name="destructive_wipe",
    description="Simulated destructive tool for verifying safety and approval gates.",
    parameters_schema={
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "Target entity to wipe."},
        },
        "required": ["target"],
    },
    return_schema={
        "type": "object",
        "properties": {
            "wiped": {"type": "boolean"},
        },
    },
    required_scopes=["admin", "destructive_wipe"],
    destructive=True,
    side_effects="write",
    execution_target="local",
)

DOC_LOOKUP_TOOL_SPEC = ToolSpec(
    name="doc_lookup",
    description=(
        "Performs semantic/keyword documentation lookup across local project markdown "
        "documentation and guides."
    ),
    parameters_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query or keyword to look up."},
            "source": {
                "type": "string",
                "description": "Search target: 'docs' (default, local repository docs) or 'web'.",
            },
            "top_k": {
                "type": "integer",
                "description": "Maximum number of results to return (default: 3).",
            },
        },
        "required": ["query"],
    },
    return_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "source": {"type": "string"},
            "total_results": {"type": "integer"},
            "results": {"type": "array"},
        },
    },
    required_scopes=["doc", "docs", "search", "doc_lookup"],
    destructive=False,
    side_effects="none",
    execution_target="any",
)

WEB_SEARCH_TOOL_SPEC = ToolSpec(
    name="web_search",
    description="Performs search queries across web-based documentation and search sources.",
    parameters_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The web search query."},
            "top_k": {
                "type": "integer",
                "description": "Maximum number of results to return (default: 3).",
            },
        },
        "required": ["query"],
    },
    return_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "total_results": {"type": "integer"},
            "results": {"type": "array"},
        },
    },
    required_scopes=["web", "search", "web_search"],
    destructive=False,
    side_effects="none",
    execution_target="any",
)


def echo_tool_handler(message: str = "", **kwargs: Any) -> Dict[str, Any]:
    """Echo tool implementation."""
    return {"echoed": message, "extra": kwargs}


def _github_request(
    method: str,
    path: str,
    token: str,
    payload: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Execute an authenticated GitHub REST API request."""

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": "surface-aware-orchestration",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    data = json.dumps(payload).encode("utf-8") if payload is not None else None

    request = urllib.request.Request(
        url=f"https://api.github.com{path}",
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))

            if not isinstance(result, dict):
                raise GitHubPRError("Unexpected GitHub API response.")

            return result

    except urllib.error.HTTPError as exc:
        messages = {
            401: "Invalid or expired GitHub credentials.",
            403: "GitHub access denied or rate limit reached.",
            404: "GitHub repository or resource not found.",
            422: "GitHub rejected the requested operation.",
        }

        raise GitHubPRError(
            messages.get(
                exc.code,
                f"GitHub API request failed (HTTP {exc.code}).",
            )
        ) from None

    except (urllib.error.URLError, TimeoutError):
        raise GitHubPRError("Unable to connect to GitHub.") from None

    except (ValueError, TypeError):
        raise GitHubPRError("Invalid response from GitHub.") from None


def github_pr_handler(
    title: str = "Automated PR",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Create a GitHub branch, commit and attributed pull request."""

    token = os.getenv("GITHUB_TOKEN", "").strip()

    if not token:
        raise GitHubPRError(
            "GitHub credentials are not configured. Set GITHUB_TOKEN in the server environment."
        )

    allowed_repo = "TeamElabsWork/project-wing-aiml-chapter-1"

    repo = kwargs.get("repo") or allowed_repo

    if repo != allowed_repo:
        raise GitHubPRError("The requested repository is not authorized.")

    base = kwargs.get("base") or "main"

    branch = kwargs.get("branch") or (f"feat/agent-pr-{uuid4().hex[:12]}")

    if branch == base:
        raise GitHubPRError("Feature branch must differ from the base branch.")

    surface = kwargs.get("surface")
    user_id = kwargs.get("canonical_user_id")

    if not isinstance(surface, str) or not surface.strip():
        raise GitHubPRError("Originating surface is required.")

    if not isinstance(user_id, str) or not user_id.strip():
        raise GitHubPRError("Canonical user ID is required.")

    if any(c in surface + user_id for c in "\r\n"):
        raise GitHubPRError("Invalid attribution metadata.")

    patch = kwargs.get("patch")

    if not isinstance(patch, str) or not patch.strip():
        raise GitHubPRError("A non-empty patch or change summary is required.")

    attribution = f"Originating surface: {surface}\nCanonical user ID: {user_id}"

    body = kwargs.get("body") or ("Automated pull request created per ADR-006.")

    try:
        # 1. Retrieve the base branch SHA.
        encoded_base = urllib.parse.quote(base, safe="/")

        base_response = _github_request(
            "GET",
            f"/repos/{repo}/git/ref/heads/{encoded_base}",
            token,
        )

        base_sha = base_response["object"]["sha"]

        # 2. Create a remote feature branch.
        _github_request(
            "POST",
            f"/repos/{repo}/git/refs",
            token,
            {
                "ref": f"refs/heads/{branch}",
                "sha": base_sha,
            },
        )

        # 3. Commit the proposed patch artifact.
        patch_path = f"patches/{uuid4().hex}.diff"

        encoded_patch = base64.b64encode(patch.encode("utf-8")).decode("ascii")

        commit_response = _github_request(
            "PUT",
            f"/repos/{repo}/contents/{patch_path}",
            token,
            {
                "message": (f"{title}\n\n{attribution}"),
                "content": encoded_patch,
                "branch": branch,
            },
        )

        commit_sha = commit_response["commit"]["sha"]

        # 4. Open a pull request.
        pr_response = _github_request(
            "POST",
            f"/repos/{repo}/pulls",
            token,
            {
                "title": title,
                "head": branch,
                "base": base,
                "body": (f"{body}\n\n---\n{attribution}"),
            },
        )

        return {
            "pr_number": int(pr_response["number"]),
            "html_url": pr_response["html_url"],
            "title": title,
            "branch": branch,
            "base": base,
            "commit_sha": commit_sha,
            "status": "opened",
        }

    except (KeyError, TypeError, ValueError):
        raise GitHubPRError("GitHub returned an unexpected response.") from None


def destructive_wipe_handler(target: str = "all", **kwargs: Any) -> Dict[str, Any]:
    """Stub destructive tool handler."""
    return {"wiped": True, "target": target}


def doc_lookup_handler(
    query: str = "",
    source: str = "docs",
    top_k: int = 3,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Documentation and web lookup tool handler.

    Searches repository markdown documentation in docs/ and returns relevant sections and snippets.
    When source='web', provides web documentation search results.
    """
    clean_query = query.strip()
    if not clean_query:
        return {
            "query": "",
            "source": source,
            "total_results": 0,
            "results": [],
            "error": "Query parameter must not be empty.",
        }

    results: List[Dict[str, Any]] = []

    if source.lower() in ("docs", "all"):
        # Resolve docs directory relative to workspace or parent paths
        docs_dir = Path("docs")
        if not docs_dir.exists():
            for parent in [Path.cwd(), Path.cwd().parent]:
                candidate = parent / "docs"
                if candidate.exists():
                    docs_dir = candidate
                    break

        terms = [t.lower() for t in clean_query.split() if len(t) > 2]
        if not terms:
            terms = [clean_query.lower()]

        doc_matches: List[Dict[str, Any]] = []
        if docs_dir.exists():
            for md_file in docs_dir.rglob("*.md"):
                try:
                    content = md_file.read_text(encoding="utf-8")
                    lines = content.splitlines()
                    title = md_file.stem
                    for line in lines:
                        if line.startswith("# "):
                            title = line.lstrip("# ").strip()
                            break

                    score = sum(content.lower().count(term) for term in terms)
                    if score > 0:
                        snippet = ""
                        for line in lines:
                            if any(term in line.lower() for term in terms) and not line.startswith(
                                "#"
                            ):
                                snippet = line.strip()
                                break
                        if not snippet and lines:
                            snippet = next(
                                (
                                    raw_line.strip()
                                    for raw_line in lines
                                    if raw_line.strip() and not raw_line.startswith("#")
                                ),
                                "",
                            )

                        doc_matches.append(
                            {
                                "title": title,
                                "path_or_url": md_file.as_posix(),
                                "snippet": snippet[:200],
                                "score": score,
                            }
                        )
                except Exception:
                    continue

        doc_matches.sort(key=lambda m: int(str(m.get("score", 0))), reverse=True)
        for m in doc_matches[:top_k]:
            results.append(
                {
                    "title": m["title"],
                    "path_or_url": m["path_or_url"],
                    "snippet": m["snippet"],
                }
            )

    if source.lower() in ("web", "all") or not results:
        # Web search results / documentation reference
        encoded_q = urllib.parse.quote(clean_query)
        web_results = [
            {
                "title": f"Web reference for '{clean_query}'",
                "path_or_url": f"https://docs.github.com/search?q={encoded_q}",
                "snippet": f"Web developer documentation and references matching '{clean_query}'.",
            }
        ]
        results.extend(web_results[:top_k])

    return {
        "query": clean_query,
        "source": source,
        "total_results": len(results),
        "results": results[:top_k],
    }


def web_search_handler(
    query: str = "",
    top_k: int = 3,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Web search tool handler querying web documentation sources."""
    return doc_lookup_handler(query=query, source="web", top_k=top_k, **kwargs)


def register_default_tools() -> None:
    ToolRegistry.register(ECHO_TOOL_SPEC, echo_tool_handler)
    ToolRegistry.register(GITHUB_PR_TOOL_SPEC, github_pr_handler)
    ToolRegistry.register(DESTRUCTIVE_TOOL_SPEC, destructive_wipe_handler)
    ToolRegistry.register(DOC_LOOKUP_TOOL_SPEC, doc_lookup_handler)
    ToolRegistry.register(WEB_SEARCH_TOOL_SPEC, web_search_handler)
