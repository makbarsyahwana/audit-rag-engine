"""Run the research agent and translate the SDK message stream into UI events.

Events (each a dict with a "type"):
  start        sessionId, model, auth ("claude_signin" | "api_key")
  text         delta: streamed assistant text, including notes between tool calls
  tool_call    id, tool, input
  tool_result  id, summary, isError
  done         answer, citations, sessionId, costUsd, turns, durationMs, usage, searches
  error        message
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Optional

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    CLINotFoundError,
    ProcessError,
    ResultError,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)

from src.agent.prompt import build_system_prompt
from src.agent.sessions import AgentSession, save_session
from src.agent.sources import SourceRegistry
from src.agent.tools import (
    ALLOWED_TOOLS,
    SERVER_NAME,
    AgentRunContext,
    build_research_server,
    first_line,
    short_tool_name,
)
from src.config import settings

logger = logging.getLogger(__name__)

CLIENT_APP = "audit-assistant-research-agent/1.0"
SIGNIN_HELP = (
    "Claude Code is not signed in on this machine. Run `claude` in a terminal and sign "
    "in, or set AGENT_AUTH_MODE=api_key and ANTHROPIC_API_KEY in the engine's .env."
)


def _workdir() -> str:
    # The agent has no file tools; an empty working directory keeps any
    # project files and CLAUDE.md out of its context regardless.
    path = Path(tempfile.gettempdir()) / "audit-research-agent"
    path.mkdir(exist_ok=True)
    return str(path)


def auth_env() -> dict[str, str]:
    """Credentials for the Claude Code process.

    subscription: an empty ANTHROPIC_API_KEY so a key exported in the shell
    cannot silently take over from the sign-in. api_key: the configured key.
    """
    if settings.agent_auth_mode == "api_key":
        return {"ANTHROPIC_API_KEY": settings.anthropic_api_key}
    return {"ANTHROPIC_API_KEY": ""}


def agent_status() -> dict[str, Any]:
    reason = None
    if not settings.agent_enabled:
        reason = "The research agent is switched off (AGENT_ENABLED=false)."
    elif settings.agent_auth_mode == "api_key" and not settings.anthropic_api_key:
        reason = "AGENT_AUTH_MODE is api_key but ANTHROPIC_API_KEY is not set."
    from src.generation.llm import llm_uses_claude_signin

    return {
        "enabled": reason is None,
        "reason": reason,
        "authMode": settings.agent_auth_mode,
        "model": settings.agent_model,
        # The main chat's model tiers run on the Claude Code sign-in too.
        "chatOnClaudeSignin": llm_uses_claude_signin(),
    }


def build_options(ctx: AgentRunContext, resume: Optional[str]) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        # No built-in tools (files, shell, web): only the scoped document tools.
        tools=[],
        mcp_servers={SERVER_NAME: build_research_server(ctx)},
        strict_mcp_config=True,
        allowed_tools=ALLOWED_TOOLS,
        permission_mode="dontAsk",
        # Ignore ~/.claude and project settings: no user hooks, skills or memory.
        setting_sources=[],
        system_prompt=build_system_prompt(include_global=ctx.include_global),
        model=settings.agent_model,
        effort=settings.agent_effort,
        max_turns=settings.agent_max_turns,
        max_budget_usd=settings.agent_max_budget_usd or None,
        include_partial_messages=True,
        cwd=_workdir(),
        cli_path=settings.agent_cli_path or None,
        env={**auth_env(), "CLAUDE_AGENT_SDK_CLIENT_APP": CLIENT_APP},
        resume=resume,
    )


def friendly_error(
    *,
    status: Optional[int] = None,
    detail: str = "",
    subtype: str = "",
    cli_missing: bool = False,
) -> str:
    """A message the user can act on, from an SDK exception or error result."""
    if cli_missing:
        return (
            "The Claude Code binary was not found. Reinstall claude-agent-sdk "
            "or set AGENT_CLI_PATH."
        )
    text = detail.lower()
    if status == 401 or any(
        k in text for k in ("not logged in", "please run /login", "invalid api key", "oauth")
    ):
        if settings.agent_auth_mode == "subscription":
            return SIGNIN_HELP
        return "ANTHROPIC_API_KEY was rejected."
    if status == 429 or "rate limit" in text or "usage limit" in text:
        return "The Claude usage limit has been reached. Try again later."
    if subtype == "error_max_turns":
        return "The agent hit its step limit before finishing. Ask a narrower question."
    if subtype == "error_max_budget_usd":
        return "The question reached the per-question cost limit (AGENT_MAX_BUDGET_USD)."
    return "The research agent stopped unexpectedly. Try again."


def _exception_message(exc: Exception) -> str:
    detail = " ".join(
        str(x) for x in (exc, getattr(exc, "stderr", None), getattr(exc, "errors", None)) if x
    )
    return friendly_error(
        status=getattr(exc, "api_error_status", None),
        detail=detail,
        subtype=getattr(exc, "subtype", None) or "",
        cli_missing=isinstance(exc, CLINotFoundError),
    )


async def run_research_agent(
    question: str,
    *,
    engagement_id: str,
    user_id: str,
    include_global: bool,
    jurisdictions: Optional[list[str]] = None,
    resume: Optional[AgentSession] = None,
    query_fn: Callable[..., AsyncIterator[Any]] = query,
) -> AsyncIterator[dict[str, Any]]:
    registry = SourceRegistry(resume.sources if resume else None)
    ctx = AgentRunContext(
        engagement_id=engagement_id,
        include_global=include_global,
        registry=registry,
        jurisdictions=jurisdictions or [],
    )
    options = build_options(ctx, resume.session_id if resume else None)

    try:
        async for message in query_fn(prompt=question, options=options):
            if isinstance(message, SystemMessage) and message.subtype == "init":
                key_source = message.data.get("apiKeySource")
                yield {
                    "type": "start",
                    "sessionId": message.data.get("session_id"),
                    "model": message.data.get("model"),
                    "auth": "api_key" if key_source not in (None, "none") else "claude_signin",
                }
            elif isinstance(message, StreamEvent):
                event = message.event or {}
                delta = event.get("delta") or {}
                if event.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                    yield {"type": "text", "delta": delta.get("text", "")}
            elif isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        yield {
                            "type": "tool_call",
                            "id": block.id,
                            "tool": short_tool_name(block.name),
                            "input": block.input,
                        }
            elif isinstance(message, UserMessage) and isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock):
                        yield {
                            "type": "tool_result",
                            "id": block.tool_use_id,
                            "summary": first_line(block.content),
                            "isError": bool(block.is_error),
                        }
            elif isinstance(message, ResultMessage):
                if message.is_error:
                    yield {
                        "type": "error",
                        "message": friendly_error(
                            status=message.api_error_status,
                            detail=" ".join([message.result or "", *(message.errors or [])]),
                            subtype=message.subtype,
                        ),
                    }
                    return
                answer = message.result or ""
                await save_session(
                    AgentSession(
                        session_id=message.session_id,
                        user_id=user_id,
                        engagement_id=engagement_id,
                        sources=registry.sources,
                        turns=(resume.turns if resume else 0) + 1,
                    )
                )
                yield {
                    "type": "done",
                    "answer": answer,
                    "citations": registry.cited(answer),
                    "sessionId": message.session_id,
                    "costUsd": message.total_cost_usd,
                    "turns": message.num_turns,
                    "durationMs": message.duration_ms,
                    "usage": message.usage or {},
                    "searches": ctx.searches,
                }
    except (ResultError, ProcessError, ClaudeSDKError) as exc:
        logger.warning("Research agent failed: %s", exc)
        yield {"type": "error", "message": _exception_message(exc)}
