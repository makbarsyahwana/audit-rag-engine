"""LangChain chat model that runs on the Claude Code sign-in of this machine.

Provider "claude_code" for a model tier (e.g. FRONTIER_MODEL_PROVIDER). Each
call runs the Claude Code binary bundled with claude-agent-sdk for one turn,
with no tools and no user settings: plain text in, text out.

Anthropic's terms allow a personal Claude sign-in only for its owner. Use
this for local testing by that person; the API restricts chat to
AGENT_OWNER_EMAILS while any tier runs on it (see llm_uses_claude_signin).
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any, Optional

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    query,
)
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

CLIENT_APP = "audit-assistant-chat/1.0"


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
    )


def split_messages(messages: list[BaseMessage]) -> tuple[str, str]:
    """System text, and the conversation rendered as one prompt.

    A single user message is passed through unchanged; earlier turns are
    rendered as a labelled transcript before the final message.
    """
    system = "\n\n".join(_text(m) for m in messages if isinstance(m, SystemMessage))
    turns = [m for m in messages if not isinstance(m, SystemMessage)]
    if len(turns) == 1:
        return system, _text(turns[0])
    lines = []
    for m in turns:
        role = "Assistant" if isinstance(m, AIMessage) else "User"
        lines.append(f"{role}: {_text(m)}")
    return system, "\n\n".join(lines)


def _workdir() -> str:
    path = Path(tempfile.gettempdir()) / "audit-claude-code-chat"
    path.mkdir(exist_ok=True)
    return str(path)


class ClaudeCodeChatModel(BaseChatModel):
    """One-turn, tool-less Claude call through the local Claude Code binary."""

    model: str = "claude-opus-5-5"
    effort: Optional[str] = None
    cli_path: Optional[str] = None
    timeout_s: float = 300.0

    @property
    def _llm_type(self) -> str:
        return "claude_code"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "effort": self.effort}

    def _options(self, system: str) -> ClaudeAgentOptions:
        return ClaudeAgentOptions(
            tools=[],
            mcp_servers={},
            strict_mcp_config=True,
            setting_sources=[],
            permission_mode="dontAsk",
            max_turns=1,
            model=self.model,
            effort=self.effort,
            system_prompt=system or "You are a helpful assistant.",
            cwd=_workdir(),
            cli_path=self.cli_path,
            # An exported API key would silently replace the sign-in.
            env={"ANTHROPIC_API_KEY": "", "CLAUDE_AGENT_SDK_CLIENT_APP": CLIENT_APP},
        )

    async def _run(self, messages: list[BaseMessage]) -> ChatResult:
        system, prompt = split_messages(messages)
        result: Optional[ResultMessage] = None
        async for message in query(prompt=prompt, options=self._options(system)):
            if isinstance(message, ResultMessage):
                result = message
        if result is None or result.is_error:
            detail = (result.result or ", ".join(result.errors or [])) if result else "no result"
            raise ClaudeSDKError(f"Claude Code call failed: {detail}")
        usage = result.usage or {}
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        ai = AIMessage(
            content=result.result or "",
            usage_metadata={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            response_metadata={"model": self.model, "session_id": result.session_id},
        )
        return ChatResult(generations=[ChatGeneration(message=ai)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return await asyncio.wait_for(self._run(messages), timeout=self.timeout_s)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return asyncio.run(self._agenerate(messages))
