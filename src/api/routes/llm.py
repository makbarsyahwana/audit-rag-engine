"""One chat completion on a model tier, for the API's own LLM calls.

The API rewrites follow-up questions and summarises long threads with the
small tier. With API provider "engine" those calls come here and use the
engine's tier configuration, so a tier on the Claude Code sign-in
(provider "claude_code") is used in one place only.
"""

import logging
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.generation.llm import get_llm_client_by_tier
from src.security.kill_switch import KillSwitchLevel, kill_switch

logger = logging.getLogger(__name__)

router = APIRouter()

_ROLE = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}


class LlmMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., max_length=200_000)


class LlmCompleteRequest(BaseModel):
    tier: Literal["small", "mid", "frontier"] = "small"
    messages: list[LlmMessage] = Field(..., min_length=1, max_length=200)
    temperature: Optional[float] = None


@router.post("/complete")
async def complete(body: LlmCompleteRequest) -> dict[str, Any]:
    level = await kill_switch.get_level()
    if level != KillSwitchLevel.ACTIVE:
        raise HTTPException(status_code=503, detail=f"LLM disabled (kill switch: {level.value})")
    client = get_llm_client_by_tier(body.tier, temperature=body.temperature)
    messages = [_ROLE[m.role](content=m.content) for m in body.messages]
    try:
        reply = await client.ainvoke(messages)
    except Exception as exc:
        logger.warning("LLM completion failed (tier=%s): %s", body.tier, exc)
        raise HTTPException(status_code=502, detail="LLM call failed") from exc
    return {"content": reply.content, "usage": getattr(reply, "usage_metadata", None) or {}}
