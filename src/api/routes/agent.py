"""Research agent routes: a Claude agent that answers from the engagement's documents.

POST /agent/query streams Server-Sent Events (one JSON object per `data:`
line, see src/agent/runner.py for the event types). All checks run before
the stream starts, so refusals arrive as normal HTTP errors.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.agent.runner import agent_status, run_research_agent
from src.agent.sessions import load_session
from src.config import settings
from src.security.kill_switch import KillSwitchLevel, kill_switch
from src.security.prompt_guard import scan_query
from src.security.service_auth import parse_identity, verify_engagement_access
from src.security.token_budget import token_budget

logger = logging.getLogger(__name__)

router = APIRouter()

_slots: Optional[asyncio.Semaphore] = None


def _semaphore() -> asyncio.Semaphore:
    global _slots
    if _slots is None:
        _slots = asyncio.Semaphore(max(1, settings.agent_max_concurrent))
    return _slots


class AgentQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    engagement_id: str = Field(..., min_length=1)
    include_global: bool = True
    jurisdictions: list[str] = Field(default_factory=list)
    session_id: Optional[str] = None


@router.get("/status")
async def status() -> dict[str, Any]:
    return agent_status()


def _sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event, default=str)}\n\n".encode()


@router.post("/query")
async def agent_query(body: AgentQueryRequest, req: Request) -> StreamingResponse:
    state = agent_status()
    if not state["enabled"]:
        raise HTTPException(status_code=503, detail=state["reason"])

    identity = parse_identity(req)
    verify_engagement_access(identity, body.engagement_id)

    level = await kill_switch.get_level()
    if level != KillSwitchLevel.ACTIVE:
        reason = await kill_switch.get_reason()
        raise HTTPException(
            status_code=503,
            detail=f"The assistant is disabled (kill switch: {level.value}). {reason}".strip(),
        )
    scan = scan_query(body.question)
    if scan.blocked:
        raise HTTPException(status_code=400, detail=scan.message)
    if not await token_budget.check_budget(body.engagement_id):
        raise HTTPException(
            status_code=429, detail="Daily token budget exceeded for this engagement"
        )

    resume = None
    if body.session_id:
        resume = await load_session(body.session_id)
        # A conversation belongs to the user and engagement that started it.
        # 404 rather than 403 so session ids cannot be probed.
        if (
            resume is None
            or resume.user_id != (identity.user_id or "")
            or resume.engagement_id != body.engagement_id
        ):
            raise HTTPException(status_code=404, detail="Conversation not found")

    slots = _semaphore()
    if slots.locked():
        raise HTTPException(
            status_code=429, detail="The research agent is busy. Try again shortly."
        )

    async def stream() -> AsyncIterator[bytes]:
        async with slots:
            async for event in run_research_agent(
                body.question,
                engagement_id=body.engagement_id,
                user_id=identity.user_id or "",
                include_global=body.include_global,
                jurisdictions=body.jurisdictions,
                resume=resume,
            ):
                if event["type"] == "done":
                    usage = event.get("usage") or {}
                    await token_budget.record_usage(
                        body.engagement_id,
                        prompt_tokens=int(usage.get("input_tokens", 0) or 0),
                        completion_tokens=int(usage.get("output_tokens", 0) or 0),
                    )
                yield _sse(event)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
