"""Research-agent conversations: who owns them and which sources they cited.

A Claude Agent SDK session id is enough to resume a conversation, and the
transcript holds the engagement's document text. Each session is therefore
bound to the user and engagement that started it; resuming checks both.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Optional

from src.stores.document_store import document_store

COLLECTION = "agent_sessions"


@dataclass
class AgentSession:
    session_id: str
    user_id: str
    engagement_id: str
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    turns: int = 0


async def load_session(session_id: str) -> Optional[AgentSession]:
    doc = await document_store.db[COLLECTION].find_one({"_id": session_id})
    if not doc:
        return None
    return AgentSession(
        session_id=doc["_id"],
        user_id=doc.get("user_id", ""),
        engagement_id=doc.get("engagement_id", ""),
        sources=doc.get("sources") or {},
        turns=doc.get("turns", 0),
    )


async def save_session(session: AgentSession) -> None:
    now = datetime.now(UTC)
    await document_store.db[COLLECTION].update_one(
        {"_id": session.session_id},
        {
            "$set": {
                "user_id": session.user_id,
                "engagement_id": session.engagement_id,
                "sources": session.sources,
                "turns": session.turns,
                "updated_at": now,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )
