"""Sourcing state in MongoDB: per-source lease + cursor, and the quarantine.

``sourcing_state`` holds one document per source (``_id`` = source_id).
A run takes a lease with ``find_one_and_update`` so two processes (the
scheduler and an on-demand API run) never walk the same source at once.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Optional

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from src.config import settings
from src.stores.document_store import document_store

STATE = "sourcing_state"
QUARANTINE = "sourcing_quarantine"

# Failure policy (SOURCING_STRATEGY.md §6)
RETRY_DAILY_AFTER = 3
DEGRADED_AFTER = 10
QUARANTINE_SKIP_DAYS = 30


def _now() -> datetime:
    return datetime.now(UTC)


class SourcingStateStore:
    def __init__(self, db: Any = None) -> None:
        self._db = db

    @property
    def db(self) -> Any:
        return self._db if self._db is not None else document_store.db

    async def get(self, source_id: str) -> Optional[dict[str, Any]]:
        return await self.db[STATE].find_one({"_id": source_id})

    async def list_all(self) -> list[dict[str, Any]]:
        return [doc async for doc in self.db[STATE].find({})]

    async def acquire_lease(
        self, source_id: str, holder: str, ttl_seconds: int = 3600
    ) -> Optional[dict[str, Any]]:
        """Take the source's lease; None if another run holds an unexpired one."""
        now = _now()
        try:
            return await self.db[STATE].find_one_and_update(
                {
                    "_id": source_id,
                    "$or": [
                        {"status": {"$ne": "running"}},
                        {"lock_expires_at": {"$lt": now}},
                    ],
                },
                {
                    "$set": {
                        "status": "running",
                        "lock_held_by": holder,
                        "lock_expires_at": now + timedelta(seconds=ttl_seconds),
                        "last_run_at": now,
                    },
                    "$setOnInsert": {"cursor": {}, "consecutive_failures": 0},
                },
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            # The document exists but is locked: the filter missed and the upsert collided.
            return None

    async def release(
        self,
        source_id: str,
        *,
        success: bool,
        cursor: Optional[dict[str, Any]] = None,
        suspect: bool = False,
        stats: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> dict[str, Any]:
        """End a run. The cursor is saved only for a clean (successful, not suspect) run."""
        now = _now()
        if success and not suspect:
            update: dict[str, Any] = {
                "$set": {
                    "status": "idle",
                    "last_success_at": now,
                    "consecutive_failures": 0,
                    "last_stats": stats or {},
                    "last_error": None,
                    **({"cursor": cursor} if cursor is not None else {}),
                },
                "$unset": {"lock_held_by": "", "lock_expires_at": ""},
            }
            return await self.db[STATE].find_one_and_update(
                {"_id": source_id}, update, return_document=ReturnDocument.AFTER
            )

        state = await self.get(source_id) or {}
        failures = int(state.get("consecutive_failures", 0)) + 1
        status = "degraded" if failures >= DEGRADED_AFTER else ("suspect" if suspect else "failed")
        return await self.db[STATE].find_one_and_update(
            {"_id": source_id},
            {
                "$set": {
                    "status": status,
                    "consecutive_failures": failures,
                    "last_stats": stats or {},
                    "last_error": error
                    or ("run marked suspect; cursor frozen" if suspect else None),
                },
                "$unset": {"lock_held_by": "", "lock_expires_at": ""},
            },
            return_document=ReturnDocument.AFTER,
        )

    @staticmethod
    def should_skip_scheduled(
        state: Optional[dict[str, Any]], now: Optional[datetime] = None
    ) -> Optional[str]:
        """Reason to skip a scheduled run (None = run). Manual runs ignore this."""
        if not state:
            return None
        if state.get("status") == "degraded":
            return "source is degraded; run it manually after fixing the cause"
        failures = int(state.get("consecutive_failures", 0))
        last = state.get("last_run_at")
        if failures >= RETRY_DAILY_AFTER and last is not None:
            if last.tzinfo is None:
                last = last.replace(tzinfo=UTC)
            if (now or _now()) - last < timedelta(hours=24):
                return f"{failures} consecutive failures; retrying at most daily"
        return None

    async def quarantine(self, doc: dict[str, Any]) -> None:
        key = {"source_id": doc["source_id"], "detail_url": doc["detail_url"]}
        await self.db[QUARANTINE].update_one(
            key, {"$set": {**doc, "quarantined_at": _now()}}, upsert=True
        )

    async def list_quarantine(
        self, source_id: Optional[str] = None, limit: int = 100
    ) -> list[dict]:
        query = {"source_id": source_id} if source_id else {}
        cursor = self.db[QUARANTINE].find(query).sort("quarantined_at", -1).limit(limit)
        return [doc async for doc in cursor]

    async def known_canonical_ids(self, source_id: str) -> set[str]:
        """Instruments already in the global corpus, plus recent quarantines (not re-fetched)."""
        known: set[str] = set()
        docs = self.db["documents"].find(
            {
                "engagement_id": settings.global_engagement_id,
                "metadata.source_id": source_id,
            },
            {"metadata.canonical_id": 1},
        )
        async for doc in docs:
            cid = (doc.get("metadata") or {}).get("canonical_id")
            if cid:
                known.add(cid)
        recent = self.db[QUARANTINE].find(
            {
                "source_id": source_id,
                "canonical_id": {"$ne": None},
                "quarantined_at": {"$gt": _now() - timedelta(days=QUARANTINE_SKIP_DAYS)},
            },
            {"canonical_id": 1},
        )
        async for doc in recent:
            known.add(doc["canonical_id"])
        return known


sourcing_state = SourcingStateStore()
