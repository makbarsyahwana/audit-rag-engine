"""Ops routes for legal-corpus sourcing (service-auth protected).

POST /sourcing/run/{source_id}   start an on-demand run in the background
GET  /sourcing/status            lease, cursor and last stats per source
GET  /sourcing/quarantine        records rejected by validation, newest first
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query

from src.sourcing.descriptors import get_descriptor, load_descriptors
from src.sourcing.runner import run_source
from src.sourcing.state_store import sourcing_state

logger = logging.getLogger(__name__)
router = APIRouter()

# Keep references so background runs are not garbage-collected mid-flight.
_running: dict[str, asyncio.Task] = {}


def _jsonable(doc: dict[str, Any]) -> dict[str, Any]:
    doc = dict(doc)
    doc.pop("raw", None)
    if "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc


@router.post("/run/{source_id}", status_code=202)
async def start_run(
    source_id: str,
    max_documents: Optional[int] = Query(None, ge=1, le=5000),
) -> dict[str, Any]:
    try:
        descriptor = get_descriptor(source_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown source {source_id}") from None
    if not descriptor.enabled:
        raise HTTPException(status_code=409, detail=f"Source {source_id} is disabled")
    task = _running.get(source_id)
    if task and not task.done():
        raise HTTPException(status_code=409, detail=f"A run of {source_id} is already in progress")

    _running[source_id] = asyncio.create_task(
        run_source(descriptor, max_documents=max_documents), name=f"sourcing:{source_id}"
    )
    return {"status": "started", "source_id": source_id, "max_documents": max_documents}


@router.get("/status")
async def status() -> dict[str, Any]:
    states = {s["_id"]: s for s in await sourcing_state.list_all()}
    return {
        "sources": [
            {
                "source_id": d.source_id,
                "enabled": d.enabled,
                "schedule": d.schedule,
                "timezone": d.timezone,
                "running_here": bool(
                    _running.get(d.source_id) and not _running[d.source_id].done()
                ),
                "state": _jsonable(states.get(d.source_id, {})),
            }
            for d in load_descriptors()
        ]
    }


@router.get("/quarantine")
async def quarantine(
    source_id: Optional[str] = None, limit: int = Query(100, ge=1, le=1000)
) -> dict[str, Any]:
    rows = await sourcing_state.list_quarantine(source_id, limit)
    return {"records": [_jsonable(r) for r in rows]}
