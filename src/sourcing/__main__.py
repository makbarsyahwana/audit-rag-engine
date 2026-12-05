"""Sourcing scheduler process: ``python -m src.sourcing``.

Runs the cron jobs from descriptors.yaml and serves /health and /metrics on
SOURCING_PORT (default 8002). Deploy as a single replica; the Mongo lease
keeps an on-demand API run and a scheduled run from overlapping.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from src.ingestion.task_broker import task_broker
from src.observability.metrics import render_metrics
from src.sourcing.scheduler import build_scheduler
from src.sourcing.state_store import sourcing_state
from src.stores.document_store import document_store
from src.stores.object_store import object_store

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("src.sourcing")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await document_store.connect()
    object_store.connect()  # enqueue_document uploads originals to S3/MinIO
    await task_broker.connect()
    scheduler = build_scheduler()
    scheduler.start()
    app.state.scheduler = scheduler
    logger.info("Sourcing scheduler started with %d job(s)", len(scheduler.get_jobs()))
    try:
        yield
    finally:
        scheduler.shutdown(wait=False)
        await task_broker.close()
        await document_store.close()


app = FastAPI(title="audit-rag-sourcing", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    jobs = app.state.scheduler.get_jobs() if hasattr(app.state, "scheduler") else []
    return {
        "status": "ok",
        "jobs": [
            {"id": job.id, "next_run": job.next_run_time.isoformat() if job.next_run_time else None}
            for job in jobs
        ],
    }


@app.get("/status")
async def status() -> dict:
    return {"sources": await sourcing_state.list_all()}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    return render_metrics()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("SOURCING_PORT", "8002")))
