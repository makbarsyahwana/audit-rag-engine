"""Enqueue a document for async ingestion (S3 upload + job record + QUEUE_PROCESS).

Shared by the /ingest routes and the sourcing runner, so both apply the same
scope rules and payload shape.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Optional

from src.ingestion.scope import normalize_jurisdiction, resolve_engagement_id
from src.ingestion.task_broker import QUEUE_PROCESS, task_broker
from src.models.document import ProcessingStatus, SourceProvenance
from src.stores.document_store import document_store
from src.stores.object_store import object_store

logger = logging.getLogger(__name__)


async def enqueue_document(
    file_data: bytes,
    filename: str,
    engagement_id: str,
    doc_type: str = "other",
    corpus_scope: str = "engagement",
    confidentiality_level: str = "internal",
    source_system: str = "upload",
    title: Optional[str] = None,
    tags: Optional[list[str]] = None,
    framework: Optional[str] = None,
    clause_id: Optional[str] = None,
    control_id: Optional[str] = None,
    content_type: str = "application/octet-stream",
    jurisdiction: Optional[str] = None,
    source_metadata: Optional[SourceProvenance] = None,
    skip_extraction: bool = False,
) -> dict[str, Any]:
    """Upload the original to S3, create a job record and publish to QUEUE_PROCESS.

    Args:
        source_metadata: Licensing/identity fields for sourced legal documents.
        skip_extraction: Skip LLM entity extraction (bulk legal ingest keeps it
            off to control cost; the KG can be backfilled later).

    Returns:
        Dict with job_id, document_id, filename, status="queued".
    """
    engagement_id = resolve_engagement_id(engagement_id, corpus_scope)
    job_id = str(uuid.uuid4())
    document_id = str(uuid.uuid4())

    s3_key = f"{engagement_id}/{document_id}/{filename}"
    object_store.upload_file(s3_key, file_data, content_type)

    await document_store.create_job({
        "job_id": job_id,
        "document_id": document_id,
        # Kept on the job so a document whose processing never wrote its
        # record can still be found and deleted (original included).
        "engagement_id": engagement_id,
        "s3_key": s3_key,
        "filename": filename,
        "status": ProcessingStatus.PENDING,
        "started_at": datetime.now(UTC),
        "chunks_created": 0,
        "entities_extracted": 0,
        "stage": "queued",
    })

    await task_broker.publish(QUEUE_PROCESS, {
        "job_id": job_id,
        "document_id": document_id,
        "engagement_id": engagement_id,
        "s3_key": s3_key,
        "filename": filename,
        "doc_type": doc_type,
        "corpus_scope": corpus_scope,
        "confidentiality_level": confidentiality_level,
        "source_system": source_system,
        "title": title,
        "tags": tags or [],
        "framework": framework,
        "clause_id": clause_id,
        "control_id": control_id,
        "content_type": content_type,
        "jurisdiction": normalize_jurisdiction(jurisdiction),
        "source_metadata": (
            source_metadata.model_dump(mode="json") if source_metadata else None
        ),
        "skip_extraction": skip_extraction,
    })

    logger.info("Enqueued ingestion: job=%s, file=%s", job_id, filename)
    return {
        "job_id": job_id,
        "document_id": document_id,
        "filename": filename,
        "status": "queued",
    }
