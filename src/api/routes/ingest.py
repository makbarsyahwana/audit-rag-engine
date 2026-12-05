import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from src.config import settings
from src.ingestion.enqueue import enqueue_document
from src.ingestion.stages import run_ingestion_pipeline
from src.ingestion.task_broker import task_broker
from src.models.document import IngestResponse, JobStatusResponse, ProcessingStatus
from src.security.file_validator import validate_file
from src.security.service_auth import parse_identity, verify_engagement_access
from src.stores.document_store import document_store
from src.stores.neo4j_store import neo4j_store
from src.stores.object_store import object_store

_CHUNK = 64 * 1024  # 64 KiB read chunks


async def _read_with_limit(file: UploadFile) -> bytes:
    """Read an UploadFile in chunks, rejecting it early if it exceeds the size limit.

    This prevents the server from buffering arbitrarily large files into
    memory before the size check in validate_file() runs.
    """
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"File exceeds maximum upload size "
                    f"({settings.max_upload_size_mb} MB)"
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/document", response_model=IngestResponse)
async def ingest_document(
    req: Request,
    file: UploadFile = File(...),
    engagement_id: str = Form(...),
    doc_type: str = Form("other"),
    corpus_scope: str = Form("engagement"),
    confidentiality_level: str = Form("internal"),
    source_system: str = Form("upload"),
    title: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
    framework: Optional[str] = Form(None),
    clause_id: Optional[str] = Form(None),
    control_id: Optional[str] = Form(None),
    jurisdiction: Optional[str] = Form(None),
    sync: bool = Form(False),
):
    """Ingest a single document.

    By default, uploads to S3 and enqueues for async processing via RabbitMQ.
    Set sync=true to process synchronously (for testing/small files).
    """
    # Security: verify engagement access (ASI03)
    identity = parse_identity(req)
    verify_engagement_access(identity, engagement_id)

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    file_data = await _read_with_limit(file)
    if not file_data:
        raise HTTPException(status_code=400, detail="Empty file")

    # Security: validate file (ASI05)
    validation = validate_file(
        file_data=file_data,
        filename=file.filename,
        content_type=file.content_type or "application/octet-stream",
    )
    if not validation.valid:
        raise HTTPException(status_code=400, detail=validation.reason)

    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []

    if sync:
        # Synchronous fallback (original behavior)
        result = await run_ingestion_pipeline(
            file_data=file_data,
            filename=file.filename,
            engagement_id=engagement_id,
            doc_type=doc_type,
            corpus_scope=corpus_scope,
            confidentiality_level=confidentiality_level,
            source_system=source_system,
            title=title,
            tags=tag_list,
            framework=framework,
            clause_id=clause_id,
            control_id=control_id,
            content_type=file.content_type or "application/octet-stream",
            jurisdiction=jurisdiction,
        )
        status = ProcessingStatus.COMPLETED
        if result.get("status") == "failed":
            status = ProcessingStatus.FAILED
        elif result.get("status") == "duplicate":
            status = ProcessingStatus.COMPLETED
        return IngestResponse(
            job_id=result["job_id"],
            document_id=result["document_id"],
            filename=file.filename,
            status=status,
            message=result.get("message", ""),
        )

    # Async path: enqueue to RabbitMQ
    result = await enqueue_document(
        file_data=file_data,
        filename=file.filename,
        engagement_id=engagement_id,
        doc_type=doc_type,
        corpus_scope=corpus_scope,
        confidentiality_level=confidentiality_level,
        source_system=source_system,
        title=title,
        tags=tag_list,
        framework=framework,
        clause_id=clause_id,
        control_id=control_id,
        content_type=file.content_type or "application/octet-stream",
        jurisdiction=jurisdiction,
    )

    return IngestResponse(
        job_id=result["job_id"],
        document_id=result["document_id"],
        filename=file.filename,
        status=ProcessingStatus.PENDING,
        message="Queued for async processing",
    )


@router.post("/batch")
async def ingest_batch(
    req: Request,
    files: list[UploadFile] = File(...),
    engagement_id: str = Form(...),
    doc_type: str = Form("other"),
    sync: bool = Form(False),
):
    """Batch document ingestion.

    By default, enqueues all files for async processing via RabbitMQ.
    Set sync=true to process synchronously.
    """
    # Security: verify engagement access (ASI03)
    identity = parse_identity(req)
    verify_engagement_access(identity, engagement_id)

    results = []
    skipped = []
    for file in files:
        if not file.filename:
            continue
        try:
            file_data = await _read_with_limit(file)
        except HTTPException:
            skipped.append({"filename": file.filename, "reason": "exceeds size limit"})
            continue
        if not file_data:
            continue

        # Security: validate each file (ASI05)
        validation = validate_file(
            file_data=file_data,
            filename=file.filename,
            content_type=file.content_type or "application/octet-stream",
        )
        if not validation.valid:
            skipped.append({"filename": file.filename, "reason": validation.reason})
            continue

        if sync:
            result = await run_ingestion_pipeline(
                file_data=file_data,
                filename=file.filename,
                engagement_id=engagement_id,
                doc_type=doc_type,
                content_type=file.content_type or "application/octet-stream",
            )
        else:
            result = await enqueue_document(
                file_data=file_data,
                filename=file.filename,
                engagement_id=engagement_id,
                doc_type=doc_type,
                content_type=file.content_type or "application/octet-stream",
            )
        results.append(result)

    return {
        "total": len(results),
        "queued": sum(1 for r in results if r.get("status") == "queued"),
        "completed": sum(1 for r in results if r.get("status") == "completed"),
        "failed": sum(1 for r in results if r.get("status") == "failed"),
        "duplicates": sum(1 for r in results if r.get("status") == "duplicate"),
        "skipped": skipped,
        "results": results,
    }


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def ingestion_status(job_id: str):
    """Check ingestion job status."""
    job = await document_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    return JobStatusResponse(
        job_id=job["job_id"],
        document_id=job.get("document_id"),
        status=job.get("status", ProcessingStatus.PENDING),
        filename=job.get("filename"),
        chunks_created=job.get("chunks_created", 0),
        entities_extracted=job.get("entities_extracted", 0),
        error=job.get("error"),
        started_at=job.get("started_at"),
        completed_at=job.get("completed_at"),
    )


@router.get("/queue-stats")
async def queue_stats():
    """Get RabbitMQ queue statistics for monitoring."""
    stats = await task_broker.get_queue_stats()
    return {"queues": stats}


@router.delete("/document/{document_id}")
async def delete_document(document_id: str, req: Request):
    """Remove a document everywhere it is stored: Neo4j, MongoDB and S3.

    Without this, deleting a document in the API left its chunks searchable
    and citable. The caller must have access to the document's engagement.
    """
    identity = parse_identity(req)
    doc = await document_store.get_document(document_id)
    if doc:
        engagement_id, source_path = doc["engagement_id"], doc.get("source_path")
    else:
        # Processing failed (or never started) before the record was written;
        # the job still knows the engagement and the uploaded original.
        job = await document_store.get_job_by_document(document_id)
        if not job or not job.get("engagement_id"):
            raise HTTPException(status_code=404, detail=f"Document {document_id} not found")
        engagement_id, source_path = job["engagement_id"], job.get("s3_key")
    verify_engagement_access(identity, engagement_id)

    await neo4j_store.delete_document_data(document_id)
    if source_path:
        try:
            object_store.delete_file(source_path)
        except Exception as exc:  # the object may already be gone
            logger.warning("Could not delete %s from object storage: %s", source_path, exc)
    await document_store.delete_document(document_id)

    logger.info("Deleted document %s (engagement %s)", document_id, engagement_id)
    return {"deleted": True, "document_id": document_id}
