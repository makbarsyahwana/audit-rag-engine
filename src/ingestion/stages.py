"""Discrete pipeline stage handlers for async RabbitMQ-based ingestion.

Each handler consumes from one queue and publishes to the next:
  1. process_handler  — Docling convert + chunk + embed + store chunks
  2. extract_handler  — LLM entity/rel extraction per chunk → store in Neo4j
  3. postprocess_handler — entity embeddings + MENTIONED_IN links + dedup

Also exports `run_ingestion_pipeline` for synchronous (non-queue) execution.
"""

import asyncio
import hashlib
import logging
import tempfile
import uuid
from datetime import UTC, datetime
from typing import Any, Optional

from src.config import settings
from src.graph.extractor import extract_entities_and_relationships
from src.ingestion.chunker import chunk_document
from src.ingestion.converter import convert_document, create_converter, docling_input, needs_ocr
from src.ingestion.embedder import embed_texts
from src.ingestion.scope import normalize_jurisdiction, resolve_engagement_id
from src.ingestion.task_broker import QUEUE_EXTRACT, QUEUE_POSTPROCESS, QUEUE_PROCESS, task_broker
from src.models.chunk import ChunkMetadata, ChunkRecord
from src.models.document import (
    DocumentACL,
    DocumentMetadata,
    DocumentRecord,
    DocumentStatus,
    ProcessingStatus,
    SourceProvenance,
)
from src.security.circuit_breaker import llm_circuit_breaker
from src.security.content_sanitizer import sanitize_text
from src.stores.document_store import document_store
from src.stores.neo4j_store import neo4j_store
from src.stores.object_store import object_store

logger = logging.getLogger(__name__)

_converters: dict[bool, Any] = {}


def _get_converter(ocr: bool = True):
    """Cached converters: one with OCR (scans, images), one without (text-layer PDFs)."""
    if ocr not in _converters:
        _converters[ocr] = create_converter(do_ocr=ocr)
    return _converters[ocr]


def _parse_provenance(raw: Any) -> SourceProvenance:
    """Validate the optional source_metadata payload (empty for uploads)."""
    if isinstance(raw, SourceProvenance):
        return raw
    return SourceProvenance.model_validate(raw or {})


def _build_metadata(
    *,
    title: Optional[str],
    filename: str,
    tags: Optional[list[str]],
    framework: Optional[str],
    clause_id: Optional[str],
    control_id: Optional[str],
    provenance: SourceProvenance,
) -> DocumentMetadata:
    return DocumentMetadata(
        title=title or filename,
        tags=tags or [],
        framework=framework,
        clause_id=clause_id,
        control_id=control_id,
        **provenance.model_dump(),
    )


async def _finalize_document_node(
    *,
    document_id: str,
    engagement_id: str,
    filename: str,
    doc_type: str,
    jurisdiction: Optional[str],
    title: Optional[str],
    provenance: SourceProvenance,
) -> None:
    """Create the Neo4j Document node, then retire older versions of the instrument.

    A sourced law that is re-published (amended) keeps its canonical_id; the
    new document becomes the active one and the old version and its chunks are
    marked superseded so default retrieval stops citing outdated text.
    """
    await neo4j_store.upsert_document_node(
        document_id=document_id,
        engagement_id=engagement_id,
        filename=filename,
        doc_type=doc_type,
        jurisdiction=jurisdiction,
        document_status=provenance.document_status.value,
        provenance={**provenance.model_dump(mode="json"), "title": title or filename},
    )
    if provenance.canonical_id and provenance.document_status == DocumentStatus.ACTIVE:
        superseded = await neo4j_store.supersede_previous_versions(
            document_id, provenance.canonical_id, jurisdiction
        )
        if superseded:
            await document_store.set_lifecycle_status(
                superseded, DocumentStatus.SUPERSEDED.value
            )
            logger.info(
                "Document %s (%s) supersedes %s",
                document_id,
                provenance.canonical_id,
                ", ".join(superseded),
            )


# ------------------------------------------------------------------
# Stage 1: Process (convert + chunk + embed + store chunks)
# ------------------------------------------------------------------

async def run_ingestion_pipeline(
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
) -> dict:
    """Run the full ingestion pipeline for a single document (synchronous).

    Steps:
        1. Upload raw file to S3
        2. Create document record in MongoDB
        3. Convert document via Docling
        4. Chunk via HybridChunker
        5. Generate embeddings
        6. Upsert chunks to Neo4j (vector + fulltext)
        7. Store chunks in MongoDB
        8. Create Document node in Neo4j and link chunks

    Returns:
        Dict with job_id, document_id, status, and stats.
    """
    job_id = str(uuid.uuid4())
    document_id = str(uuid.uuid4())
    started_at = datetime.now(UTC)
    # Resolve scope first: dedup, storage key and graph nodes must all use it.
    engagement_id = resolve_engagement_id(engagement_id, corpus_scope)
    jurisdiction = normalize_jurisdiction(jurisdiction)
    provenance = _parse_provenance(source_metadata)

    await document_store.create_job({
        "job_id": job_id,
        "document_id": document_id,
        "filename": filename,
        "status": ProcessingStatus.PROCESSING,
        "started_at": started_at,
        "chunks_created": 0,
        "entities_extracted": 0,
    })

    try:
        content_hash = hashlib.sha256(file_data).hexdigest()

        existing = await document_store.get_document_by_hash(content_hash, engagement_id)
        if existing:
            await document_store.update_job(
                job_id,
                status=ProcessingStatus.COMPLETED,
                completed_at=datetime.now(UTC),
                message=f"Duplicate of document {existing.get('_id')}",
            )
            return {
                "job_id": job_id,
                "document_id": str(existing.get("_id")),
                "status": "duplicate",
                "message": "Document already ingested",
            }

        s3_key = f"{engagement_id}/{document_id}/{filename}"
        object_store.upload_file(s3_key, file_data, content_type)

        doc_record = DocumentRecord(
            _id=document_id,
            engagement_id=engagement_id,
            source_system=source_system,
            source_path=s3_key,
            filename=filename,
            mime_type=content_type,
            file_size=len(file_data),
            doc_type=doc_type,
            corpus_scope=corpus_scope,
            confidentiality_level=confidentiality_level,
            metadata=_build_metadata(
                title=title,
                filename=filename,
                tags=tags,
                framework=framework,
                clause_id=clause_id,
                control_id=control_id,
                provenance=provenance,
            ),
            acl=DocumentACL(engagement_ids=[engagement_id]),
            processing_status=ProcessingStatus.PROCESSING,
            content_hash=content_hash,
        )
        await document_store.insert_document(doc_record.model_dump(by_alias=True))

        docling_data, suffix = docling_input(file_data, filename)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(docling_data)
            tmp.flush()
            docling_doc = await asyncio.to_thread(
                convert_document,
                tmp.name,
                converter=_get_converter(needs_ocr(file_data, filename)),
            )

        try:
            docling_json = docling_doc.model_dump() if hasattr(docling_doc, "model_dump") else None
        except Exception:
            docling_json = None
        if docling_json:
            await document_store.update_document_status(
                document_id, ProcessingStatus.PROCESSING, docling_json=docling_json
            )

        chunk_dicts = await asyncio.to_thread(chunk_document, docling_doc)
        for c in chunk_dicts:
            c["content"], _ = sanitize_text(c["content"], source_id=document_id)

        if not chunk_dicts:
            await document_store.update_document_status(document_id, ProcessingStatus.FAILED)
            await document_store.update_job(
                job_id,
                status=ProcessingStatus.FAILED,
                completed_at=datetime.now(UTC),
                error="No chunks produced from document",
            )
            return {
                "job_id": job_id,
                "document_id": document_id,
                "status": "failed",
                "message": "No chunks produced",
            }

        texts = [c["content"] for c in chunk_dicts]
        embeddings = await embed_texts(texts)

        mongo_chunks = []
        neo4j_chunks = []
        for idx, (chunk_dict, embedding) in enumerate(zip(chunk_dicts, embeddings)):
            chunk_id = str(uuid.uuid4())
            meta = chunk_dict.get("metadata", {})

            mongo_chunk = ChunkRecord(
                chunk_id=chunk_id,
                document_id=document_id,
                engagement_id=engagement_id,
                chunk_index=idx,
                content=chunk_dict["content"],
                content_preview=chunk_dict.get("content_preview", ""),
                token_count=len(chunk_dict["content"].split()),
                doc_type=doc_type,
                metadata=ChunkMetadata(
                    page_number=meta.get("page_number"),
                    section=meta.get("section"),
                    heading=meta.get("heading"),
                    heading_path=meta.get("heading_path", []),
                    bbox=meta.get("bbox"),
                ),
            )
            mongo_chunks.append(mongo_chunk.model_dump(by_alias=True))

            neo4j_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "engagement_id": engagement_id,
                "content": chunk_dict["content"],
                "content_preview": chunk_dict.get("content_preview", ""),
                "chunk_index": idx,
                "page_number": meta.get("page_number"),
                "section": meta.get("section"),
                "doc_type": doc_type,
                "embedding": embedding,
            })

        await document_store.insert_chunks(mongo_chunks)
        await neo4j_store.upsert_chunks_batch(neo4j_chunks)
        await _finalize_document_node(
            document_id=document_id,
            engagement_id=engagement_id,
            filename=filename,
            doc_type=doc_type,
            jurisdiction=jurisdiction,
            title=title,
            provenance=provenance,
        )

        await document_store.update_document_status(document_id, ProcessingStatus.COMPLETED)

        completed_at = datetime.now(UTC)
        await document_store.update_job(
            job_id,
            status=ProcessingStatus.COMPLETED,
            completed_at=completed_at,
            chunks_created=len(neo4j_chunks),
        )

        logger.info(
            "Ingestion complete: doc=%s, chunks=%d, time=%.1fs",
            document_id,
            len(neo4j_chunks),
            (completed_at - started_at).total_seconds(),
        )

        return {
            "job_id": job_id,
            "document_id": document_id,
            "status": "completed",
            "chunks_created": len(neo4j_chunks),
            "filename": filename,
        }

    except Exception as exc:
        logger.error("Ingestion failed for %s: %s", filename, exc, exc_info=True)
        await document_store.update_document_status(document_id, ProcessingStatus.FAILED)
        await document_store.update_job(
            job_id,
            status=ProcessingStatus.FAILED,
            completed_at=datetime.now(UTC),
            error=str(exc),
        )
        return {
            "job_id": job_id,
            "document_id": document_id,
            "status": "failed",
            "message": str(exc),
        }


def _chunk_id(document_id: str, index: int) -> str:
    """Stable chunk id, so a retried job overwrites (MERGE) the same nodes."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{document_id}:{index}"))


async def process_handler(payload: dict[str, Any]) -> None:
    """Stage 1: Convert document, chunk, embed, store chunks.

    Consumes from QUEUE_PROCESS.
    Publishes to QUEUE_EXTRACT with chunk info for entity extraction.
    """
    job_id = payload["job_id"]
    document_id = payload["document_id"]
    corpus_scope = payload.get("corpus_scope", "engagement")
    # Enforce the scope invariant here too: a global payload with a client
    # engagement id must still land in the global corpus.
    engagement_id = resolve_engagement_id(payload["engagement_id"], corpus_scope)
    s3_key = payload["s3_key"]
    filename = payload["filename"]
    doc_type = payload.get("doc_type", "other")
    confidentiality_level = payload.get("confidentiality_level", "internal")
    content_type = payload.get("content_type", "application/octet-stream")
    title = payload.get("title")
    tags = payload.get("tags", [])
    framework = payload.get("framework")
    clause_id = payload.get("clause_id")
    control_id = payload.get("control_id")
    source_system = payload.get("source_system", "upload")
    jurisdiction = normalize_jurisdiction(payload.get("jurisdiction"))
    provenance = _parse_provenance(payload.get("source_metadata"))
    skip_extraction = bool(payload.get("skip_extraction", False))

    logger.info("Stage 1 (process): job=%s, doc=%s, file=%s", job_id, document_id, filename)

    await document_store.update_job(
        job_id, status=ProcessingStatus.PROCESSING, stage="process"
    )

    # Download file from S3
    file_data = object_store.download_file(s3_key)
    content_hash = hashlib.sha256(file_data).hexdigest()

    # Check for duplicate (another completed document; never this job's own
    # record from an earlier, failed attempt)
    existing = await document_store.get_document_by_hash(
        content_hash, engagement_id, exclude_id=document_id
    )
    if existing:
        await document_store.update_job(
            job_id,
            status=ProcessingStatus.COMPLETED,
            completed_at=datetime.now(UTC),
            message=f"Duplicate of document {existing.get('_id')}",
        )
        logger.info("Duplicate detected: job=%s", job_id)
        return

    # Create document record in MongoDB
    doc_record = DocumentRecord(
        _id=document_id,
        engagement_id=engagement_id,
        source_system=source_system,
        source_path=s3_key,
        filename=filename,
        mime_type=content_type,
        file_size=len(file_data),
        doc_type=doc_type,
        corpus_scope=corpus_scope,
        confidentiality_level=confidentiality_level,
        metadata=_build_metadata(
            title=title,
            filename=filename,
            tags=tags,
            framework=framework,
            clause_id=clause_id,
            control_id=control_id,
            provenance=provenance,
        ),
        acl=DocumentACL(engagement_ids=[engagement_id]),
        processing_status=ProcessingStatus.PROCESSING,
        content_hash=content_hash,
    )
    # Upsert + chunk cleanup keep a retried job idempotent: no duplicate-key
    # error on the record, no second copy of chunks from a partial attempt.
    await document_store.upsert_document(doc_record.model_dump(by_alias=True))
    await document_store.delete_chunks(document_id)

    # Convert document via Docling
    docling_data, suffix = docling_input(file_data, filename)
    # Docling conversion and chunking are CPU-bound and can take minutes on a
    # long statute. Run them off the event loop: blocking it stopped RabbitMQ
    # heartbeats, the broker dropped the connection mid-job and the process
    # consumer died, stranding every queued document.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(docling_data)
        tmp.flush()
        docling_doc = await asyncio.to_thread(
            convert_document,
            tmp.name,
            converter=_get_converter(needs_ocr(file_data, filename)),
        )

    # Chunk
    chunk_dicts = await asyncio.to_thread(chunk_document, docling_doc)

    # Sanitize chunk content (ASI06 — prevent RAG poisoning)
    for c in chunk_dicts:
        c["content"], _ = sanitize_text(c["content"], source_id=document_id)

    if not chunk_dicts:
        await document_store.update_document_status(document_id, ProcessingStatus.FAILED)
        await document_store.update_job(
            job_id,
            status=ProcessingStatus.FAILED,
            completed_at=datetime.now(UTC),
            error="No chunks produced from document",
        )
        return

    # Embed
    texts = [c["content"] for c in chunk_dicts]
    embeddings = await embed_texts(texts)

    # Build and store chunks in MongoDB + Neo4j
    mongo_chunks = []
    neo4j_chunks = []
    chunk_infos = []  # For next stage

    for idx, (chunk_dict, embedding) in enumerate(zip(chunk_dicts, embeddings)):
        chunk_id = _chunk_id(document_id, idx)
        meta = chunk_dict.get("metadata", {})

        mongo_chunk = ChunkRecord(
            chunk_id=chunk_id,
            document_id=document_id,
            engagement_id=engagement_id,
            chunk_index=idx,
            content=chunk_dict["content"],
            content_preview=chunk_dict.get("content_preview", ""),
            token_count=len(chunk_dict["content"].split()),
            doc_type=doc_type,
            metadata=ChunkMetadata(
                page_number=meta.get("page_number"),
                section=meta.get("section"),
                heading=meta.get("heading"),
                heading_path=meta.get("heading_path", []),
                bbox=meta.get("bbox"),
            ),
        )
        mongo_chunks.append(mongo_chunk.model_dump(by_alias=True))

        neo4j_chunks.append({
            "chunk_id": chunk_id,
            "document_id": document_id,
            "engagement_id": engagement_id,
            "content": chunk_dict["content"],
            "content_preview": chunk_dict.get("content_preview", ""),
            "chunk_index": idx,
            "page_number": meta.get("page_number"),
            "section": meta.get("section"),
            "doc_type": doc_type,
            "embedding": embedding,
        })

        chunk_infos.append({
            "chunk_id": chunk_id,
            "content": chunk_dict["content"],
        })

    await document_store.insert_chunks(mongo_chunks)
    await neo4j_store.upsert_chunks_batch(neo4j_chunks)
    await _finalize_document_node(
        document_id=document_id,
        engagement_id=engagement_id,
        filename=filename,
        doc_type=doc_type,
        jurisdiction=jurisdiction,
        title=title,
        provenance=provenance,
    )

    extract = settings.entity_extraction_enabled and not skip_extraction

    # The chunks are now searchable (vector + fulltext), so the document is
    # ready to ask about. Entity extraction only enriches the knowledge graph
    # and takes one LLM call per chunk (minutes for a long document); users
    # used to wait for it before they could ask anything.
    await document_store.update_document_status(document_id, ProcessingStatus.COMPLETED)
    await document_store.update_job(
        job_id,
        status=ProcessingStatus.COMPLETED,
        chunks_created=len(neo4j_chunks),
        stage="graph_pending" if extract else "complete",
        completed_at=datetime.now(UTC),
    )

    logger.info(
        "Stage 1 done: job=%s, chunks=%d — searchable", job_id, len(neo4j_chunks)
    )

    if extract:
        await task_broker.publish(QUEUE_EXTRACT, {
            "job_id": job_id,
            "document_id": document_id,
            "engagement_id": engagement_id,
            "confidentiality_level": confidentiality_level,
            "jurisdiction": jurisdiction,
            "chunks": chunk_infos,
        })


# ------------------------------------------------------------------
# Stage 2: Extract (LLM entity/relationship extraction per chunk)
# ------------------------------------------------------------------

async def extract_handler(payload: dict[str, Any]) -> None:
    """Stage 2: Run LLM-based entity/relationship extraction on each chunk.

    Consumes from QUEUE_EXTRACT.
    Publishes to QUEUE_POSTPROCESS with extracted entities/relationships.
    """
    job_id = payload["job_id"]
    document_id = payload["document_id"]
    engagement_id = payload["engagement_id"]
    confidentiality_level = payload.get("confidentiality_level", "internal")
    jurisdiction = normalize_jurisdiction(payload.get("jurisdiction"))
    chunks = payload["chunks"]

    logger.info(
        "Stage 2 (extract): job=%s, doc=%s, chunks=%d",
        job_id, document_id, len(chunks),
    )

    await document_store.update_job(job_id, stage="extract")

    all_entities = []
    all_relationships = []
    # Several chunks at a time: one call per chunk, one after another, took
    # about 10 s per chunk (16 chunks = 2.5 minutes).
    limit = asyncio.Semaphore(max(1, settings.extraction_concurrency))

    async def extract_one(chunk_info: dict[str, Any]):
        chunk_id = chunk_info["chunk_id"]
        async with limit:
            # Security: circuit breaker for LLM calls (ASI08)
            if not llm_circuit_breaker.is_allowed():
                logger.warning(
                    "Circuit breaker OPEN — skipping entity extraction: job=%s, chunk=%s",
                    job_id, chunk_id,
                )
                return None
            try:
                result = await extract_entities_and_relationships(
                    chunk_text=chunk_info["content"],
                    chunk_id=chunk_id,
                    document_id=document_id,
                    engagement_id=engagement_id,
                    confidentiality_level=confidentiality_level,
                )
                llm_circuit_breaker.record_success()
                return result
            except Exception as exc:
                llm_circuit_breaker.record_failure()
                logger.warning(
                    "LLM extraction failed (circuit breaker recorded): job=%s, chunk=%s, error=%s",
                    job_id, chunk_id, exc,
                )
                return None

    for result in await asyncio.gather(*(extract_one(c) for c in chunks)):
        if result is None:
            continue
        all_entities.extend(entity.model_dump() for entity in result.entities)
        all_relationships.extend(rel.model_dump() for rel in result.relationships)

    # Store entities and relationships in Neo4j
    if all_entities:
        entity_dicts = []
        for ent in all_entities:
            entity_dicts.append({
                "entity_id": ent["entity_id"],
                "name": ent["name"],
                "type": ent["type"],
                "engagement_id": ent["engagement_id"],
                "jurisdiction": jurisdiction,
                "description": ent["description"],
                "source_chunk_ids": ent["source_chunk_ids"],
                "source_document_ids": ent["source_document_ids"],
                "extraction_model": ent["extraction_model"],
                "schema_version": ent.get("schema_version", "1.0"),
                "confidentiality_level": ent.get("confidentiality_level", "internal"),
                "embedding": ent.get("embedding", []),
            })
        await neo4j_store.upsert_entities_batch(entity_dicts)

    for rel in all_relationships:
        await neo4j_store.upsert_relationship(rel)

    # Create MENTIONED_IN links: entity → chunk
    entity_chunk_map: dict[str, list[str]] = {}
    for ent in all_entities:
        eid = ent["entity_id"]
        for cid in ent["source_chunk_ids"]:
            entity_chunk_map.setdefault(eid, []).append(cid)

    for entity_id, chunk_ids in entity_chunk_map.items():
        await neo4j_store.create_entity_chunk_links(entity_id, chunk_ids)

    await document_store.update_job(
        job_id,
        entities_extracted=len(all_entities),
        stage="extract_done",
    )

    logger.info(
        "Stage 2 done: job=%s, entities=%d, relationships=%d",
        job_id, len(all_entities), len(all_relationships),
    )

    # Publish to Stage 3 (postprocess)
    entity_ids = [e["entity_id"] for e in all_entities]
    await task_broker.publish(QUEUE_POSTPROCESS, {
        "job_id": job_id,
        "document_id": document_id,
        "engagement_id": engagement_id,
        "entity_ids": entity_ids,
        "entity_data": [
            {"entity_id": e["entity_id"], "name": e["name"], "description": e["description"]}
            for e in all_entities
        ],
    })


# ------------------------------------------------------------------
# Stage 3: Postprocess (entity embeddings + dedup)
# ------------------------------------------------------------------

async def postprocess_handler(payload: dict[str, Any]) -> None:
    """Stage 3: Generate entity embeddings, run deduplication.

    Consumes from QUEUE_POSTPROCESS.
    Marks the job as complete.
    """
    job_id = payload["job_id"]
    document_id = payload["document_id"]
    engagement_id = payload["engagement_id"]
    entity_data = payload.get("entity_data", [])

    logger.info(
        "Stage 3 (postprocess): job=%s, doc=%s, entities=%d",
        job_id, document_id, len(entity_data),
    )

    await document_store.update_job(job_id, stage="postprocess")

    # Generate entity embeddings if enabled
    if settings.entity_embedding_enabled and entity_data:
        texts = [
            f"{e['name']}: {e['description']}" if e.get("description") else e["name"]
            for e in entity_data
        ]
        embeddings = await embed_texts(texts)

        # Set only the embedding. A full upsert here used to overwrite each
        # entity's type, provenance and confidentiality with blanks.
        await neo4j_store.set_entity_embeddings([
            {"entity_id": ent["entity_id"], "embedding": embedding}
            for ent, embedding in zip(entity_data, embeddings)
        ])

        logger.info("Generated embeddings for %d entities", len(entity_data))

    # Deduplicate entities within the engagement
    merged = await neo4j_store.deduplicate_entities(engagement_id)
    if merged:
        logger.info("Deduplicated %d entity pairs in engagement %s", merged, engagement_id)

    # Mark document and job as complete
    await document_store.update_document_status(document_id, ProcessingStatus.COMPLETED)
    await document_store.update_job(
        job_id,
        status=ProcessingStatus.COMPLETED,
        completed_at=datetime.now(UTC),
        stage="complete",
    )

    logger.info("Stage 3 done: job=%s — ingestion complete", job_id)


# ------------------------------------------------------------------
# Dead-letter hook
# ------------------------------------------------------------------

async def mark_job_dead_lettered(
    queue_name: str, payload: Optional[dict[str, Any]], exc: BaseException
) -> None:
    """Record a message that exhausted its retries so pollers stop waiting.

    A stage-1 failure means nothing was indexed: job and document FAILED.
    A stage-2/3 failure happens after the chunks are stored and searchable,
    so the document is COMPLETED and the job carries the enrichment error.
    """
    if not payload or "job_id" not in payload:
        return
    job_id = payload["job_id"]
    document_id = payload.get("document_id")
    error = f"{type(exc).__name__}: {exc}"[:500]
    now = datetime.now(UTC)

    if queue_name == QUEUE_PROCESS:
        if document_id:
            await document_store.update_document_status(
                document_id, ProcessingStatus.FAILED, error=error
            )
        await document_store.update_job(
            job_id, status=ProcessingStatus.FAILED, error=error, completed_at=now
        )
        return

    stage = "extract" if queue_name == QUEUE_EXTRACT else "postprocess"
    if document_id:
        await document_store.update_document_status(document_id, ProcessingStatus.COMPLETED)
    await document_store.update_job(
        job_id,
        status=ProcessingStatus.COMPLETED,
        stage=f"{stage}_failed",
        error=f"Indexed and searchable; {stage} stage failed: {error}",
        completed_at=now,
    )
