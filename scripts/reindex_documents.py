"""Re-run ingestion stage 1 for documents that are already indexed.

Use after a change to conversion, chunking or embedding (for example the
2026-12-05 fix that restored section headings and page numbers). Each
document is re-read from object storage and re-chunked under the same
document id; chunk ids are stable, so citations, entity links and the API's
document records stay valid. Entity extraction is skipped (the knowledge
graph is kept as is) unless --extract is given.

Usage (from audit-rag-engine/, worker running):
    .venv/bin/python scripts/reindex_documents.py --all
    .venv/bin/python scripts/reindex_documents.py --engagement <id> [--engagement <id>]
    .venv/bin/python scripts/reindex_documents.py --document <id> --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.task_broker import QUEUE_PROCESS, task_broker  # noqa: E402
from src.models.document import ProcessingStatus, SourceProvenance  # noqa: E402
from src.stores.document_store import document_store  # noqa: E402
from src.stores.neo4j_store import neo4j_store  # noqa: E402

PROVENANCE_FIELDS = set(SourceProvenance.model_fields)


async def _jurisdiction(document_id: str) -> str | None:
    async with neo4j_store.driver.session() as session:
        result = await session.run(
            "MATCH (d:Document {id: $id}) RETURN d.jurisdiction AS j", id=document_id
        )
        record = await result.single()
    return record["j"] if record else None


def build_payload(
    doc: dict[str, Any], jurisdiction: str | None, *, extract: bool
) -> dict[str, Any]:
    """The QUEUE_PROCESS payload enqueue_document would have sent for this document."""
    meta = doc.get("metadata") or {}
    provenance = {k: meta[k] for k in PROVENANCE_FIELDS if meta.get(k) not in (None, "", {}, [])}
    return {
        "job_id": str(uuid.uuid4()),
        "document_id": doc["_id"],
        "engagement_id": doc["engagement_id"],
        "s3_key": doc["source_path"],
        "filename": doc["filename"],
        "doc_type": doc.get("doc_type", "other"),
        "corpus_scope": doc.get("corpus_scope", "engagement"),
        "confidentiality_level": doc.get("confidentiality_level", "internal"),
        "source_system": doc.get("source_system", "upload"),
        "title": meta.get("title"),
        "tags": meta.get("tags") or [],
        "framework": meta.get("framework"),
        "clause_id": meta.get("clause_id"),
        "control_id": meta.get("control_id"),
        "content_type": doc.get("mime_type") or "application/octet-stream",
        "jurisdiction": jurisdiction,
        "source_metadata": SourceProvenance.model_validate(provenance).model_dump(mode="json")
        if provenance
        else None,
        "skip_extraction": not extract,
    }


async def main(args: argparse.Namespace) -> int:
    query: dict[str, Any] = {"processing_status": ProcessingStatus.COMPLETED.value}
    if args.document:
        query["_id"] = {"$in": args.document}
    elif args.engagement:
        query["engagement_id"] = {"$in": args.engagement}
    elif not args.all:
        print("Choose --all, --engagement or --document.")
        return 2

    await document_store.connect()
    await neo4j_store.connect()
    if not args.dry_run:
        await task_broker.connect()
    try:
        docs = await document_store.db["documents"].find(query).to_list(length=None)
        queued = 0
        for doc in docs:
            if not doc.get("source_path"):
                print(f"skip {doc['_id']} ({doc.get('filename')}): no stored original")
                continue
            payload = build_payload(doc, await _jurisdiction(doc["_id"]), extract=args.extract)
            print(f"{'would queue' if args.dry_run else 'queue'} {doc['filename']}")
            if args.dry_run:
                continue
            await document_store.create_job(
                {
                    "job_id": payload["job_id"],
                    "document_id": payload["document_id"],
                    "engagement_id": payload["engagement_id"],
                    "s3_key": payload["s3_key"],
                    "filename": payload["filename"],
                    "status": ProcessingStatus.PENDING,
                    "started_at": datetime.now(UTC),
                    "chunks_created": 0,
                    "entities_extracted": 0,
                    "stage": "queued",
                    "reindex": True,
                }
            )
            await task_broker.publish(QUEUE_PROCESS, payload)
            queued += 1
        print(f"{queued} of {len(docs)} documents queued for re-indexing")
    finally:
        if not args.dry_run:
            await task_broker.close()
        await neo4j_store.close()
        await document_store.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--all", action="store_true", help="every completed document")
    scope.add_argument("--engagement", action="append", help="engagement id (repeatable)")
    scope.add_argument("--document", action="append", help="engine document id (repeatable)")
    parser.add_argument("--extract", action="store_true", help="also re-run entity extraction")
    parser.add_argument("--dry-run", action="store_true")
    sys.exit(asyncio.run(main(parser.parse_args())))
