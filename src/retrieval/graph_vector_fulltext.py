"""Graph + Vector + Fulltext hybrid retrieval.

Combines vector KNN, fulltext keyword search, and graph expansion
into a single merged result set. Matches the llm-graph-builder
`graph_vector_fulltext` chat mode.
"""

import logging
import time
from typing import Optional

from src.ingestion.embedder import embed_query
from src.models.retrieval import DateRangeFilter, RelatedEntity, RetrievedChunk
from src.stores.neo4j_store import neo4j_store

logger = logging.getLogger(__name__)


async def graph_vector_fulltext_search(
    query: str,
    engagement_id: str,
    top_k: int = 10,
    doc_types: Optional[list[str]] = None,
    date_range: Optional[DateRangeFilter] = None,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
) -> tuple[list[RetrievedChunk], float]:
    """Full hybrid retrieval: vector ∪ fulltext → graph expansion.

    Args:
        query: The user query text.
        engagement_id: Engagement scope filter.
        top_k: Number of results to return.
        doc_types: Optional doc_type filter.

    Returns:
        Tuple of (list of RetrievedChunk, latency_ms).
    """
    start = time.time()

    query_embedding = await embed_query(query)

    records = await neo4j_store.graph_vector_fulltext_search(
        query_embedding=query_embedding,
        query_text=query,
        engagement_id=engagement_id,
        top_k=top_k,
        doc_types=doc_types,
        date_start=date_range.start if date_range else None,
        date_end=date_range.end if date_range else None,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
    )

    chunks = _parse_records(records)
    latency_ms = (time.time() - start) * 1000

    logger.info(
        "Graph+Vector+Fulltext search: %d results in %.1fms",
        len(chunks), latency_ms,
    )
    return chunks, latency_ms


def _parse_records(records: list[dict]) -> list[RetrievedChunk]:
    """Parse Neo4j hybrid records into RetrievedChunk models."""
    chunks = []
    for record in records:
        chunk_node = record.get("chunk", {})
        doc_node = record.get("doc") or {}
        score = record.get("score", 0.0)
        raw_entities = record.get("entities", [])
        raw_related = record.get("related_entities", [])

        if not chunk_node:
            continue

        entities = []
        for ent in raw_entities:
            if ent:
                entities.append(RelatedEntity(
                    name=ent.get("name", ""),
                    type=ent.get("type", ""),
                ))

        related_entities = []
        for rel in raw_related:
            rel_ent = rel.get("entity") or {}
            if rel_ent:
                related_entities.append(RelatedEntity(
                    name=rel_ent.get("name", ""),
                    type=rel_ent.get("type", ""),
                    relationship=rel.get("relationship", ""),
                ))

        chunks.append(RetrievedChunk(
            chunk_id=chunk_node.get("id", ""),
            content=chunk_node.get("content", ""),
            score=score,
            engagement_id=chunk_node.get("engagement_id", "") or "",
            document_id=chunk_node.get("document_id", ""),
            document_name=doc_node.get("filename", "") if doc_node else "",
            source_url=(doc_node or {}).get("source_url"),
            page_number=chunk_node.get("page_number"),
            section=chunk_node.get("section"),
            doc_type=chunk_node.get("doc_type", ""),
            entities=entities,
            related_entities=related_entities,
        ))

    return chunks
