"""Neo4j retrieval query operations (vector, fulltext, graph, hybrid)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from src.config import settings

if TYPE_CHECKING:
    from neo4j import AsyncDriver

logger = logging.getLogger(__name__)


def _engagement_scope(engagement_id: str, *, include_global: bool = True) -> list[str]:
    """Build the engagement scope list for retrieval queries.

    When *include_global* is True (default), the reserved global engagement id
    is appended so shared/public corpus chunks are searched alongside the
    client's engagement. Set *include_global* to False to restrict hits to the
    requested engagement only (still returns ``[global]`` unchanged when the
    client scope is already the global engagement).
    """
    if engagement_id == settings.global_engagement_id:
        return [engagement_id]
    scope = [engagement_id]
    if include_global:
        scope.append(settings.global_engagement_id)
    return scope


def _chunk_scope_where(
    engagement_id: str,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
    chunk_alias: str = "chunk",
    doc_alias: str = "doc",
) -> tuple[str, dict[str, Any], bool]:
    """Build chunk scope WHERE clause and params.

    Only active chunks are returned: sourced laws that were superseded by a
    newer version, or repealed upstream, drop out of default retrieval.

    Returns (where_clause, params, needs_document_match).
    *needs_document_match* is True when the caller must OPTIONAL/MATCH Document before WHERE.
    """
    where, params, needs_doc = _engagement_scope_clause(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
        chunk_alias=chunk_alias,
        doc_alias=doc_alias,
    )
    active = f"coalesce({chunk_alias}.document_status, 'active') = 'active'"
    return f"{where} AND {active}", params, needs_doc


def _engagement_scope_clause(
    engagement_id: str,
    *,
    include_global: bool,
    global_document_ids: Optional[list[str]],
    jurisdictions: Optional[list[str]],
    chunk_alias: str,
    doc_alias: str,
) -> tuple[str, dict[str, Any], bool]:
    """Engagement / global / jurisdiction part of the chunk scope."""
    params: dict[str, Any] = {}
    gid = settings.global_engagement_id
    doc_ids = [d for d in (global_document_ids or []) if d]
    juris = [j for j in (jurisdictions or []) if j]

    if engagement_id == gid:
        params["scope_eid"] = gid
        parts = [f"{chunk_alias}.engagement_id = $scope_eid"]
        if doc_ids:
            parts.append(f"{chunk_alias}.document_id IN $global_document_ids")
            params["global_document_ids"] = doc_ids
        if juris:
            parts.append(f"{doc_alias}.jurisdiction IN $jurisdictions")
            params["jurisdictions"] = juris
        return "WHERE " + " AND ".join(parts), params, bool(juris)

    params["scope_eid"] = engagement_id
    engagement_only = f"{chunk_alias}.engagement_id = $scope_eid"

    if not include_global:
        return f"WHERE {engagement_only}", params, False

    if doc_ids:
        params["scope_gid"] = gid
        params["global_document_ids"] = doc_ids
        clause = (
            f"WHERE ({engagement_only} OR "
            f"({chunk_alias}.engagement_id = $scope_gid AND "
            f"{chunk_alias}.document_id IN $global_document_ids))"
        )
        return clause, params, False

    if juris:
        params["scope_gid"] = gid
        params["jurisdictions"] = juris
        clause = (
            f"WHERE ({engagement_only} OR "
            f"({chunk_alias}.engagement_id = $scope_gid AND "
            f"{doc_alias}.jurisdiction IN $jurisdictions))"
        )
        return clause, params, True

    params["engagement_ids"] = _engagement_scope(engagement_id, include_global=True)
    return f"WHERE {chunk_alias}.engagement_id IN $engagement_ids", params, False


def _chunk_scope_predicate(
    engagement_id: str,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
    chunk_alias: str = "chunk",
    doc_alias: str = "doc",
) -> tuple[str, dict[str, Any], bool]:
    """Return scope as a bare predicate (no leading WHERE) for embedding in larger queries."""
    where, params, needs_doc = _chunk_scope_where(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
        chunk_alias=chunk_alias,
        doc_alias=doc_alias,
    )
    return where.removeprefix("WHERE "), params, needs_doc


def _to_utc_zoned_iso(dt: datetime) -> str:
    """Format *dt* as ISO-8601 with explicit UTC offset for Neo4j `datetime($s)`.

    Chunk `created_at` is written with Cypher `datetime()` (zoned instant). Naive
    Python datetimes and `isoformat()` strings without offset make Neo4j parse
    `datetime($s)` as LOCAL DATETIME, which is not comparable to zoned properties.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    iso = dt.isoformat(timespec="microseconds")
    if iso.endswith("+00:00"):
        return iso[:-6] + "Z"
    if iso.endswith("-00:00"):
        return iso[:-6] + "Z"
    return iso


def _date_range_clause(
    node_alias: str,
    start: Optional[datetime],
    end: Optional[datetime],
    params: dict[str, Any],
) -> str:
    """Build Cypher WHERE fragments for a date-range filter on created_at.

    Mutates *params* to inject $dr_start / $dr_end as zoned ISO strings (UTC `Z`).
    Returns an AND-prefixed clause (empty string when no filter).
    """
    parts: list[str] = []
    if start is not None:
        params["dr_start"] = _to_utc_zoned_iso(start)
        parts.append(f"{node_alias}.created_at >= datetime($dr_start)")
    if end is not None:
        params["dr_end"] = _to_utc_zoned_iso(end)
        parts.append(f"{node_alias}.created_at <= datetime($dr_end)")
    if not parts:
        return ""
    return " AND " + " AND ".join(parts)


def _vector_k_params(top_k: int) -> dict[str, Any]:
    """Params for vector index queries: final size, candidate pool, score floor.

    ``db.index.vector.queryNodes`` returns the nearest nodes across every
    engagement and the global corpus. Scope filters run after it and can only
    remove rows, so asking the index for exactly ``top_k`` lets other scopes
    crowd out the caller's own chunks. Ask for ``candidate_k`` instead, filter,
    then ``LIMIT $top_k``.
    """
    candidate_k = max(
        top_k,
        min(top_k * settings.vector_candidate_multiplier, settings.vector_candidate_cap),
    )
    return {
        "top_k": top_k,
        "candidate_k": candidate_k,
        "min_vector_score": settings.retrieval_min_vector_score,
    }


# ------------------------------------------------------------------
# Vector search
# ------------------------------------------------------------------
#
# Scope predicates that reference ``doc`` (jurisdiction filters) must run in a
# ``WITH ... WHERE`` after the OPTIONAL MATCH on Document. A WHERE attached to
# an OPTIONAL MATCH only nulls the optional variables; the row survives, which
# would let other engagements' chunks through with ``doc = null``.


async def vector_search(
    driver: AsyncDriver,
    query_embedding: list[float],
    engagement_id: str,
    top_k: int = 10,
    doc_types: Optional[list[str]] = None,
    date_start: Optional[datetime] = None,
    date_end: Optional[datetime] = None,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Vector similarity search over chunk embeddings."""
    params: dict[str, Any] = {
        "query_embedding": query_embedding,
        **_vector_k_params(top_k),
    }
    scope_where, scope_params, needs_doc = _chunk_scope_where(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
    )
    params.update(scope_params)
    where_clause = scope_where
    if doc_types:
        where_clause += " AND chunk.doc_type IN $doc_types"
        params["doc_types"] = doc_types
    where_clause += _date_range_clause("chunk", date_start, date_end, params)
    where_clause += " AND score >= $min_vector_score"

    if needs_doc:
        query = f"""
    CALL db.index.vector.queryNodes('chunk_embeddings', $candidate_k, $query_embedding)
    YIELD node AS chunk, score
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    WITH chunk, score, doc
    {where_clause}
    RETURN chunk, score, doc
    ORDER BY score DESC
    LIMIT $top_k
    """
    else:
        query = f"""
    CALL db.index.vector.queryNodes('chunk_embeddings', $candidate_k, $query_embedding)
    YIELD node AS chunk, score
    {where_clause}
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    RETURN chunk, score, doc
    ORDER BY score DESC
    LIMIT $top_k
    """

    async with driver.session() as session:
        result = await session.run(query, **params)
        return [record.data() async for record in result]


# ------------------------------------------------------------------
# Fulltext search
# ------------------------------------------------------------------


async def fulltext_search(
    driver: AsyncDriver,
    query_text: str,
    engagement_id: str,
    top_k: int = 10,
    doc_types: Optional[list[str]] = None,
    date_start: Optional[datetime] = None,
    date_end: Optional[datetime] = None,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Fulltext (keyword) search over chunk content."""
    params: dict[str, Any] = {
        "query_text": query_text,
        "top_k": top_k,
    }
    scope_where, scope_params, needs_doc = _chunk_scope_where(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
    )
    params.update(scope_params)
    where_clause = scope_where
    if doc_types:
        where_clause += " AND chunk.doc_type IN $doc_types"
        params["doc_types"] = doc_types
    where_clause += _date_range_clause("chunk", date_start, date_end, params)

    if needs_doc:
        query = f"""
    CALL db.index.fulltext.queryNodes('chunk_fulltext', $query_text)
    YIELD node AS chunk, score
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    WITH chunk, score, doc
    {where_clause}
    RETURN chunk, score, doc
    ORDER BY score DESC
    LIMIT $top_k
    """
    else:
        query = f"""
    CALL db.index.fulltext.queryNodes('chunk_fulltext', $query_text)
    YIELD node AS chunk, score
    {where_clause}
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    RETURN chunk, score, doc
    ORDER BY score DESC
    LIMIT $top_k
    """

    async with driver.session() as session:
        result = await session.run(query, **params)
        return [record.data() async for record in result]


# ------------------------------------------------------------------
# Graph traversal
# ------------------------------------------------------------------


async def graph_search(
    driver: AsyncDriver,
    search_term: str,
    engagement_id: str,
    depth: int = 2,
    top_k: int = 10,
    date_start: Optional[datetime] = None,
    date_end: Optional[datetime] = None,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Graph traversal: find entities and related chunks."""
    params: dict[str, Any] = {
        "search_term": search_term,
        "engagement_ids": _engagement_scope(engagement_id, include_global=include_global),
        "top_k": top_k,
    }
    chunk_date_filter = _date_range_clause("chunk", date_start, date_end, params)

    scope_pred, scope_params, _ = _chunk_scope_predicate(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
    )
    params.update(scope_params)

    # Preserve entities with no MENTIONED_IN chunks (chunk is null); when a chunk
    # does exist, gate it on the scope predicate + optional date filter so global
    # chunks outside the requested jurisdiction/doc-id set are dropped.
    chunk_where = (
        f"WHERE chunk IS NULL OR "
        f"(chunk IS NOT NULL AND ({scope_pred}){chunk_date_filter})"
    )

    query = f"""
    CALL db.index.fulltext.queryNodes('entity_fulltext', $search_term)
    YIELD node AS entity, score
    WHERE entity.engagement_id IN $engagement_ids
    WITH entity, score
    ORDER BY score DESC
    LIMIT $top_k
    OPTIONAL MATCH (entity)-[:MENTIONED_IN]->(chunk:Chunk)
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    WITH entity, score, chunk, doc
    {chunk_where}
    OPTIONAL MATCH (entity)-[rel:RELATES_TO]-(related:Entity)
    RETURN entity, score,
           collect(DISTINCT {{chunk: chunk, doc: doc}}) AS chunk_docs,
           collect(DISTINCT {{entity: related, relationship: type(rel)}}) AS related_entities
    """
    async with driver.session() as session:
        result = await session.run(query, **params)
        return [record.data() async for record in result]


# ------------------------------------------------------------------
# Entity vector search
# ------------------------------------------------------------------


async def entity_vector_search(
    driver: AsyncDriver,
    query_embedding: list[float],
    engagement_id: str,
    top_k: int = 10,
    entity_types: Optional[list[str]] = None,
    date_start: Optional[datetime] = None,
    date_end: Optional[datetime] = None,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """KNN search over entity embeddings, expand to linked chunks."""
    params: dict[str, Any] = {
        "query_embedding": query_embedding,
        "engagement_ids": _engagement_scope(engagement_id, include_global=include_global),
        **_vector_k_params(top_k),
    }
    where_clause = (
        "WHERE entity.engagement_id IN $engagement_ids AND score >= $min_vector_score"
    )
    if entity_types:
        where_clause += " AND entity.type IN $entity_types"
        params["entity_types"] = entity_types

    chunk_date_filter = _date_range_clause("chunk", date_start, date_end, params)

    scope_pred, scope_params, _ = _chunk_scope_predicate(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
    )
    params.update(scope_params)

    chunk_where = (
        f"WHERE chunk IS NULL OR "
        f"(chunk IS NOT NULL AND ({scope_pred}){chunk_date_filter})"
    )

    query = f"""
    CALL db.index.vector.queryNodes('entity_embeddings', $candidate_k, $query_embedding)
    YIELD node AS entity, score
    {where_clause}
    WITH entity, score
    ORDER BY score DESC
    LIMIT $top_k
    OPTIONAL MATCH (entity)-[:MENTIONED_IN]->(chunk:Chunk)
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    WITH entity, score, chunk, doc
    {chunk_where}
    OPTIONAL MATCH (entity)-[rel:RELATES_TO]-(related:Entity)
    RETURN entity, score,
           collect(DISTINCT {{chunk: chunk, doc: doc}}) AS chunk_docs,
           collect(DISTINCT {{entity: related, relationship: type(rel)}}) AS related_entities
    """

    async with driver.session() as session:
        result = await session.run(query, **params)
        return [record.data() async for record in result]


# ------------------------------------------------------------------
# Hybrid (V + K + G)
# ------------------------------------------------------------------


async def hybrid_search(
    driver: AsyncDriver,
    query_embedding: list[float],
    query_text: str,
    engagement_id: str,
    top_k: int = 10,
    doc_types: Optional[list[str]] = None,
    date_start: Optional[datetime] = None,
    date_end: Optional[datetime] = None,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Full hybrid retrieval: vector + fulltext + graph expansion."""
    params: dict[str, Any] = {
        "query_embedding": query_embedding,
        **_vector_k_params(top_k),
    }
    scope_where, scope_params, needs_doc = _chunk_scope_where(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
    )
    params.update(scope_params)
    where_clause = scope_where
    if doc_types:
        where_clause += " AND chunk.doc_type IN $doc_types"
        params["doc_types"] = doc_types
    where_clause += _date_range_clause("chunk", date_start, date_end, params)
    where_clause += " AND score >= $min_vector_score"

    if needs_doc:
        query = f"""
    CALL db.index.vector.queryNodes('chunk_embeddings', $candidate_k, $query_embedding)
    YIELD node AS chunk, score
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    WITH chunk, score, doc
    {where_clause}
    OPTIONAL MATCH (entity:Entity)-[:MENTIONED_IN]->(chunk)
    OPTIONAL MATCH (entity)-[rel:RELATES_TO]-(related:Entity)
    RETURN chunk, score, doc,
           collect(DISTINCT entity) AS entities,
           collect(DISTINCT {{entity: related, relationship: type(rel)}}) AS related_entities
    ORDER BY score DESC
    LIMIT $top_k
    """
    else:
        query = f"""
    CALL db.index.vector.queryNodes('chunk_embeddings', $candidate_k, $query_embedding)
    YIELD node AS chunk, score
    {where_clause}
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    OPTIONAL MATCH (entity:Entity)-[:MENTIONED_IN]->(chunk)
    OPTIONAL MATCH (entity)-[rel:RELATES_TO]-(related:Entity)
    RETURN chunk, score, doc,
           collect(DISTINCT entity) AS entities,
           collect(DISTINCT {{entity: related, relationship: type(rel)}}) AS related_entities
    ORDER BY score DESC
    LIMIT $top_k
    """

    async with driver.session() as session:
        result = await session.run(query, **params)
        return [record.data() async for record in result]


# ------------------------------------------------------------------
# Graph + Vector + Fulltext (full hybrid)
# ------------------------------------------------------------------


async def graph_vector_fulltext_search(
    driver: AsyncDriver,
    query_embedding: list[float],
    query_text: str,
    engagement_id: str,
    top_k: int = 10,
    doc_types: Optional[list[str]] = None,
    date_start: Optional[datetime] = None,
    date_end: Optional[datetime] = None,
    *,
    include_global: bool = True,
    global_document_ids: Optional[list[str]] = None,
    jurisdictions: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Full hybrid: vector KNN + fulltext hits -> graph expansion.

    Combines vector similarity, keyword matching, and graph traversal
    into a single merged result set.
    """
    params: dict[str, Any] = {
        "query_embedding": query_embedding,
        "query_text": query_text,
        **_vector_k_params(top_k),
    }
    scope_pred, scope_params, needs_doc = _chunk_scope_predicate(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
    )
    ft_scope_pred, _, _ = _chunk_scope_predicate(
        engagement_id,
        include_global=include_global,
        global_document_ids=global_document_ids,
        jurisdictions=jurisdictions,
        chunk_alias="ft_chunk",
        doc_alias="ft_doc",
    )
    params.update(scope_params)
    where_filter = ""
    if doc_types:
        where_filter += " AND chunk.doc_type IN $doc_types"
        params["doc_types"] = doc_types
    where_filter += _date_range_clause("chunk", date_start, date_end, params)
    ft_where_filter = where_filter.replace("chunk.", "ft_chunk.")

    vector_where = f"WHERE {scope_pred}{where_filter} AND score >= $min_vector_score"
    ft_where = f"WHERE {ft_scope_pred}{ft_where_filter}"
    if needs_doc:
        vector_scope = f"""
        OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
        WITH chunk, score, doc
        {vector_where}"""
        ft_scope = f"""
        OPTIONAL MATCH (ft_chunk)-[:BELONGS_TO]->(ft_doc:Document)
        WITH ft_chunk, ft_score, ft_doc
        {ft_where}"""
    else:
        vector_scope = vector_where
        ft_scope = ft_where

    # Each branch runs in its own subquery so it always yields exactly one row
    # (a possibly empty list). Chained top-level CALLs would drop every vector
    # hit whenever the fulltext index matched nothing.
    query = f"""
    // Vector KNN hits: over-fetch, then scope
    CALL {{
        CALL db.index.vector.queryNodes('chunk_embeddings', $candidate_k, $query_embedding)
        YIELD node AS chunk, score
        {vector_scope}
        RETURN collect({{chunk: chunk, score: score}}) AS vector_hits
    }}

    // Fulltext hits
    CALL {{
        CALL db.index.fulltext.queryNodes('chunk_fulltext', $query_text)
        YIELD node AS ft_chunk, score AS ft_score
        {ft_scope}
        RETURN collect({{chunk: ft_chunk, score: ft_score * 0.8}}) AS ft_hits
    }}

    // Merge and deduplicate
    WITH vector_hits + ft_hits AS all_hits
    UNWIND all_hits AS hit
    WITH hit.chunk AS chunk, max(hit.score) AS score
    ORDER BY score DESC
    LIMIT $top_k

    // Graph expansion
    OPTIONAL MATCH (chunk)-[:BELONGS_TO]->(doc:Document)
    OPTIONAL MATCH (entity:Entity)-[:MENTIONED_IN]->(chunk)
    OPTIONAL MATCH (entity)-[rel:RELATES_TO]-(related:Entity)
    RETURN chunk, score, doc,
           collect(DISTINCT entity) AS entities,
           collect(DISTINCT {{entity: related, relationship: type(rel)}}) AS related_entities
    ORDER BY score DESC
    """

    async with driver.session() as session:
        result = await session.run(query, **params)
        return [record.data() async for record in result]
