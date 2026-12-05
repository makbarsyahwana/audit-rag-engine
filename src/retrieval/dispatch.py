"""One entry point for every retrieval mode.

Used by the /retrieve routes and by the research agent's search tool, so
both run the same scoped queries.
"""

from typing import Optional

from src.models.retrieval import RetrievalFilters, RetrievalMode, RetrievedChunk
from src.retrieval.entity_vector import entity_vector_search
from src.retrieval.fulltext import fulltext_search
from src.retrieval.graph import graph_search
from src.retrieval.graph_vector_fulltext import graph_vector_fulltext_search
from src.retrieval.hybrid import hybrid_search
from src.retrieval.reranker import rerank
from src.retrieval.router import classify_query
from src.retrieval.scope import retrieval_scope_kwargs
from src.retrieval.vector import vector_search


async def retrieve_chunks(
    query: str,
    engagement_id: str,
    mode: RetrievalMode,
    *,
    top_k: int = 10,
    filters: Optional[RetrievalFilters] = None,
    include_global: bool = True,
    graph_depth: int = 2,
    rerank_results: bool = False,
) -> tuple[list[RetrievedChunk], float, RetrievalMode]:
    """Run one retrieval mode; AUTO is resolved by the rule-based query router.

    Returns (chunks, latency_ms, mode actually used).
    """
    f = filters or RetrievalFilters()
    if mode == RetrievalMode.AUTO:
        mode = classify_query(query)

    doc_types = f.doc_types or None
    date_range = f.date_range
    scope = retrieval_scope_kwargs(f, include_global=include_global)
    common = {"query": query, "engagement_id": engagement_id, "top_k": top_k}

    if mode == RetrievalMode.VECTOR:
        chunks, latency = await vector_search(
            **common, doc_types=doc_types, date_range=date_range, **scope
        )
    elif mode == RetrievalMode.FULLTEXT:
        chunks, latency = await fulltext_search(
            **common, doc_types=doc_types, date_range=date_range, **scope
        )
    elif mode == RetrievalMode.GRAPH:
        chunks, latency = await graph_search(
            **common, depth=graph_depth, date_range=date_range, **scope
        )
    elif mode == RetrievalMode.ENTITY_VECTOR:
        chunks, latency = await entity_vector_search(
            **common, entity_types=f.entity_types or None, date_range=date_range, **scope
        )
    elif mode == RetrievalMode.GRAPH_VECTOR_FULLTEXT:
        chunks, latency = await graph_vector_fulltext_search(
            **common, doc_types=doc_types, date_range=date_range, **scope
        )
    else:
        mode = RetrievalMode.HYBRID
        chunks, latency = await hybrid_search(
            **common, doc_types=doc_types, date_range=date_range, **scope
        )

    if rerank_results:
        chunks = rerank(chunks, query, top_k)
    return chunks, latency, mode
