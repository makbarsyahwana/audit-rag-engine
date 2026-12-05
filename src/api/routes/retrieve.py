import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request

from src.config import settings
from src.models.retrieval import (
    RetrievalMode,
    RetrieveRequest,
    RetrieveResponse,
)
from src.retrieval.dispatch import retrieve_chunks
from src.security.prompt_guard import scan_query
from src.security.service_auth import parse_identity, verify_engagement_access

logger = logging.getLogger(__name__)

router = APIRouter()


async def _retrieve(
    request: RetrieveRequest,
    req: Request,
    mode: Optional[RetrievalMode] = None,
    *,
    rerank_results: bool = False,
) -> RetrieveResponse:
    """Shared path for every retrieval route.

    All routes check engagement access (ASI03) and scan the query (ASI01).
    The per-mode routes used to skip both and trust the caller's
    engagement_id.
    """
    identity = parse_identity(req)
    verify_engagement_access(identity, request.engagement_id)
    scan = scan_query(request.query)
    if scan.blocked:
        raise HTTPException(status_code=400, detail=scan.message)

    chunks, latency, used_mode = await retrieve_chunks(
        request.query,
        request.engagement_id,
        mode or request.mode,
        top_k=request.top_k,
        filters=request.filters,
        include_global=request.include_global,
        graph_depth=request.graph_expansion.depth,
        rerank_results=rerank_results,
    )
    return RetrieveResponse(
        query=request.query,
        mode=used_mode,
        chunks=chunks,
        total_results=len(chunks),
        latency_ms=latency,
    )


@router.post("/", response_model=RetrieveResponse, response_model_by_alias=True)
async def retrieve_auto(request: RetrieveRequest, req: Request):
    """Auto-routed retrieval (query router selects mode)."""
    return await _retrieve(request, req, rerank_results=settings.rerank_enabled)


@router.post("/vector", response_model=RetrieveResponse, response_model_by_alias=True)
async def retrieve_vector(request: RetrieveRequest, req: Request):
    """Vector-only retrieval via Neo4j HNSW index."""
    return await _retrieve(request, req, RetrievalMode.VECTOR)


@router.post("/fulltext", response_model=RetrieveResponse, response_model_by_alias=True)
async def retrieve_fulltext(request: RetrieveRequest, req: Request):
    """Fulltext-only retrieval via Neo4j Lucene index."""
    return await _retrieve(request, req, RetrievalMode.FULLTEXT)


@router.post("/graph", response_model=RetrieveResponse, response_model_by_alias=True)
async def retrieve_graph(request: RetrieveRequest, req: Request):
    """Graph traversal retrieval."""
    return await _retrieve(request, req, RetrievalMode.GRAPH)


@router.post("/entity-vector", response_model=RetrieveResponse, response_model_by_alias=True)
async def retrieve_entity_vector(request: RetrieveRequest, req: Request):
    """Entity-centric vector retrieval."""
    return await _retrieve(request, req, RetrievalMode.ENTITY_VECTOR)


@router.post(
    "/graph-vector-fulltext",
    response_model=RetrieveResponse,
    response_model_by_alias=True,
)
async def retrieve_graph_vector_fulltext(request: RetrieveRequest, req: Request):
    """Combined graph + vector + fulltext retrieval."""
    return await _retrieve(request, req, RetrievalMode.GRAPH_VECTOR_FULLTEXT)


@router.post("/hybrid", response_model=RetrieveResponse, response_model_by_alias=True)
async def retrieve_hybrid(request: RetrieveRequest, req: Request):
    """Hybrid retrieval: vector + fulltext + graph expansion."""
    return await _retrieve(request, req, RetrievalMode.HYBRID)
