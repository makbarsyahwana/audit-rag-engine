"""Helpers for engagement + global corpus retrieval scope."""

from __future__ import annotations

from typing import Any, Optional

from src.models.retrieval import RetrievalFilters


def retrieval_scope_kwargs(
    filters: Optional[RetrievalFilters],
    *,
    include_global: bool,
) -> dict[str, Any]:
    """Build kwargs for Neo4j queries and retrieval functions."""
    f = filters or RetrievalFilters()
    doc_ids = [d for d in f.global_document_ids if d]
    juris = [j for j in f.jurisdictions if j]
    return {
        "include_global": include_global,
        "global_document_ids": doc_ids or None,
        "jurisdictions": juris or None,
    }
