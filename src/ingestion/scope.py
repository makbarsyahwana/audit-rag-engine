"""Corpus-scope rules shared by every ingestion entry point.

Kept free of heavy imports (Docling, LLM clients) so the API route, the
worker and the sourcing scheduler can all use it.
"""

from __future__ import annotations

from src.config import settings


def is_global_scope(corpus_scope: str | None) -> bool:
    return (corpus_scope or "").strip().lower() == "global"


def resolve_engagement_id(engagement_id: str, corpus_scope: str | None) -> str:
    """Return the engagement a document must be stored under.

    Global-corpus documents always live under the reserved global engagement,
    whatever engagement id the caller sent. Every entry point (sync pipeline,
    enqueue, worker) applies this before building storage keys, dedup lookups
    or graph nodes, so a mislabelled payload cannot land in a client scope.
    """
    if is_global_scope(corpus_scope):
        return settings.global_engagement_id
    return engagement_id


def normalize_jurisdiction(jurisdiction: str | None) -> str | None:
    """Upper-case ISO code, or None when empty."""
    return (jurisdiction or "").strip().upper() or None
