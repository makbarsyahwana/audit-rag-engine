"""Numbered sources for one research conversation.

Every passage a tool returns gets a short, stable reference (S1, S2, ...)
that the model cites inline as [S3]. The registry maps references back to
chunks so the UI can show citation cards, and is saved with the session so
references from earlier turns still resolve after a resume.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from src.models.retrieval import RetrievedChunk

REF_RE = re.compile(r"\[(S\d+)\]")
SNIPPET_CHARS = 400


class SourceRegistry:
    def __init__(self, sources: Optional[dict[str, dict[str, Any]]] = None) -> None:
        self.sources: dict[str, dict[str, Any]] = dict(sources or {})
        self._by_chunk = {s["chunkId"]: ref for ref, s in self.sources.items()}

    def __len__(self) -> int:
        return len(self.sources)

    def add(self, chunk: RetrievedChunk, retrieval_type: str) -> str:
        """Register a chunk (idempotent per chunk id) and return its reference."""
        ref = self._by_chunk.get(chunk.chunk_id)
        if ref:
            if chunk.score > self.sources[ref]["score"]:
                self.sources[ref]["score"] = chunk.score
            return ref
        ref = f"S{len(self.sources) + 1}"
        self.sources[ref] = {
            "id": ref,
            "ref": ref,
            "chunkId": chunk.chunk_id,
            "documentId": chunk.document_id,
            "engagementId": chunk.engagement_id,
            "documentTitle": chunk.document_name or chunk.document_id,
            "sourceUrl": chunk.source_url,
            "pageNumber": chunk.page_number,
            "sectionPath": chunk.section,
            "snippet": chunk.content[:SNIPPET_CHARS],
            "score": chunk.score,
            "retrievalType": retrieval_type,
        }
        self._by_chunk[chunk.chunk_id] = ref
        return ref

    def get(self, ref: str) -> Optional[dict[str, Any]]:
        return self.sources.get(ref.strip().strip("[]").upper())

    def cited(self, text: str) -> list[dict[str, Any]]:
        """Sources referenced in *text*, in order of first mention."""
        seen: list[str] = []
        for ref in REF_RE.findall(text or ""):
            if ref in self.sources and ref not in seen:
                seen.append(ref)
        return [self.sources[ref] for ref in seen]
