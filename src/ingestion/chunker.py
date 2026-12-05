"""Docling HybridChunker - structure-aware, tokenizer-aligned chunking."""

import logging
from typing import Optional

from docling_core.transforms.chunker import HybridChunker
from docling_core.types.doc import DoclingDocument

from src.config import settings

logger = logging.getLogger(__name__)


def create_chunker(
    tokenizer: Optional[str] = None,
    max_tokens: Optional[int] = None,
    merge_peers: Optional[bool] = None,
) -> HybridChunker:
    """Create a Docling HybridChunker aligned to the embedding model tokenizer.

    Args:
        tokenizer: HuggingFace tokenizer name or path. Defaults to embedding model.
        max_tokens: Max tokens per chunk. Defaults to settings.chunk_max_tokens.
        merge_peers: Merge undersized adjacent chunks with same headings.

    Returns:
        Configured HybridChunker instance.
    """
    _tokenizer = tokenizer or settings.embedding_model
    _max_tokens = max_tokens if max_tokens is not None else settings.chunk_max_tokens
    _merge_peers = merge_peers if merge_peers is not None else settings.chunk_merge_peers

    chunker = HybridChunker(
        tokenizer=_tokenizer,
        max_tokens=_max_tokens,
        merge_peers=_merge_peers,
    )

    logger.info(
        "HybridChunker created (tokenizer=%s, max_tokens=%d, merge_peers=%s)",
        _tokenizer,
        _max_tokens,
        _merge_peers,
    )
    return chunker


def chunk_document(
    doc: DoclingDocument,
    chunker: Optional[HybridChunker] = None,
) -> list[dict]:
    """Chunk a DoclingDocument using HybridChunker.

    Args:
        doc: Parsed DoclingDocument from Docling converter.
        chunker: Optional pre-configured chunker. Creates default if None.

    Returns:
        List of chunk dicts with content, metadata, and provenance.
    """
    if chunker is None:
        chunker = create_chunker()

    raw_chunks = list(chunker.chunk(doc))
    logger.info("Chunked document into %d chunks", len(raw_chunks))

    chunks = []
    for idx, chunk in enumerate(raw_chunks):
        text = chunk.text if hasattr(chunk, "text") else str(chunk)
        headings, page_number, bbox = _chunk_location(chunk)
        # Docling keeps headings and provenance on chunk.meta. Reading
        # chunk.headings / chunk.prov (which do not exist) lost the section and
        # page of every chunk, so citations never showed either.
        # contextualize() prefixes the heading path ("Pasal 46 — ..."), as
        # Docling recommends for embedding: a passage keeps its article or
        # clause label in retrieval, in citations and for the agent.
        content = chunker.contextualize(chunk) if headings else text

        chunks.append(
            {
                "chunk_index": idx,
                "content": content,
                "content_preview": text[:200] if text else "",
                "metadata": {
                    "page_number": page_number,
                    "section": headings[-1] if headings else None,
                    "heading": headings[-1] if headings else None,
                    "heading_path": headings,
                    "bbox": bbox,
                },
            }
        )

    return chunks


def _chunk_location(chunk) -> tuple[list[str], Optional[int], Optional[dict]]:
    """Heading path, first page number and first bounding box of a Docling chunk."""
    meta = getattr(chunk, "meta", None)
    headings = [h for h in (getattr(meta, "headings", None) or []) if h]
    page_number = None
    bbox = None
    for item in getattr(meta, "doc_items", None) or []:
        for prov in getattr(item, "prov", None) or []:
            if page_number is None or prov.page_no < page_number:
                page_number = prov.page_no
                box = getattr(prov, "bbox", None)
                bbox = (
                    {"x0": box.l, "y0": box.t, "x1": box.r, "y1": box.b, "page": prov.page_no}
                    if box is not None
                    else None
                )
    return headings, page_number, bbox
