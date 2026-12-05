"""Read-only document tools for the research agent.

Every tool is bound to one engagement (and, when enabled, the shared
library) when the run starts. The model chooses what to search for, never
where: scope comes from the authenticated request, not from tool arguments.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from claude_agent_sdk import McpSdkServerConfig, create_sdk_mcp_server, tool

from src.agent.sources import SourceRegistry
from src.config import settings
from src.models.retrieval import RetrievalFilters, RetrievalMode, RetrievedChunk
from src.retrieval.dispatch import retrieve_chunks
from src.stores.document_store import document_store

logger = logging.getLogger(__name__)

SERVER_NAME = "audit"
PASSAGE_CHARS = 1200
MAX_CONTEXT_CHUNKS = 3
MAX_LISTED_DOCUMENTS = 100
SEARCH_MODES = ["auto", "hybrid", "vector", "fulltext", "graph"]


@dataclass
class AgentRunContext:
    engagement_id: str
    include_global: bool
    registry: SourceRegistry
    jurisdictions: list[str] = field(default_factory=list)
    searches: list[dict[str, Any]] = field(default_factory=list)

    def allowed_engagements(self) -> set[str]:
        allowed = {self.engagement_id}
        if self.include_global:
            allowed.add(settings.global_engagement_id)
        return allowed

    def scope_label(self, engagement_id: str) -> str:
        return "shared library" if engagement_id == settings.global_engagement_id else "engagement"


def _text(text: str, *, error: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if error:
        result["is_error"] = True
    return result


def _format_passage(ref: str, chunk: RetrievedChunk, ctx: AgentRunContext) -> str:
    parts = [f"[{ref}] {chunk.document_name or chunk.document_id}"]
    if chunk.section:
        parts.append(chunk.section)
    if chunk.page_number:
        parts.append(f"p.{chunk.page_number}")
    parts.append(ctx.scope_label(chunk.engagement_id))
    if chunk.source_url:
        parts.append(chunk.source_url)
    header = " — ".join(parts)
    body = chunk.content.strip()
    if len(body) > PASSAGE_CHARS:
        body = body[:PASSAGE_CHARS].rstrip() + " …"
    return f"{header}\n{body}"


async def search_documents_impl(args: dict[str, Any], ctx: AgentRunContext) -> dict[str, Any]:
    query = str(args.get("query", "")).strip()
    if not query:
        return _text("query is required.", error=True)
    mode_name = str(args.get("mode") or "auto").lower()
    if mode_name not in SEARCH_MODES:
        mode_name = "auto"
    top_k = max(1, min(int(args.get("top_k") or 8), 15))

    chunks, _latency, used_mode = await retrieve_chunks(
        query,
        ctx.engagement_id,
        RetrievalMode(mode_name),
        top_k=top_k,
        filters=RetrievalFilters(jurisdictions=ctx.jurisdictions),
        include_global=ctx.include_global,
        rerank_results=settings.rerank_enabled,
    )
    # Defence in depth: the queries are already scoped, never pass on
    # anything outside the run's engagements.
    allowed = ctx.allowed_engagements()
    chunks = [c for c in chunks if c.engagement_id in allowed]
    ctx.searches.append({"query": query, "mode": used_mode.value, "results": len(chunks)})

    if not chunks:
        return _text(
            f'No passages matched "{query}" ({used_mode.value} search). Try other wording, '
            "Indonesian terms for Indonesian law, or a fulltext search for exact identifiers."
        )
    passages = [_format_passage(ctx.registry.add(c, used_mode.value), c, ctx) for c in chunks]
    header = f'Found {len(chunks)} passages for "{query}" ({used_mode.value} search).'
    return _text(header + "\n\n" + "\n\n".join(passages))


async def read_source_impl(args: dict[str, Any], ctx: AgentRunContext) -> dict[str, Any]:
    ref = str(args.get("ref", ""))
    source = ctx.registry.get(ref)
    if not source:
        return _text(
            f"Unknown reference {ref!r}. Use a reference returned by search_documents.", error=True
        )
    before = max(0, min(int(args.get("before") or 1), MAX_CONTEXT_CHUNKS))
    after = max(0, min(int(args.get("after") or 2), MAX_CONTEXT_CHUNKS))

    chunks = document_store.db["chunks"]
    hit = await chunks.find_one({"chunk_id": source["chunkId"]})
    if not hit or hit.get("engagement_id") not in ctx.allowed_engagements():
        return _text(f"{source['ref']} is no longer available.", error=True)

    index = hit.get("chunk_index", 0)
    cursor = chunks.find(
        {
            "document_id": hit["document_id"],
            "chunk_index": {"$gte": index - before, "$lte": index + after},
        }
    ).sort("chunk_index", 1)
    passages = []
    async for doc in cursor:
        meta = doc.get("metadata") or {}
        chunk = RetrievedChunk(
            chunk_id=doc["chunk_id"],
            content=doc.get("content", ""),
            engagement_id=doc.get("engagement_id", ""),
            document_id=doc["document_id"],
            document_name=source["documentTitle"],
            source_url=source.get("sourceUrl"),
            page_number=meta.get("page_number"),
            section=meta.get("section"),
            doc_type=doc.get("doc_type", ""),
        )
        new_ref = ctx.registry.add(chunk, "context")
        passages.append(_format_passage(new_ref, chunk, ctx))
    return _text(f"Surrounding text for {source['ref']}:\n\n" + "\n\n".join(passages))


async def list_documents_impl(_args: dict[str, Any], ctx: AgentRunContext) -> dict[str, Any]:
    docs = document_store.db["documents"]
    lines = []
    cursor = docs.find(
        {"engagement_id": ctx.engagement_id},
        {"filename": 1, "doc_type": 1, "processing_status": 1, "metadata.title": 1},
    ).limit(MAX_LISTED_DOCUMENTS)
    async for doc in cursor:
        title = (doc.get("metadata") or {}).get("title") or doc.get("filename")
        status = doc.get("processing_status", "")
        suffix = "" if status == "completed" else f" ({status})"
        lines.append(f"- {title} [{doc.get('doc_type', 'other')}]{suffix}")
    text = f"Engagement documents ({len(lines)}):\n" + ("\n".join(lines) or "- none")
    if ctx.include_global:
        count = await docs.count_documents({"engagement_id": settings.global_engagement_id})
        text += (
            f"\n\nShared library: {count} documents (frameworks, public regulations, "
            "Indonesian statutes). Search it with search_documents."
        )
    return _text(text)


def build_research_server(ctx: AgentRunContext) -> McpSdkServerConfig:
    @tool(
        "search_documents",
        "Search the engagement's documents (and the shared library when enabled) and return "
        "numbered passages to cite as [S#]. mode: auto (default, picks for you), hybrid or "
        "vector for concepts, fulltext for exact identifiers such as control IDs or "
        "'Pasal 46', graph for relationships between entities.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "mode": {"type": "string", "enum": SEARCH_MODES},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 15},
            },
            "required": ["query"],
        },
    )
    async def search_documents(args: dict[str, Any]) -> dict[str, Any]:
        return await _safe(search_documents_impl, args, ctx)

    @tool(
        "read_source",
        "Read the text around a passage you already found, to see what comes before and "
        "after it. ref is a reference such as S3.",
        {
            "type": "object",
            "properties": {
                "ref": {"type": "string"},
                "before": {"type": "integer", "minimum": 0, "maximum": MAX_CONTEXT_CHUNKS},
                "after": {"type": "integer", "minimum": 0, "maximum": MAX_CONTEXT_CHUNKS},
            },
            "required": ["ref"],
        },
    )
    async def read_source(args: dict[str, Any]) -> dict[str, Any]:
        return await _safe(read_source_impl, args, ctx)

    @tool(
        "list_documents",
        "List the documents in this engagement and how many the shared library holds.",
        {"type": "object", "properties": {}},
    )
    async def list_documents(args: dict[str, Any]) -> dict[str, Any]:
        return await _safe(list_documents_impl, args, ctx)

    return create_sdk_mcp_server(
        name=SERVER_NAME,
        version="1.0.0",
        tools=[search_documents, read_source, list_documents],
    )


TOOL_NAMES = ["search_documents", "read_source", "list_documents"]
ALLOWED_TOOLS = [f"mcp__{SERVER_NAME}__{name}" for name in TOOL_NAMES]


async def _safe(impl, args: dict[str, Any], ctx: AgentRunContext) -> dict[str, Any]:
    """Return tool failures to the model as errors instead of ending the run."""
    try:
        return await impl(args, ctx)
    except Exception as exc:  # noqa: BLE001 - reported to the model, logged here
        logger.exception("Agent tool %s failed", getattr(impl, "__name__", impl))
        return _text(f"The tool failed: {type(exc).__name__}. Try again or rephrase.", error=True)


def short_tool_name(name: str) -> str:
    prefix = f"mcp__{SERVER_NAME}__"
    return name[len(prefix) :] if name.startswith(prefix) else name


def first_line(content: Optional[Any]) -> str:
    """First line of a tool result, for progress display."""
    if isinstance(content, list):
        content = " ".join(block.get("text", "") for block in content if isinstance(block, dict))
    return (str(content or "").strip().splitlines() or [""])[0][:200]
