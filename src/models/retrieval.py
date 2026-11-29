"""Retrieval request/response models."""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel


class CamelCaseModel(BaseModel):
    """Base for response models — serialize fields as camelCase.

    `populate_by_name=True` lets callers (and our own code) still construct
    instances with the Python snake_case field names. Routes must opt in to
    camelCase serialization via `response_model_by_alias=True`.
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )


class RetrievalMode(str, Enum):
    VECTOR = "vector"
    FULLTEXT = "fulltext"
    GRAPH = "graph"
    HYBRID = "hybrid"
    ENTITY_VECTOR = "entity_vector"
    GRAPH_VECTOR_FULLTEXT = "graph_vector_fulltext"
    AUTO = "auto"


class DateRangeFilter(BaseModel):
    """Date range filter applied against chunk `created_at` in Neo4j.

    Chunk nodes store `created_at` via Cypher `datetime()` (zoned instant). Bounds
    must be timezone-aware UTC so Cypher `datetime($param)` yields a comparable
    zoned datetime; naive client values are interpreted as UTC.
    """

    start: Optional[datetime] = None
    end: Optional[datetime] = None

    @model_validator(mode="after")
    def _coerce_bounds_to_utc_aware(self) -> Self:
        if self.start is not None:
            s = self.start
            if s.tzinfo is None:
                object.__setattr__(self, "start", s.replace(tzinfo=timezone.utc))
            else:
                object.__setattr__(self, "start", s.astimezone(timezone.utc))
        if self.end is not None:
            e = self.end
            if e.tzinfo is None:
                object.__setattr__(self, "end", e.replace(tzinfo=timezone.utc))
            else:
                object.__setattr__(self, "end", e.astimezone(timezone.utc))
        return self


class RetrievalFilters(BaseModel):
    """Filters applied during retrieval."""

    doc_types: list[str] = Field(default_factory=list)
    confidentiality_levels: list[str] = Field(default_factory=list)
    entity_types: list[str] = Field(default_factory=list)
    date_range: Optional[DateRangeFilter] = None
    # When set, only these document_ids from the global corpus are searched (replaces full global).
    global_document_ids: list[str] = Field(default_factory=list)
    # When set, global corpus chunks are limited to documents with matching jurisdiction metadata.
    jurisdictions: list[str] = Field(default_factory=list)


class GraphExpansion(BaseModel):
    """Graph expansion config for retrieval."""

    enabled: bool = True
    depth: int = 2


class RetrieveRequest(BaseModel):
    """Request body for retrieval endpoints."""

    query: str = Field(..., min_length=1)
    engagement_id: str = Field(..., min_length=1)
    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(default=10, ge=1, le=100)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    graph_expansion: GraphExpansion = Field(default_factory=GraphExpansion)
    app_mode: Literal["audit", "legal", "compliance"] = "audit"
    # When True (default), retrieval includes the reserved global engagement corpus.
    include_global: bool = True


class RelatedEntity(CamelCaseModel):
    """An entity related to a retrieved chunk."""

    name: str
    type: str
    relationship: str = ""


class RetrievedChunk(CamelCaseModel):
    """A single chunk returned from retrieval."""

    chunk_id: str
    content: str
    score: float = 0.0
    engagement_id: str = ""
    document_id: str = ""
    document_name: str = ""
    # Authoritative URL for sourced legal documents (None for uploads)
    source_url: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    doc_type: str = ""
    entities: list[RelatedEntity] = Field(default_factory=list)
    related_entities: list[RelatedEntity] = Field(default_factory=list)


class RetrieveResponse(CamelCaseModel):
    """Response from retrieval endpoints."""

    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    total_results: int = 0
    latency_ms: float = 0.0


class GenerateRequest(BaseModel):
    """Request body for the generation endpoint."""

    query: str = Field(..., min_length=1)
    engagement_id: str = Field(..., min_length=1)
    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(default=10, ge=1, le=100)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    graph_expansion: GraphExpansion = Field(default_factory=GraphExpansion)
    app_mode: Literal["audit", "legal", "compliance"] = "audit"
    include_global: bool = True


class Citation(CamelCaseModel):
    """A citation extracted from the LLM response."""

    chunk_id: str
    engagement_id: str = ""
    document_id: str = ""
    document_name: str = ""
    source_url: Optional[str] = None
    excerpt: str = ""
    page_number: Optional[int] = None
    score: float = 0.0


class GenerateResponse(CamelCaseModel):
    """Response from the generation endpoint."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    explanation: str = ""
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    chunks_retrieved: int = 0
    latency_ms: float = 0.0
    abstained: bool = False
    # Why the answer was withheld: no_chunks | llm_refused |
    # no_citations_low_confidence | guardrail_blocked | circuit_open
    abstain_reason: Optional[str] = None
    model: str = ""  # LLM model name used for generation (consumed by NestJS)
    prompt_tokens: int = 0
    completion_tokens: int = 0
