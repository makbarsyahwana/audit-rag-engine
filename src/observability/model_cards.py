"""Model cards: track LLM and embedding model versions in use."""

import logging
import time
from typing import Optional

from pydantic import BaseModel, Field

from src.config import settings

logger = logging.getLogger(__name__)


class ModelCard(BaseModel):
    """Metadata card for an AI model in use."""

    model_id: str
    provider: str                      # openai, anthropic, local, etc.
    model_name: str                    # e.g. "gpt-4o-mini"
    version: str = ""
    purpose: str                       # generation, embedding, reranking, extraction
    context_window: int = 0
    max_output_tokens: int = 0
    temperature: float = 0.0
    cost_per_1k_input: float = 0.0     # USD per 1k input tokens
    cost_per_1k_output: float = 0.0    # USD per 1k output tokens
    capabilities: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    ethical_notes: str = ""
    registered_at: float = Field(default_factory=time.time)


class ModelRegistry:
    """Registry of all AI models used by the RAG engine."""

    def __init__(self) -> None:
        self._cards: dict[str, ModelCard] = {}

    def register(self, card: ModelCard) -> None:
        """Register a model card."""
        self._cards[card.model_id] = card
        logger.info("Model card registered: %s (%s)", card.model_id, card.model_name)

    def get(self, model_id: str) -> Optional[ModelCard]:
        """Get a model card by ID."""
        return self._cards.get(model_id)

    def list_all(self) -> list[ModelCard]:
        """List all registered model cards."""
        return list(self._cards.values())

    def to_dict(self) -> list[dict]:
        """Export all model cards as dicts."""
        return [c.model_dump() for c in self._cards.values()]


# Singleton
model_registry = ModelRegistry()


_TIER_PURPOSE = {
    "small": ("classification, query routing, RLM leaf calls", [
        "query classification and routing",
        "follow-up rewriting",
        "conversation summaries",
    ]),
    "mid": ("planning, critique, entity extraction, RLM controller", [
        "agentic planning and critique",
        "entity/relationship extraction",
        "faithfulness judging",
    ]),
    "frontier": ("final answers and synthesis", [
        "audit Q&A with citations",
        "workpaper narrative drafting",
        "finding drafting",
    ]),
}

_COMMON_LIMITATIONS = [
    "Cannot access real-time data",
    "May hallucinate if context is insufficient",
    "Audit conclusions require human review",
]


def _provider_label(provider: str, base_url: Optional[str]) -> str:
    if provider == "claude_code":
        return "claude-code (local sign-in)"
    if base_url and "openrouter.ai" in base_url:
        return "openrouter"
    return provider


def register_default_models() -> None:
    """Register a card per configured model tier plus the embedder.

    Cards describe what is actually configured (tier model, provider and
    completion cap), not a hard-coded default.
    """
    from src.generation.llm import resolve_tier_config

    for tier, (purpose, capabilities) in _TIER_PURPOSE.items():
        cfg = resolve_tier_config(tier)  # type: ignore[arg-type]
        model_registry.register(ModelCard(
            model_id=f"llm-{tier}",
            provider=_provider_label(cfg["provider"], cfg["base_url"]),
            model_name=cfg["model"],
            purpose=f"{tier} tier: {purpose}",
            context_window=1_000_000 if cfg["model"].startswith("claude-") else 0,
            max_output_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            capabilities=capabilities,
            limitations=_COMMON_LIMITATIONS,
            ethical_notes=(
                "All generated content is grounded in retrieved evidence. "
                "Confidence scoring and abstention mechanisms reduce hallucination risk. "
                "Human-in-the-loop is required for formal audit deliverables."
            ),
        ))

    model_registry.register(ModelCard(
        model_id="embedding-primary",
        provider=_provider_label(settings.embedding_provider, settings.embedding_base_url),
        model_name=settings.embedding_model,
        purpose="embedding",
        context_window=8191,
        cost_per_1k_input=0.00002,
        capabilities=[
            "document chunk embedding",
            "query embedding for vector search",
        ],
        limitations=[
            f"Fixed {settings.embedding_dimensions}-dimension output; changing it needs a re-index",
            "Score floor (RETRIEVAL_MIN_VECTOR_SCORE) is calibrated for this model",
        ],
    ))
