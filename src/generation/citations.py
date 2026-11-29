"""Citation extraction from LLM response."""

import logging
import re

from src.models.retrieval import Citation, RetrievedChunk

logger = logging.getLogger(__name__)

# Pattern to match [CITE:chunk_id] in LLM output
CITE_PATTERN = re.compile(r"\[CITE:([a-f0-9\-]+)\]")

# Pattern to extract CONFIDENCE: 0.X from LLM output
CONFIDENCE_PATTERN = re.compile(r"CONFIDENCE:\s*([\d.]+)", re.IGNORECASE)


def extract_citations(
    llm_response: str,
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[list[Citation], float, str]:
    """Extract citations and confidence from LLM response.

    Args:
        llm_response: Raw LLM response text.
        retrieved_chunks: The chunks that were provided as context.

    Returns:
        Tuple of (citations, confidence, cleaned_answer).
    """
    # Build chunk lookup
    chunk_map: dict[str, RetrievedChunk] = {c.chunk_id: c for c in retrieved_chunks}

    # Extract cited chunk IDs
    cited_ids = CITE_PATTERN.findall(llm_response)
    seen_ids: set[str] = set()
    citations: list[Citation] = []

    for chunk_id in cited_ids:
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)

        chunk = chunk_map.get(chunk_id)
        if chunk:
            citations.append(Citation(
                chunk_id=chunk_id,
                engagement_id=chunk.engagement_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                source_url=chunk.source_url,
                excerpt=chunk.content[:300],
                page_number=chunk.page_number,
                score=chunk.score,
            ))

    # Extract confidence score
    confidence = 0.0
    confidence_match = CONFIDENCE_PATTERN.search(llm_response)
    if confidence_match:
        try:
            confidence = min(1.0, max(0.0, float(confidence_match.group(1))))
        except ValueError:
            confidence = 0.0

    # Clean the answer: remove CONFIDENCE line
    cleaned = CONFIDENCE_PATTERN.sub("", llm_response).strip()

    logger.info(
        "Extracted %d citations, confidence=%.2f from LLM response",
        len(citations),
        confidence,
    )
    return citations, confidence, cleaned


# Refusal phrases in English and Bahasa Indonesia. Legal-mode answers over the
# Indonesian corpus may come back in Bahasa, so an English-only list misses them.
ABSTENTION_PHRASES = (
    "don't have sufficient evidence",
    "do not have sufficient evidence",
    "insufficient evidence",
    "cannot answer",
    "no relevant information",
    "not enough information",
    "unable to find",
    "no supporting evidence",
    "tidak cukup bukti",
    "bukti yang cukup",
    "tidak dapat menjawab",
    "tidak bisa menjawab",
    "tidak ditemukan informasi",
    "tidak ada informasi yang relevan",
    "informasi tidak tersedia",
)

# Reasons reported in GenerateResponse.abstain_reason.
ABSTAIN_NO_CHUNKS = "no_chunks"
ABSTAIN_LLM_REFUSED = "llm_refused"
ABSTAIN_NO_CITATIONS = "no_citations_low_confidence"
ABSTAIN_GUARDRAIL = "guardrail_blocked"
ABSTAIN_CIRCUIT_OPEN = "circuit_open"


def check_abstention(llm_response: str) -> bool:
    """Check if the LLM response uses a refusal phrase (English or Bahasa).

    Args:
        llm_response: The LLM response text.

    Returns:
        True if the response indicates abstention.
    """
    lower_response = llm_response.lower()
    return any(phrase in lower_response for phrase in ABSTENTION_PHRASES)


def abstention_reason(
    llm_response: str,
    citations: list[Citation],
    confidence: float,
    *,
    confidence_floor: float,
) -> str | None:
    """Decide whether a generated answer is an abstention, and why.

    Phrase matching alone misses reworded or translated refusals, so an answer
    that cites nothing and reports confidence below *confidence_floor* also
    counts. Every QA prompt requires a [CITE:...] for each claim, so an
    uncited, low-confidence answer is not a usable answer.

    Returns:
        An ABSTAIN_* reason, or None when the answer stands.
    """
    if check_abstention(llm_response):
        return ABSTAIN_LLM_REFUSED
    if not citations and confidence < confidence_floor:
        return ABSTAIN_NO_CITATIONS
    return None
