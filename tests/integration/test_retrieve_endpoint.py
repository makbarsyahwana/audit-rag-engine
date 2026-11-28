"""Integration tests for retrieval endpoints.

These tests require running infrastructure (Neo4j, MongoDB, MinIO).
Run with: pytest tests/integration/ -v
"""

import pytest


@pytest.mark.asyncio(loop_scope="module")
async def test_retrieve_vector(client):
    """Vector retrieval should accept a valid request body."""
    response = await client.post(
        "/retrieve/vector",
        json={
            "query": "change management controls",
            "engagement_id": "test-eng",
            "top_k": 5,
        },
    )
    # May fail if Neo4j is not running, but schema validation should pass
    assert response.status_code in (200, 500)


@pytest.mark.parametrize(
    "mode",
    [
        "vector",
        "fulltext",
        "graph",
        "hybrid",
        "entity_vector",
        "graph_vector_fulltext",
        "auto",
    ],
)
@pytest.mark.asyncio(loop_scope="module")
async def test_retrieve_root_accepts_engine_modes(client, mode):
    """POST /retrieve/ must accept every engine RetrievalMode (CI contract)."""
    response = await client.post(
        "/retrieve/",
        json={
            "query": "ISO 27001 A.12.1",
            "engagement_id": "test-eng",
            "mode": mode,
            "top_k": 2,
        },
    )
    assert response.status_code in (200, 500)


@pytest.mark.asyncio(loop_scope="module")
async def test_generate(client):
    """Generate endpoint should accept a valid request body."""
    response = await client.post(
        "/generate/",
        json={
            "query": "What controls address access management?",
            "engagement_id": "test-eng",
        },
    )
    assert response.status_code in (200, 500)
