"""Cypher-shape tests for vector over-fetch, the score floor and scope guards.

The vector index returns the nearest nodes across every engagement, so each
query must ask it for ``$candidate_k`` rows, filter to scope, then
``LIMIT $top_k``. Scope predicates that read ``doc`` must run in a
``WITH ... WHERE``: a WHERE on an OPTIONAL MATCH keeps out-of-scope rows.
"""

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config import settings
from src.stores.neo4j import queries

EMB = [0.1, 0.2, 0.3]


def _capturing_driver(calls: list[tuple[str, dict]]):
    async def _run(query, **params):
        calls.append((query, params))
        result = MagicMock()

        async def _empty():
            if False:  # pragma: no cover - async generator with no items
                yield None

        result.__aiter__ = lambda self: _empty()
        return result

    session = MagicMock()
    session.run = AsyncMock(side_effect=_run)
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=session)
    return driver


@pytest.fixture(autouse=True)
def _pin_settings(monkeypatch):
    monkeypatch.setattr(settings, "vector_candidate_multiplier", 10)
    monkeypatch.setattr(settings, "vector_candidate_cap", 500)
    monkeypatch.setattr(settings, "retrieval_min_vector_score", 0.0)


# ---------------------------------------------------------------------------
# Candidate pool size
# ---------------------------------------------------------------------------


def test_candidate_k_multiplies_top_k():
    params = queries._vector_k_params(10)
    assert params["top_k"] == 10
    assert params["candidate_k"] == 100


def test_candidate_k_respects_cap():
    assert queries._vector_k_params(80)["candidate_k"] == 500


def test_candidate_k_never_below_top_k(monkeypatch):
    monkeypatch.setattr(settings, "vector_candidate_cap", 5)
    assert queries._vector_k_params(10)["candidate_k"] == 10


def test_min_score_comes_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_min_vector_score", 0.72)
    assert queries._vector_k_params(10)["min_vector_score"] == 0.72


# ---------------------------------------------------------------------------
# Every vector query over-fetches, floors the score and keeps LIMIT $top_k
# ---------------------------------------------------------------------------

VECTOR_CALLS = [
    ("vector_search", "chunk_embeddings", {"query_embedding": EMB}),
    ("entity_vector_search", "entity_embeddings", {"query_embedding": EMB}),
    ("hybrid_search", "chunk_embeddings", {"query_embedding": EMB, "query_text": "q"}),
    (
        "graph_vector_fulltext_search",
        "chunk_embeddings",
        {"query_embedding": EMB, "query_text": "q"},
    ),
]


@pytest.mark.parametrize("jurisdictions", [None, ["ID"]])
@pytest.mark.parametrize("fn_name,index_name,kwargs", VECTOR_CALLS)
async def test_vector_queries_overfetch_then_limit(fn_name, index_name, kwargs, jurisdictions):
    calls: list[tuple[str, dict]] = []
    fn = getattr(queries, fn_name)
    await fn(
        _capturing_driver(calls),
        engagement_id="eng-1",
        top_k=10,
        jurisdictions=jurisdictions,
        **kwargs,
    )
    query, params = calls[0]

    assert f"queryNodes('{index_name}', $candidate_k, $query_embedding)" in query
    assert "$top_k, $query_embedding" not in query
    assert "LIMIT $top_k" in query
    assert "score >= $min_vector_score" in query
    assert params["candidate_k"] == 100
    assert params["top_k"] == 10


# ---------------------------------------------------------------------------
# Doc-dependent scope predicates run in WITH ... WHERE, not on OPTIONAL MATCH
# ---------------------------------------------------------------------------

CHUNK_GUARD = re.compile(
    r"OPTIONAL MATCH \(chunk\)-\[:BELONGS_TO\]->\(doc:Document\)\s+WITH chunk, score, doc\s+WHERE"
)
ENTITY_GUARD = re.compile(
    r"OPTIONAL MATCH \(chunk\)-\[:BELONGS_TO\]->\(doc:Document\)\s+"
    r"WITH entity, score, chunk, doc\s+WHERE chunk IS NULL"
)


@pytest.mark.parametrize(
    "fn_name,kwargs",
    [
        ("vector_search", {"query_embedding": EMB}),
        ("fulltext_search", {"query_text": "q"}),
        ("hybrid_search", {"query_embedding": EMB, "query_text": "q"}),
    ],
)
async def test_jurisdiction_scope_filters_rows(fn_name, kwargs):
    calls: list[tuple[str, dict]] = []
    await getattr(queries, fn_name)(
        _capturing_driver(calls), engagement_id="eng-1", jurisdictions=["ID"], **kwargs
    )
    query, params = calls[0]
    assert CHUNK_GUARD.search(query), query
    assert params["jurisdictions"] == ["ID"]


async def test_gvf_jurisdiction_scope_filters_both_branches():
    calls: list[tuple[str, dict]] = []
    await queries.graph_vector_fulltext_search(
        _capturing_driver(calls),
        query_embedding=EMB,
        query_text="q",
        engagement_id="eng-1",
        jurisdictions=["ID"],
    )
    query, _ = calls[0]
    assert CHUNK_GUARD.search(query)
    assert re.search(
        r"OPTIONAL MATCH \(ft_chunk\)-\[:BELONGS_TO\]->\(ft_doc:Document\)\s+"
        r"WITH ft_chunk, ft_score, ft_doc\s+WHERE",
        query,
    )


@pytest.mark.parametrize(
    "fn_name,kwargs",
    [
        ("graph_search", {"search_term": "access control"}),
        ("entity_vector_search", {"query_embedding": EMB}),
    ],
)
async def test_entity_modes_filter_chunk_rows(fn_name, kwargs):
    calls: list[tuple[str, dict]] = []
    await getattr(queries, fn_name)(
        _capturing_driver(calls), engagement_id="eng-1", jurisdictions=["ID"], **kwargs
    )
    query, _ = calls[0]
    assert ENTITY_GUARD.search(query), query


async def test_gvf_branches_are_independent_subqueries():
    """An empty fulltext match must not wipe out the vector hits."""
    calls: list[tuple[str, dict]] = []
    await queries.graph_vector_fulltext_search(
        _capturing_driver(calls),
        query_embedding=EMB,
        query_text="q",
        engagement_id="eng-1",
    )
    query, _ = calls[0]
    assert query.count("CALL {") == 2
    assert "RETURN collect({chunk: chunk, score: score}) AS vector_hits" in query
    assert "RETURN collect({chunk: ft_chunk, score: ft_score * 0.8}) AS ft_hits" in query
