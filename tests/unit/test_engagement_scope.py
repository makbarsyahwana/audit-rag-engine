"""Unit tests for Neo4j engagement scope list used in retrieval."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config import settings
from src.stores.neo4j import queries, writes


def test_engagement_scope_includes_global_by_default():
    ids = queries._engagement_scope("eng-123", include_global=True)
    assert ids == ["eng-123", settings.global_engagement_id]


def test_engagement_scope_excludes_global_when_disabled():
    ids = queries._engagement_scope("eng-123", include_global=False)
    assert ids == ["eng-123"]


def test_engagement_scope_global_engagement_is_singleton():
    gid = settings.global_engagement_id
    assert queries._engagement_scope(gid, include_global=True) == [gid]
    assert queries._engagement_scope(gid, include_global=False) == [gid]


def test_chunk_scope_replaces_global_with_document_ids():
    where, params, needs_doc = queries._chunk_scope_where(
        "eng-1",
        include_global=True,
        global_document_ids=["doc-a", "doc-b"],
    )
    assert "global_document_ids" in params
    assert params["global_document_ids"] == ["doc-a", "doc-b"]
    assert "eng-1" in where or "scope_eid" in params
    assert not needs_doc


def test_chunk_scope_jurisdiction_requires_document_match():
    where, params, needs_doc = queries._chunk_scope_where(
        "eng-1",
        include_global=True,
        jurisdictions=["SG", "ID"],
    )
    assert needs_doc
    assert params["jurisdictions"] == ["SG", "ID"]


def test_chunk_scope_predicate_propagates_jurisdiction_filter():
    """graph_search and entity_vector_search now embed this predicate inline.

    Asserts the bare predicate references the doc alias for jurisdiction filtering,
    matching the scope-leak fix for entity-centric retrieval modes.
    """
    pred, params, needs_doc = queries._chunk_scope_predicate(
        "eng-1",
        include_global=True,
        jurisdictions=["SG"],
    )
    assert not pred.startswith("WHERE")
    assert "doc.jurisdiction" in pred
    assert needs_doc
    assert params["jurisdictions"] == ["SG"]


def test_chunk_scope_predicate_propagates_global_document_ids():
    pred, params, needs_doc = queries._chunk_scope_predicate(
        "eng-1",
        include_global=True,
        global_document_ids=["doc-a"],
    )
    assert "chunk.document_id IN $global_document_ids" in pred
    assert params["global_document_ids"] == ["doc-a"]
    assert not needs_doc


def test_chunk_scope_predicate_include_global_false_excludes_global():
    pred, params, _ = queries._chunk_scope_predicate(
        "eng-1",
        include_global=False,
        jurisdictions=["SG"],
    )
    # When include_global is False, jurisdiction filter is irrelevant — predicate
    # must collapse to engagement-only.
    assert "$scope_eid" in pred
    assert "$scope_gid" not in pred


# ---------------------------------------------------------------------------
# Jurisdiction normalization (case-folding) at write time.
# Ensures `"sg"` upload + `"SG"` query filter resolve to the same value.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("sg", "SG"),
        ("SG", "SG"),
        (" sG ", "SG"),
        ("", None),
        (None, None),
    ],
)
async def test_upsert_document_node_normalizes_jurisdiction(raw, expected):
    captured: dict = {}

    session = MagicMock()
    session.run = AsyncMock(side_effect=lambda _q, **kw: captured.update(kw))
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)

    driver = MagicMock()
    driver.session = MagicMock(return_value=session)

    await writes.upsert_document_node(
        driver,
        document_id="doc-1",
        engagement_id="eng-1",
        filename="x.pdf",
        doc_type="policy",
        jurisdiction=raw,
    )

    assert captured["jurisdiction"] == expected
