"""Unit tests for the global legal-corpus prerequisites (scope, versioning, budget)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import settings
from src.ingestion import enqueue
from src.ingestion.scope import normalize_jurisdiction, resolve_engagement_id
from src.ingestion.task_broker import QUEUE_PROCESS
from src.models.document import DocumentStatus, SourceProvenance
from src.security.token_budget import TokenBudget
from src.stores.neo4j import queries, writes

GID = settings.global_engagement_id


def _session_capturing(calls: list):
    session = MagicMock()

    async def _run(query, **params):
        calls.append((query, params))
        result = MagicMock()
        result.single = AsyncMock(return_value={"superseded": ["doc-old"], "merged": 0})
        return result

    session.run = AsyncMock(side_effect=_run)
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=session)
    return driver


# -- scope ------------------------------------------------------------------


@pytest.mark.parametrize("scope", ["global", "GLOBAL", " Global "])
def test_global_scope_always_resolves_to_reserved_engagement(scope):
    assert resolve_engagement_id("eng-client", scope) == GID


def test_engagement_scope_is_unchanged():
    assert resolve_engagement_id("eng-client", "engagement") == "eng-client"
    assert resolve_engagement_id("eng-client", None) == "eng-client"


def test_normalize_jurisdiction():
    assert normalize_jurisdiction(" id ") == "ID"
    assert normalize_jurisdiction("") is None


# -- enqueue ----------------------------------------------------------------


async def test_enqueue_global_document_uses_global_key_and_payload():
    with (
        patch.object(enqueue, "object_store") as obj,
        patch.object(enqueue, "document_store") as ds,
        patch.object(enqueue, "task_broker") as broker,
    ):
        ds.create_job = AsyncMock()
        broker.publish = AsyncMock()
        result = await enqueue.enqueue_document(
            file_data=b"%PDF",
            filename="uu-27-2022.pdf",
            engagement_id="eng-client",
            corpus_scope="global",
            jurisdiction="id",
            source_metadata=SourceProvenance(
                source_id="peraturan_go_id", canonical_id="id:uu:27:2022"
            ),
            skip_extraction=True,
        )

    s3_key = obj.upload_file.call_args.args[0]
    assert s3_key.startswith(f"{GID}/")
    queue, body = broker.publish.await_args.args
    assert queue == QUEUE_PROCESS
    assert body["engagement_id"] == GID
    assert body["jurisdiction"] == "ID"
    assert body["skip_extraction"] is True
    assert body["source_metadata"]["canonical_id"] == "id:uu:27:2022"
    assert body["source_metadata"]["document_status"] == "active"
    assert result["status"] == "queued"


# -- retrieval scope --------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_global": False},
        {"include_global": True},
        {"include_global": True, "jurisdictions": ["ID"]},
        {"include_global": True, "global_document_ids": ["d1"]},
    ],
)
def test_scope_excludes_superseded_and_repealed(kwargs):
    where, _, _ = queries._chunk_scope_where("eng-1", **kwargs)
    assert where.startswith("WHERE ")
    assert where.endswith("AND coalesce(chunk.document_status, 'active') = 'active'")


def test_scope_active_filter_uses_alias():
    pred, _, _ = queries._chunk_scope_predicate(
        "eng-1", include_global=True, chunk_alias="ft_chunk", doc_alias="ft_doc"
    )
    assert "coalesce(ft_chunk.document_status, 'active') = 'active'" in pred


# -- writes -----------------------------------------------------------------


async def test_document_node_carries_status_and_provenance():
    calls: list = []
    await writes.upsert_document_node(
        _session_capturing(calls),
        document_id="doc-new",
        engagement_id=GID,
        filename="uu.pdf",
        doc_type="regulation",
        jurisdiction="id",
        document_status="active",
        provenance={"source_url": "https://peraturan.go.id/x", "license": None},
    )
    query, params = calls[0]
    assert "SET c.document_status = $document_status" in query
    assert "d += $provenance" in query
    assert params["provenance"] == {"source_url": "https://peraturan.go.id/x"}
    assert params["jurisdiction"] == "ID"


async def test_supersede_links_and_retires_old_versions():
    calls: list = []
    superseded = await writes.supersede_previous_versions(
        _session_capturing(calls), "doc-new", "id:uu:27:2022", "id"
    )
    query, params = calls[0]
    assert "MERGE (new)-[:SUPERSEDES]->(old)" in query
    assert "SET old.document_status = 'superseded'" in query
    assert "SET c.document_status = 'superseded'" in query
    assert params["jurisdiction"] == "ID"
    assert superseded == ["doc-old"]


async def test_dedup_key_includes_jurisdiction():
    calls: list = []
    driver = _session_capturing(calls)
    await writes.deduplicate_entities(driver, GID)
    assert "coalesce(e.jurisdiction, '') AS jurisdiction" in calls[0][0]


async def test_entity_embedding_write_touches_only_embedding():
    calls: list = []
    await writes.set_entity_embeddings(
        _session_capturing(calls), [{"entity_id": "e1", "embedding": [0.1]}]
    )
    query, _ = calls[0]
    assert "SET e.embedding = row.embedding" in query
    assert "e.type" not in query


def test_provenance_defaults_to_active():
    assert SourceProvenance().document_status == DocumentStatus.ACTIVE


# -- token budget -----------------------------------------------------------


def test_global_corpus_has_its_own_budget(monkeypatch):
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1000)
    monkeypatch.setattr(settings, "global_daily_token_budget", 0)
    assert TokenBudget.budget_for("eng-client") == 1000
    assert TokenBudget.budget_for(GID) == 0


async def test_global_budget_is_enforced_separately(monkeypatch):
    monkeypatch.setattr(settings, "llm_daily_token_budget", 0)
    monkeypatch.setattr(settings, "global_daily_token_budget", 100)
    budget = TokenBudget()
    await budget.record_usage(GID, prompt_tokens=80, completion_tokens=30)
    assert await budget.check_budget(GID) is False
    assert await budget.check_budget("eng-client") is True
