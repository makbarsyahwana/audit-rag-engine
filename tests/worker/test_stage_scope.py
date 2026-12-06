"""Worker stage behaviour for global legal documents.

Covers the scope invariant (global payloads land in __global__ whatever
engagement id they carry), skip_extraction, supersede-on-ingest, jurisdiction
propagation to entities, and the embedding-only write in stage 3.
"""

from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import settings
from src.ingestion import stages
from src.ingestion.task_broker import QUEUE_EXTRACT, QUEUE_POSTPROCESS

GID = settings.global_engagement_id


def _payload(**overrides):
    base = {
        "job_id": "job-1",
        "document_id": "doc-new",
        "engagement_id": "eng-client",
        "s3_key": "eng-client/doc-new/uu-27-2022.pdf",
        "filename": "uu-27-2022.pdf",
        "doc_type": "regulation",
        "corpus_scope": "engagement",
        "confidentiality_level": "public",
        "content_type": "application/pdf",
        "source_system": "upload",
        "jurisdiction": "id",
    }
    base.update(overrides)
    return base


@pytest.fixture
def mocks():
    with ExitStack() as stack:
        m = {
            "object_store": stack.enter_context(patch.object(stages, "object_store")),
            "document_store": stack.enter_context(patch.object(stages, "document_store")),
            "neo4j_store": stack.enter_context(patch.object(stages, "neo4j_store")),
            "task_broker": stack.enter_context(patch.object(stages, "task_broker")),
            "convert": stack.enter_context(patch.object(stages, "convert_document")),
            "chunk": stack.enter_context(patch.object(stages, "chunk_document")),
            "embed": stack.enter_context(
                patch.object(stages, "embed_texts", new_callable=AsyncMock)
            ),
            "converter": stack.enter_context(patch.object(stages, "_get_converter")),
        }
        m["object_store"].download_file = MagicMock(return_value=b"%PDF-1.7 law text")
        ds = m["document_store"]
        ds.update_job = AsyncMock()
        ds.get_document_by_hash = AsyncMock(return_value=None)
        ds.insert_document = AsyncMock()
        ds.upsert_document = AsyncMock()
        ds.delete_chunks = AsyncMock(return_value=0)
        ds.insert_chunks = AsyncMock()
        ds.update_document_status = AsyncMock()
        ds.set_lifecycle_status = AsyncMock()
        ns = m["neo4j_store"]
        ns.upsert_chunks_batch = AsyncMock()
        ns.upsert_document_node = AsyncMock()
        ns.supersede_previous_versions = AsyncMock(return_value=[])
        ns.upsert_entities_batch = AsyncMock()
        ns.upsert_relationship = AsyncMock()
        ns.create_entity_chunk_links = AsyncMock()
        ns.set_entity_embeddings = AsyncMock()
        ns.upsert_entity = AsyncMock()
        ns.deduplicate_entities = AsyncMock(return_value=0)
        m["task_broker"].publish = AsyncMock()
        m["chunk"].return_value = [
            {"content": "Pasal 1 ...", "content_preview": "Pasal 1", "metadata": {}}
        ]
        m["embed"].return_value = [[0.1, 0.2]]
        yield m


async def test_global_payload_lands_in_global_corpus(mocks):
    await stages.process_handler(_payload(corpus_scope="global"))

    mocks["document_store"].get_document_by_hash.assert_awaited_once()
    assert mocks["document_store"].get_document_by_hash.await_args.args[1] == GID
    inserted = mocks["document_store"].upsert_document.await_args.args[0]
    assert inserted["engagement_id"] == GID
    assert inserted["acl"]["engagement_ids"] == [GID]
    node_kwargs = mocks["neo4j_store"].upsert_document_node.await_args.kwargs
    assert node_kwargs["engagement_id"] == GID
    assert node_kwargs["jurisdiction"] == "ID"


async def test_engagement_payload_keeps_its_engagement(mocks):
    await stages.process_handler(_payload())
    inserted = mocks["document_store"].upsert_document.await_args.args[0]
    assert inserted["engagement_id"] == "eng-client"


async def test_skip_extraction_completes_without_stage_two(mocks, monkeypatch):
    monkeypatch.setattr(settings, "entity_extraction_enabled", True)
    await stages.process_handler(_payload(corpus_scope="global", skip_extraction=True))

    queues = [c.args[0] for c in mocks["task_broker"].publish.await_args_list]
    assert QUEUE_EXTRACT not in queues
    mocks["document_store"].update_document_status.assert_awaited()


async def test_extraction_payload_carries_jurisdiction(mocks, monkeypatch):
    monkeypatch.setattr(settings, "entity_extraction_enabled", True)
    await stages.process_handler(_payload())
    queue, body = mocks["task_broker"].publish.await_args.args
    assert queue == QUEUE_EXTRACT
    assert body["jurisdiction"] == "ID"


async def test_provenance_is_stored_and_old_versions_superseded(mocks):
    mocks["neo4j_store"].supersede_previous_versions.return_value = ["doc-old"]
    await stages.process_handler(
        _payload(
            corpus_scope="global",
            source_system="scraper",
            source_metadata={
                "source_id": "peraturan_go_id",
                "source_url": "https://peraturan.go.id/id/uu-no-27-tahun-2022",
                "canonical_id": "id:uu:27:2022",
                "license": "id-public-record",
                "is_official": True,
                "language": "id",
            },
            skip_extraction=True,
        )
    )

    inserted = mocks["document_store"].upsert_document.await_args.args[0]
    assert inserted["source_system"] == "scraper"
    assert inserted["metadata"]["canonical_id"] == "id:uu:27:2022"
    assert inserted["metadata"]["document_status"] == "active"

    node_kwargs = mocks["neo4j_store"].upsert_document_node.await_args.kwargs
    assert node_kwargs["document_status"] == "active"
    assert node_kwargs["provenance"]["source_url"].startswith("https://peraturan.go.id/")

    mocks["neo4j_store"].supersede_previous_versions.assert_awaited_once_with(
        "doc-new", "id:uu:27:2022", "ID"
    )
    mocks["document_store"].set_lifecycle_status.assert_awaited_once_with(
        ["doc-old"], "superseded"
    )


async def test_no_supersede_without_canonical_id(mocks):
    await stages.process_handler(_payload())
    mocks["neo4j_store"].supersede_previous_versions.assert_not_awaited()


async def test_extract_stamps_jurisdiction_on_entities(mocks):
    entity = MagicMock()
    entity.model_dump.return_value = {
        "entity_id": "ent-1",
        "name": "Data Controller",
        "type": "PERSON",
        "engagement_id": GID,
        "description": "",
        "source_chunk_ids": ["c1"],
        "source_document_ids": ["doc-new"],
        "extraction_model": "m",
    }
    result = MagicMock(entities=[entity], relationships=[])
    with (
        patch.object(
            stages, "extract_entities_and_relationships", AsyncMock(return_value=result)
        ),
        patch.object(stages, "llm_circuit_breaker") as cb,
    ):
        cb.is_allowed.return_value = True
        await stages.extract_handler(
            {
                "job_id": "job-1",
                "document_id": "doc-new",
                "engagement_id": GID,
                "jurisdiction": "id",
                "chunks": [{"chunk_id": "c1", "content": "x"}],
            }
        )
    written = mocks["neo4j_store"].upsert_entities_batch.await_args.args[0]
    assert written[0]["jurisdiction"] == "ID"
    assert mocks["task_broker"].publish.await_args.args[0] == QUEUE_POSTPROCESS


async def test_postprocess_sets_only_embeddings(mocks, monkeypatch):
    monkeypatch.setattr(settings, "entity_embedding_enabled", True)
    mocks["embed"].return_value = [[0.5, 0.5]]
    await stages.postprocess_handler(
        {
            "job_id": "job-1",
            "document_id": "doc-new",
            "engagement_id": GID,
            "entity_data": [{"entity_id": "ent-1", "name": "PDP", "description": "law"}],
        }
    )
    mocks["neo4j_store"].set_entity_embeddings.assert_awaited_once_with(
        [{"entity_id": "ent-1", "embedding": [0.5, 0.5]}]
    )
    mocks["neo4j_store"].upsert_entity.assert_not_awaited()


async def test_retry_is_not_mistaken_for_a_duplicate_of_itself(mocks):
    """Live bug: attempt 1 wrote the doc record, then embedding failed; the
    retry found that record by hash and closed the job as an empty duplicate."""
    await stages.process_handler(_payload())

    ds = mocks["document_store"]
    assert ds.get_document_by_hash.await_args.kwargs["exclude_id"] == "doc-new"
    ds.upsert_document.assert_awaited_once()
    ds.delete_chunks.assert_awaited_once_with("doc-new")
    job_fields = [c.kwargs for c in ds.update_job.await_args_list]
    assert not any("Duplicate" in str(f.get("message", "")) for f in job_fields)


async def test_chunk_ids_are_stable_across_attempts(mocks):
    await stages.process_handler(_payload())
    first = mocks["neo4j_store"].upsert_chunks_batch.await_args.args[0][0]["chunk_id"]
    await stages.process_handler(_payload())
    second = mocks["neo4j_store"].upsert_chunks_batch.await_args.args[0][0]["chunk_id"]
    assert first == second


async def test_document_is_ready_before_entity_extraction(mocks, monkeypatch):
    """Searchable after stage 1; extraction must not hold up "Ready"."""
    monkeypatch.setattr(settings, "entity_extraction_enabled", True)
    await stages.process_handler(_payload())

    ds = mocks["document_store"]
    ds.update_document_status.assert_awaited_with("doc-new", stages.ProcessingStatus.COMPLETED)
    final = ds.update_job.await_args_list[-1].kwargs
    assert final["status"] == stages.ProcessingStatus.COMPLETED
    assert final["stage"] == "graph_pending"
    assert mocks["task_broker"].publish.await_args.args[0] == QUEUE_EXTRACT


async def test_extraction_runs_chunks_concurrently(mocks, monkeypatch):
    import asyncio

    monkeypatch.setattr(settings, "extraction_concurrency", 3)
    running = 0
    peak = 0

    async def fake_extract(**kwargs):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return MagicMock(entities=[], relationships=[])

    monkeypatch.setattr(stages, "extract_entities_and_relationships", fake_extract)
    payload = {
        "job_id": "job-1",
        "document_id": "doc-new",
        "engagement_id": "eng-client",
        "chunks": [{"chunk_id": f"c{i}", "content": "text"} for i in range(7)],
    }
    await stages.extract_handler(payload)
    assert peak == 3
    assert mocks["task_broker"].publish.await_args.args[0] == QUEUE_POSTPROCESS
