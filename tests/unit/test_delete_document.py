"""DELETE /ingest/document/{id}: removes graph, chunks and original; enforces scope."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from src.api.routes import ingest
from src.security.service_auth import RequestIdentity


def _req():
    return MagicMock()


def _identity(engagements):
    return RequestIdentity(
        service_authenticated=True,
        user_id="u1",
        user_role="AUDITOR",
        engagement_ids=engagements,
    )


@pytest.fixture
def stores():
    with (
        patch.object(ingest, "document_store") as ds,
        patch.object(ingest, "neo4j_store") as ns,
        patch.object(ingest, "object_store") as obj,
    ):
        ds.get_document = AsyncMock(
            return_value={
                "_id": "doc-1",
                "engagement_id": "eng-1",
                "source_path": "eng-1/doc-1/a.pdf",
            }
        )
        ds.delete_document = AsyncMock()
        ns.delete_document_data = AsyncMock()
        yield ds, ns, obj


async def test_delete_removes_every_copy(stores):
    ds, ns, obj = stores
    with patch.object(ingest, "parse_identity", return_value=_identity(["eng-1"])):
        result = await ingest.delete_document("doc-1", _req())

    ns.delete_document_data.assert_awaited_once_with("doc-1")
    obj.delete_file.assert_called_once_with("eng-1/doc-1/a.pdf")
    ds.delete_document.assert_awaited_once_with("doc-1")
    assert result == {"deleted": True, "document_id": "doc-1"}


async def test_delete_refuses_other_engagements(stores):
    ds, ns, _ = stores
    with patch.object(ingest, "parse_identity", return_value=_identity(["eng-2"])):
        with pytest.raises(HTTPException) as exc:
            await ingest.delete_document("doc-1", _req())
    assert exc.value.status_code == 403
    ns.delete_document_data.assert_not_awaited()
    ds.delete_document.assert_not_awaited()


async def test_delete_unknown_document_is_404(stores):
    ds, _, _ = stores
    ds.get_document.return_value = None
    ds.get_job_by_document = AsyncMock(return_value=None)
    with patch.object(ingest, "parse_identity", return_value=_identity(["eng-1"])):
        with pytest.raises(HTTPException) as exc:
            await ingest.delete_document("missing", _req())
    assert exc.value.status_code == 404


def test_entity_cleanup_keeps_shared_entities():
    import inspect

    from src.stores.neo4j import writes

    src = inspect.getsource(writes.delete_document_data)
    assert "WHERE NOT EXISTS" in src
    assert "o.document_id <> $doc_id" in src


async def test_delete_falls_back_to_the_job_when_processing_never_wrote_a_record(stores):
    ds, ns, obj = stores
    ds.get_document = AsyncMock(return_value=None)
    ds.get_job_by_document = AsyncMock(
        return_value={"engagement_id": "eng-1", "s3_key": "eng-1/doc-1/a.pdf"}
    )
    with patch.object(ingest, "parse_identity", return_value=_identity(["eng-1"])):
        result = await ingest.delete_document("doc-1", _req())
    obj.delete_file.assert_called_once_with("eng-1/doc-1/a.pdf")
    assert result["deleted"] is True
