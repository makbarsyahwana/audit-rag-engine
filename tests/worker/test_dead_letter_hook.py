"""Dead-lettered jobs are marked so the API and UI stop polling."""

from unittest.mock import AsyncMock, patch

import pytest

from src.ingestion.stages import mark_job_dead_lettered
from src.ingestion.task_broker import QUEUE_EXTRACT, QUEUE_PROCESS
from src.models.document import ProcessingStatus

PAYLOAD = {"job_id": "job-1", "document_id": "doc-1"}


@pytest.fixture
def store():
    with patch("src.ingestion.stages.document_store") as ds:
        ds.update_job = AsyncMock()
        ds.update_document_status = AsyncMock()
        yield ds


@pytest.mark.asyncio
async def test_stage1_failure_marks_job_and_document_failed(store):
    await mark_job_dead_lettered(QUEUE_PROCESS, PAYLOAD, RuntimeError("S3 down"))
    store.update_document_status.assert_awaited_once()
    assert store.update_document_status.await_args.args[1] == ProcessingStatus.FAILED
    fields = store.update_job.await_args.kwargs
    assert fields["status"] == ProcessingStatus.FAILED
    assert "S3 down" in fields["error"]


@pytest.mark.asyncio
async def test_extraction_failure_keeps_indexed_document_completed(store):
    await mark_job_dead_lettered(QUEUE_EXTRACT, PAYLOAD, RuntimeError("LLM 429"))
    assert store.update_document_status.await_args.args[1] == ProcessingStatus.COMPLETED
    fields = store.update_job.await_args.kwargs
    assert fields["status"] == ProcessingStatus.COMPLETED
    assert fields["stage"] == "extract_failed"
    assert "LLM 429" in fields["error"]


@pytest.mark.asyncio
async def test_unparseable_payload_is_ignored(store):
    await mark_job_dead_lettered(QUEUE_PROCESS, None, ValueError("bad json"))
    store.update_job.assert_not_awaited()
