"""Unit tests for the standalone ingestion worker process."""

import signal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ingestion.stages import (
    extract_handler,
    mark_job_dead_lettered,
    postprocess_handler,
    process_handler,
)
from src.ingestion.task_broker import QUEUE_EXTRACT, QUEUE_POSTPROCESS, QUEUE_PROCESS
from src.worker import _handle_signal, _shutdown_event, run_worker


@pytest.fixture(autouse=True)
def reset_shutdown_event():
    _shutdown_event.clear()
    yield
    _shutdown_event.clear()


def test_worker_registers_three_stage_handlers():
    """Worker must consume process → extract → postprocess queues."""
    from src import worker as worker_module

    assert worker_module.process_handler is process_handler
    assert worker_module.extract_handler is extract_handler
    assert worker_module.postprocess_handler is postprocess_handler
    assert worker_module.QUEUE_PROCESS is QUEUE_PROCESS
    assert worker_module.QUEUE_EXTRACT is QUEUE_EXTRACT
    assert worker_module.QUEUE_POSTPROCESS is QUEUE_POSTPROCESS


def test_handle_signal_sets_shutdown_event():
    _handle_signal(signal.SIGTERM, None)
    assert _shutdown_event.is_set()


@pytest.mark.asyncio
async def test_run_worker_starts_consumers_and_shuts_down():
    consume_mock = AsyncMock()
    s3_connect = MagicMock()

    async def fake_wait():
        _shutdown_event.set()

    with (
        patch("src.worker.neo4j_store.connect", new_callable=AsyncMock),
        patch("src.worker.neo4j_store.ensure_indexes", new_callable=AsyncMock),
        patch("src.worker.document_store.connect", new_callable=AsyncMock),
        patch("src.worker.object_store.connect", s3_connect),
        patch("src.worker.task_broker.connect", new_callable=AsyncMock),
        patch("src.worker.task_broker.consume", consume_mock),
        patch("src.worker.task_broker.close", new_callable=AsyncMock),
        patch("src.worker.neo4j_store.close", new_callable=AsyncMock),
        patch("src.worker.document_store.close", new_callable=AsyncMock),
        patch.object(_shutdown_event, "wait", side_effect=fake_wait),
    ):
        await run_worker()

    assert consume_mock.call_count == 3
    queues = {call.args[0] for call in consume_mock.call_args_list}
    handlers = {call.args[1] for call in consume_mock.call_args_list}
    assert queues == {QUEUE_PROCESS, QUEUE_EXTRACT, QUEUE_POSTPROCESS}
    assert handlers == {process_handler, extract_handler, postprocess_handler}
    # Stage 1 downloads originals from S3: the worker must connect the client.
    s3_connect.assert_called_once()
    # Exhausted messages must mark the job instead of leaving it "processing".
    hooks = {call.kwargs.get("on_dead_letter") for call in consume_mock.call_args_list}
    assert hooks == {mark_job_dead_lettered}
