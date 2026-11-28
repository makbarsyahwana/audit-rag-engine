"""Unit tests for RabbitMQ task broker configuration."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ingestion.task_broker import (
    ALL_QUEUES,
    DLX_EXCHANGE,
    DLX_QUEUE,
    MAX_RETRIES,
    QUEUE_EXTRACT,
    QUEUE_POSTPROCESS,
    QUEUE_PROCESS,
    TaskBroker,
)


def test_queue_names():
    """Pipeline stage queues must match worker consumer registration."""
    assert QUEUE_PROCESS == "ingestion.process"
    assert QUEUE_EXTRACT == "ingestion.extract"
    assert QUEUE_POSTPROCESS == "ingestion.postprocess"
    assert ALL_QUEUES == [QUEUE_PROCESS, QUEUE_EXTRACT, QUEUE_POSTPROCESS]


def test_dead_letter_config():
    assert DLX_EXCHANGE == "ingestion.dlx"
    assert DLX_QUEUE == "ingestion.dead-letter"


def test_max_retries():
    assert MAX_RETRIES == 3


def test_channel_raises_when_not_connected():
    broker = TaskBroker()
    with pytest.raises(RuntimeError, match="not connected"):
        _ = broker.channel


@pytest.mark.asyncio
async def test_publish_serializes_payload():
    broker = TaskBroker()
    broker._channel = MagicMock()
    broker._channel.default_exchange = MagicMock()
    broker._channel.default_exchange.publish = AsyncMock()

    await broker.publish(QUEUE_PROCESS, {"job_id": "job-1", "document_id": "doc-1"})

    broker._channel.default_exchange.publish.assert_awaited_once()
    message = broker._channel.default_exchange.publish.await_args.args[0]
    assert json.loads(message.body.decode()) == {
        "job_id": "job-1",
        "document_id": "doc-1",
    }
    assert message.headers["x-retry-count"] == 0
