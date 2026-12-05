"""Unit tests for RabbitMQ task broker configuration."""

import json
from unittest.mock import AsyncMock, MagicMock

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


# ---------------------------------------------------------------------------
# Retry, backoff and dead-lettering
# ---------------------------------------------------------------------------


class _FakeMessage:
    def __init__(self, body: bytes, retry_count: int = 0):
        self.body = body
        self.headers = {"x-retry-count": retry_count}
        self.ack = AsyncMock()
        self.reject = AsyncMock()


@pytest.fixture
def broker(monkeypatch):
    monkeypatch.setattr("src.ingestion.task_broker.RETRY_BACKOFF_BASE_S", 0)
    b = TaskBroker()
    b.publish = AsyncMock()
    return b


@pytest.mark.asyncio
async def test_success_acks(broker):
    msg = _FakeMessage(b'{"job_id": "j1"}')
    hook = AsyncMock()
    await broker._handle_message(QUEUE_PROCESS, msg, AsyncMock(), hook)
    msg.ack.assert_awaited_once()
    msg.reject.assert_not_awaited()
    hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_failure_is_republished_with_next_retry_count(broker):
    msg = _FakeMessage(b'{"job_id": "j1"}', retry_count=1)
    hook = AsyncMock()
    await broker._handle_message(QUEUE_PROCESS, msg, AsyncMock(side_effect=RuntimeError("x")), hook)
    broker.publish.assert_awaited_once_with(QUEUE_PROCESS, {"job_id": "j1"}, retry_count=2)
    msg.ack.assert_awaited_once()
    hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_exhausted_message_is_dead_lettered_and_hook_called(broker):
    msg = _FakeMessage(b'{"job_id": "j1"}', retry_count=MAX_RETRIES)
    hook = AsyncMock()
    err = RuntimeError("S3 client not initialized")
    await broker._handle_message(QUEUE_PROCESS, msg, AsyncMock(side_effect=err), hook)
    broker.publish.assert_not_awaited()
    msg.reject.assert_awaited_once_with(requeue=False)
    hook.assert_awaited_once_with(QUEUE_PROCESS, {"job_id": "j1"}, err)


@pytest.mark.asyncio
async def test_invalid_json_goes_straight_to_dead_letter(broker):
    msg = _FakeMessage(b"not json")
    hook = AsyncMock()
    await broker._handle_message(QUEUE_PROCESS, msg, AsyncMock(), hook)
    broker.publish.assert_not_awaited()
    msg.reject.assert_awaited_once_with(requeue=False)
    assert hook.await_args.args[1] is None


@pytest.mark.asyncio
async def test_hook_failure_does_not_stop_the_consumer(broker):
    msg = _FakeMessage(b'{"job_id": "j1"}', retry_count=MAX_RETRIES)
    hook = AsyncMock(side_effect=RuntimeError("mongo down"))
    await broker._handle_message(QUEUE_PROCESS, msg, AsyncMock(side_effect=ValueError()), hook)
    msg.reject.assert_awaited_once()


@pytest.mark.asyncio
async def test_consumer_resubscribes_after_the_channel_drops(monkeypatch):
    """Live bug: a dropped channel ended the consumer task for good."""
    import asyncio
    from contextlib import asynccontextmanager

    monkeypatch.setattr("src.ingestion.task_broker.CONSUMER_RESTART_DELAY_S", 0)
    message = _FakeMessage(b'{"job_id": "j1"}')

    class _Queue:
        @asynccontextmanager
        async def iterator(self):
            async def gen():
                yield message
                raise asyncio.CancelledError  # stop the test after one message

            yield gen()

    broker = TaskBroker()
    broker._channel = MagicMock()
    broker._channel.declare_queue = AsyncMock(
        side_effect=[RuntimeError("ChannelInvalidStateError"), _Queue()]
    )
    handler = AsyncMock()
    with pytest.raises(asyncio.CancelledError):
        await broker.consume(QUEUE_PROCESS, handler)
    handler.assert_awaited_once_with({"job_id": "j1"})
    assert broker._channel.declare_queue.await_count == 2
