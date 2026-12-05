"""RabbitMQ-based task broker for async ingestion pipeline.

Provides publish/consume helpers with stage-based queues,
dead-letter exchange, and retry logic using aio-pika.
"""

import asyncio
import json
import logging
from typing import Any, Awaitable, Callable, Optional

from aio_pika import DeliveryMode, ExchangeType, Message, connect_robust
from aio_pika.abc import AbstractChannel, AbstractRobustConnection

from src.config import settings

logger = logging.getLogger(__name__)

# Queue names for each pipeline stage
QUEUE_PROCESS = "ingestion.process"
QUEUE_EXTRACT = "ingestion.extract"
QUEUE_POSTPROCESS = "ingestion.postprocess"

# Dead-letter exchange
DLX_EXCHANGE = "ingestion.dlx"
DLX_QUEUE = "ingestion.dead-letter"

ALL_QUEUES = [QUEUE_PROCESS, QUEUE_EXTRACT, QUEUE_POSTPROCESS]

MAX_RETRIES = 3
# Wait before re-publishing a failed message: 1 s, 2 s, 4 s. Gives a briefly
# unavailable dependency (Neo4j restart, embedding rate limit) time to recover.
RETRY_BACKOFF_BASE_S = 1.0
# Pause before resubscribing a consumer whose channel was lost.
CONSUMER_RESTART_DELAY_S = 5.0

# Called once when a message is dead-lettered: (queue_name, payload or None
# when the body was not JSON, the last exception).
DeadLetterHook = Callable[[str, Optional[dict[str, Any]], BaseException], Awaitable[None]]


class TaskBroker:
    """Async RabbitMQ task broker for pipeline stages."""

    def __init__(self) -> None:
        self._connection: Optional[AbstractRobustConnection] = None
        self._channel: Optional[AbstractChannel] = None

    async def connect(self) -> None:
        """Connect to RabbitMQ and declare exchanges/queues."""
        self._connection = await connect_robust(settings.rabbitmq_url)
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=1)

        # Declare dead-letter exchange and queue
        dlx = await self._channel.declare_exchange(
            DLX_EXCHANGE, ExchangeType.FANOUT, durable=True
        )
        dlq = await self._channel.declare_queue(DLX_QUEUE, durable=True)
        await dlq.bind(dlx)

        # Declare stage queues with dead-letter routing
        for queue_name in ALL_QUEUES:
            await self._channel.declare_queue(
                queue_name,
                durable=True,
                arguments={
                    "x-dead-letter-exchange": DLX_EXCHANGE,
                },
            )

        logger.info("TaskBroker connected to RabbitMQ, queues declared")

    async def close(self) -> None:
        """Close the RabbitMQ connection."""
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
            logger.info("TaskBroker connection closed")

    @property
    def channel(self) -> AbstractChannel:
        if self._channel is None:
            raise RuntimeError("TaskBroker not connected. Call connect() first.")
        return self._channel

    # ------------------------------------------------------------------
    # Publish
    # ------------------------------------------------------------------

    async def publish(
        self,
        queue_name: str,
        payload: dict[str, Any],
        retry_count: int = 0,
    ) -> None:
        """Publish a message to a specific stage queue.

        Args:
            queue_name: Target queue name.
            payload: JSON-serializable dict.
            retry_count: Current retry attempt (stored in headers).
        """
        body = json.dumps(payload).encode()
        message = Message(
            body=body,
            delivery_mode=DeliveryMode.PERSISTENT,
            content_type="application/json",
            headers={"x-retry-count": retry_count},
        )
        await self.channel.default_exchange.publish(
            message, routing_key=queue_name
        )
        logger.debug("Published to %s: %s", queue_name, payload.get("job_id", "?"))

    # ------------------------------------------------------------------
    # Consume
    # ------------------------------------------------------------------

    async def consume(
        self,
        queue_name: str,
        handler: Callable[[dict[str, Any]], Any],
        on_dead_letter: Optional[DeadLetterHook] = None,
    ) -> None:
        """Start consuming messages from a queue.

        The handler receives the decoded payload dict. If it raises, the
        message is re-published with a backoff up to MAX_RETRIES times, then
        rejected into the dead-letter queue and *on_dead_letter* is called so
        the job can be marked failed instead of looking "processing" forever.
        """
        # Resubscribe if the channel drops (broker restart, missed heartbeats).
        # Before, one ChannelInvalidStateError ended this task for good and the
        # queue silently had no consumer until the worker was restarted.
        while True:
            try:
                queue = await self.channel.declare_queue(
                    queue_name, durable=True, passive=True
                )
                async with queue.iterator() as qi:
                    async for message in qi:
                        await self._handle_message(
                            queue_name, message, handler, on_dead_letter
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "Consumer for %s stopped (%s: %s); resubscribing in %.0f s",
                    queue_name, type(exc).__name__, exc, CONSUMER_RESTART_DELAY_S,
                )
                await asyncio.sleep(CONSUMER_RESTART_DELAY_S)

    async def _handle_message(
        self,
        queue_name: str,
        message: Any,
        handler: Callable[[dict[str, Any]], Any],
        on_dead_letter: Optional[DeadLetterHook],
    ) -> None:
        retry_count = int((message.headers or {}).get("x-retry-count", 0))
        payload: Optional[dict[str, Any]] = None
        try:
            payload = json.loads(message.body.decode())
            await handler(payload)
        except Exception as exc:
            logger.error(
                "Handler failed for %s (retry %d/%d): %s",
                queue_name,
                retry_count,
                MAX_RETRIES,
                exc,
                exc_info=True,
            )
            if payload is not None and retry_count < MAX_RETRIES:
                await asyncio.sleep(RETRY_BACKOFF_BASE_S * 2**retry_count)
                await self.publish(queue_name, payload, retry_count=retry_count + 1)
                await message.ack()
                return

            # Retries exhausted, or the body is not JSON (retrying cannot help).
            logger.warning(
                "Message dead-lettered from %s: %s", queue_name, message.body[:200]
            )
            await message.reject(requeue=False)  # routed to DLX_QUEUE
            if on_dead_letter is not None:
                try:
                    await on_dead_letter(queue_name, payload, exc)
                except Exception:
                    logger.exception("Dead-letter hook failed for %s", queue_name)
            return

        await message.ack()

    # ------------------------------------------------------------------
    # Monitoring
    # ------------------------------------------------------------------

    async def get_queue_stats(self) -> dict[str, Any]:
        """Get message counts for all queues."""
        stats = {}
        for queue_name in ALL_QUEUES + [DLX_QUEUE]:
            try:
                queue = await self.channel.declare_queue(
                    queue_name, durable=True, passive=True
                )
                stats[queue_name] = {
                    "message_count": queue.declaration_result.message_count,
                    "consumer_count": queue.declaration_result.consumer_count,
                }
            except Exception:
                stats[queue_name] = {"message_count": -1, "consumer_count": -1}
        return stats


# Global broker instance
task_broker = TaskBroker()
