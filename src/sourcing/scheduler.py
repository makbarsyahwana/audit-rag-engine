"""APScheduler wiring: one cron job per enabled descriptor."""

from __future__ import annotations

import logging
from typing import Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from src.sourcing.descriptors import SourceDescriptor, load_descriptors
from src.sourcing.runner import run_source
from src.sourcing.state_store import SourcingStateStore, sourcing_state

logger = logging.getLogger(__name__)


async def run_scheduled(
    descriptor: SourceDescriptor, state: Optional[SourcingStateStore] = None
) -> None:
    """Scheduled entry point: honours the failure back-off before running."""
    state = state or sourcing_state
    reason = SourcingStateStore.should_skip_scheduled(await state.get(descriptor.source_id))
    if reason:
        logger.warning("Skipping scheduled run of %s: %s", descriptor.source_id, reason)
        return
    await run_source(descriptor, state=state)


def build_scheduler(
    descriptors: Optional[list[SourceDescriptor]] = None,
) -> AsyncIOScheduler:
    scheduler = AsyncIOScheduler(timezone="UTC")
    for descriptor in descriptors if descriptors is not None else load_descriptors():
        if not descriptor.enabled:
            logger.info("Source %s is disabled; not scheduled", descriptor.source_id)
            continue
        scheduler.add_job(
            run_scheduled,
            trigger=descriptor.trigger(),
            args=[descriptor],
            id=descriptor.source_id,
            name=f"sourcing:{descriptor.source_id}",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        logger.info(
            "Scheduled %s: %s (%s)", descriptor.source_id, descriptor.schedule, descriptor.timezone
        )
    return scheduler
