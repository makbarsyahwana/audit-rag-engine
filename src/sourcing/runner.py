"""One sourcing run: lease → sync → validate → download → check → enqueue → cursor.

Bad records are quarantined with their raw payload, never ingested with
guessed values. The cursor advances only when the run is clean; a run whose
unexpected-failure ratio exceeds 20%, or that finds nothing at all on a
source that used to produce documents, is marked suspect and its cursor is
frozen for a human to look at.
"""

from __future__ import annotations

import logging
import os
import socket
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Optional

from src.config import settings
from src.ingestion.enqueue import enqueue_document
from src.observability.metrics import record_sourcing_run
from src.security.file_validator import validate_file
from src.sourcing.connectors import connector_class
from src.sourcing.descriptors import SourceDescriptor
from src.sourcing.http import PoliteClient, SourceUnavailableError
from src.sourcing.models import (
    QuarantineError,
    RawRecord,
    SourcedRecord,
    map_peraturan_record,
    to_quarantine_doc,
)
from src.sourcing.state_store import DEGRADED_AFTER, SourcingStateStore, sourcing_state

logger = logging.getLogger(__name__)

SUSPECT_FAILURE_RATIO = 0.2
SUSPECT_MIN_RECORDS = 10

# endpoint_style → raw-record validator
MAPPERS: dict[str, Callable[[RawRecord, str], SourcedRecord]] = {
    "html_peraturan_go_id": map_peraturan_record,
}


@dataclass
class RunStats:
    source_id: str
    status: str = "completed"  # completed | suspect | failed | locked | disabled
    fetched: int = 0
    enqueued: int = 0
    quarantined: int = 0
    quarantined_unexpected: int = 0
    download_failed: int = 0
    stopped_at_limit: bool = False
    error: Optional[str] = None
    enqueued_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["enqueued_ids"] = data["enqueued_ids"][:50]
        return data


def _is_suspect(stats: RunStats, previously_succeeded: bool, delta_mode: bool) -> bool:
    unexpected = stats.quarantined_unexpected + stats.download_failed
    if stats.fetched >= SUSPECT_MIN_RECORDS and unexpected / stats.fetched > SUSPECT_FAILURE_RATIO:
        return True
    # A bulk walk that yields nothing from a source that used to work means the
    # listing layout changed. In delta mode an empty run is normal.
    return stats.fetched == 0 and previously_succeeded and not delta_mode


async def run_source(
    descriptor: SourceDescriptor,
    *,
    max_documents: Optional[int] = None,
    state: Optional[SourcingStateStore] = None,
    http: Optional[PoliteClient] = None,
    enqueue: Callable[..., Awaitable[dict]] = enqueue_document,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> RunStats:
    state = state or sourcing_state
    stats = RunStats(source_id=descriptor.source_id)
    if not descriptor.enabled:
        stats.status = "disabled"
        return stats

    holder = f"{socket.gethostname()}-{os.getpid()}"
    lease = await state.acquire_lease(descriptor.source_id, holder)
    if lease is None:
        stats.status = "locked"
        return stats

    cursor: dict[str, Any] = dict(lease.get("cursor") or {})
    limit = max_documents or descriptor.max_documents_per_run
    mapper = MAPPERS.get(descriptor.endpoint_style)
    own_http = http is None
    http = http or PoliteClient(descriptor.rate_limit_rps)
    try:
        if mapper is None:
            raise NotImplementedError(f"no validator for {descriptor.endpoint_style!r}")
        known = await state.known_canonical_ids(descriptor.source_id)
        connector = connector_class(descriptor.endpoint_style)(descriptor, http, known)

        async for raw in connector.sync(cursor):
            stats.fetched += 1
            try:
                record = mapper(raw, descriptor.jurisdiction)
            except QuarantineError as exc:
                await state.quarantine(to_quarantine_doc(raw, str(exc), expected=exc.expected))
                stats.quarantined += 1
                stats.quarantined_unexpected += 0 if exc.expected else 1
                continue
            record = record.model_copy(
                update={
                    "license": descriptor.license,
                    "attribution": descriptor.attribution,
                    "is_official": descriptor.is_official,
                    "language": descriptor.language,
                }
            )

            try:
                data = await connector.fetch_binary(record.binary_url)
            except SourceUnavailableError as exc:
                await state.quarantine(
                    to_quarantine_doc(raw, f"download failed: {exc}", expected=False)
                )
                stats.download_failed += 1
                continue

            # ASI05: portals serve HTML error pages with 200 OK.
            check = validate_file(data, record.filename(), "application/pdf")
            if not check.valid:
                await state.quarantine(
                    to_quarantine_doc(raw, f"file check failed: {check.reason}", expected=False)
                )
                stats.quarantined += 1
                stats.quarantined_unexpected += 1
                continue

            await enqueue(
                file_data=data,
                filename=record.filename(),
                engagement_id=settings.global_engagement_id,
                doc_type="regulation",
                corpus_scope="global",
                confidentiality_level="public",
                source_system="scraper",
                title=record.instrument_name,
                tags=[record.instrument_type, str(record.year)],
                content_type="application/pdf",
                jurisdiction=record.jurisdiction,
                source_metadata=record.provenance(now()),
                skip_extraction=True,
            )
            connector.known.add(record.canonical_id)
            stats.enqueued += 1
            stats.enqueued_ids.append(record.canonical_id)
            if stats.enqueued >= limit:
                stats.stopped_at_limit = True
                break

        suspect = _is_suspect(
            stats,
            previously_succeeded=bool(lease.get("last_success_at")),
            delta_mode=bool(cursor.get("bulk_complete")),
        )
        stats.status = "suspect" if suspect else "completed"
        saved = await state.release(
            descriptor.source_id,
            success=True,
            suspect=suspect,
            cursor=connector.cursor_hint or cursor,
            stats=stats.to_dict(),
        )
    except Exception as exc:  # the source failed; record it, never crash the scheduler
        logger.exception("Sourcing run failed for %s", descriptor.source_id)
        stats.status = "failed"
        stats.error = f"{type(exc).__name__}: {exc}"
        saved = await state.release(
            descriptor.source_id, success=False, stats=stats.to_dict(), error=stats.error
        )
    finally:
        if own_http:
            await http.close()

    degraded = bool(saved) and int(saved.get("consecutive_failures", 0)) >= DEGRADED_AFTER
    record_sourcing_run(
        descriptor.source_id, stats.to_dict(), degraded, stats.status == "completed"
    )
    logger.info(
        "Sourcing %s: %s fetched=%d enqueued=%d quarantined=%d download_failed=%d",
        descriptor.source_id,
        stats.status,
        stats.fetched,
        stats.enqueued,
        stats.quarantined,
        stats.download_failed,
    )
    return stats
