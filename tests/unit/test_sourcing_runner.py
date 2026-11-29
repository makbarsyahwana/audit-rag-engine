"""Sourcing runner, connector walk, HTTP client, descriptors and back-off."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest

from src.config import settings
from src.sourcing import runner as runner_mod
from src.sourcing.connectors.base import SourcingConnector
from src.sourcing.connectors.peraturan_go_id import PeraturanGoIdConnector
from src.sourcing.descriptors import SourceDescriptor, load_descriptors
from src.sourcing.http import PoliteClient, SourceUnavailableError
from src.sourcing.models import RawRecord
from src.sourcing.state_store import SourcingStateStore

FIXTURES = Path(__file__).parents[1] / "fixtures" / "sourcing" / "peraturan"
PDF = b"%PDF-1.7\n" + b"0" * 2048


def descriptor(**overrides) -> SourceDescriptor:
    base = dict(
        source_id="peraturan_go_id",
        jurisdiction="ID",
        endpoint_style="html_peraturan_go_id",
        base_url="https://peraturan.go.id",
        doc_types=["uu"],
        schedule="0 3 * * 0",
        timezone="Asia/Jakarta",
        license="id-public-record",
    )
    base.update(overrides)
    return SourceDescriptor(**base)


def raw(n: int, *, pdf: bool = True, status: str = "Berlaku", number: Optional[str] = None):
    return RawRecord(
        source_id="peraturan_go_id",
        detail_url=f"https://peraturan.go.id/id/uu-no-{n}-tahun-2020",
        slug=f"/id/uu-no-{n}-tahun-2020",
        title=f"Undang-undang Nomor {n} Tahun 2020 Tentang Contoh",
        fields={"Nomor": number or str(n), "Tahun": "2020", "Status": status},
        binary_url=f"https://peraturan.go.id/files/uu-{n}.pdf" if pdf else None,
    )


class FakeState:
    def __init__(
        self, locked: bool = False, cursor: Optional[dict] = None, succeeded: bool = False
    ):
        self.locked = locked
        self.cursor = cursor or {}
        self.succeeded = succeeded
        self.quarantined: list[dict] = []
        self.released: list[dict] = []

    async def acquire_lease(self, source_id, holder, ttl_seconds=3600):
        if self.locked:
            return None
        return {
            "cursor": self.cursor,
            **({"last_success_at": datetime.now(UTC)} if self.succeeded else {}),
        }

    async def release(self, source_id, **kwargs):
        self.released.append(kwargs)
        return {"consecutive_failures": 0 if kwargs["success"] else 1}

    async def quarantine(self, doc):
        self.quarantined.append(doc)

    async def known_canonical_ids(self, source_id):
        return set()


def fake_connector(records: list[RawRecord], *, binaries: Optional[dict[str, Any]] = None):
    class Fake(SourcingConnector):
        endpoint_style = "html_peraturan_go_id"

        async def sync(self, cursor):
            for i, r in enumerate(records):
                self.cursor_hint = {"page": i + 1}
                yield r

        async def fetch_binary(self, url):
            value = (binaries or {}).get(url, PDF)
            if isinstance(value, Exception):
                raise value
            return value

    return Fake


@pytest.fixture
def enqueued(monkeypatch):
    calls: list[dict] = []

    async def fake_enqueue(**kwargs):
        calls.append(kwargs)
        return {"status": "queued"}

    return calls, fake_enqueue


async def run(monkeypatch, records, state, enqueue, **kw):
    monkeypatch.setattr(runner_mod, "connector_class", lambda style: fake_connector(records, **kw))
    return await runner_mod.run_source(
        descriptor(),
        state=state,
        http=object(),
        enqueue=enqueue,
        max_documents=kw.pop("limit", None) if "limit" in kw else None,
    )


async def test_clean_run_enqueues_into_global_corpus(monkeypatch, enqueued):
    calls, fake_enqueue = enqueued
    state = FakeState()
    stats = await run(monkeypatch, [raw(1), raw(2)], state, fake_enqueue)

    assert stats.status == "completed"
    assert stats.enqueued == 2
    call = calls[0]
    assert call["engagement_id"] == settings.global_engagement_id
    assert call["corpus_scope"] == "global"
    assert call["jurisdiction"] == "ID"
    assert call["skip_extraction"] is True
    assert call["source_metadata"].canonical_id == "id:uu:1:2020"
    assert call["source_metadata"].license == "id-public-record"
    assert state.released[-1]["success"] is True
    assert state.released[-1]["cursor"] == {"page": 2}


async def test_expected_quarantines_do_not_make_a_run_suspect(monkeypatch, enqueued):
    _, fake_enqueue = enqueued
    state = FakeState()
    records = [raw(i, pdf=i % 2 == 0) for i in range(1, 13)]  # half without PDFs
    stats = await run(monkeypatch, records, state, fake_enqueue)
    assert stats.quarantined == 6
    assert stats.status == "completed"
    assert all(q["expected"] for q in state.quarantined)


async def test_unexpected_failures_freeze_the_cursor(monkeypatch, enqueued):
    _, fake_enqueue = enqueued
    state = FakeState()
    records = [raw(i, status="???") if i <= 4 else raw(i) for i in range(1, 13)]
    stats = await run(monkeypatch, records, state, fake_enqueue)
    assert stats.status == "suspect"
    assert state.released[-1]["suspect"] is True


async def test_html_error_page_served_as_pdf_is_quarantined(monkeypatch, enqueued):
    calls, fake_enqueue = enqueued
    state = FakeState()
    bad = {"https://peraturan.go.id/files/uu-1.pdf": b"<html>Maintenance</html>"}
    stats = await run(monkeypatch, [raw(1), raw(2)], state, fake_enqueue, binaries=bad)
    assert stats.enqueued == 1
    assert "file check failed" in state.quarantined[0]["reason"]
    assert len(calls) == 1


async def test_download_failure_is_quarantined_and_counted(monkeypatch, enqueued):
    _, fake_enqueue = enqueued
    state = FakeState()
    failing = {"https://peraturan.go.id/files/uu-1.pdf": SourceUnavailableError("timeout")}
    stats = await run(monkeypatch, [raw(1), raw(2)], state, fake_enqueue, binaries=failing)
    assert stats.download_failed == 1
    assert stats.enqueued == 1


async def test_run_stops_at_the_document_limit(monkeypatch, enqueued):
    calls, fake_enqueue = enqueued
    state = FakeState()
    monkeypatch.setattr(
        runner_mod, "connector_class", lambda s: fake_connector([raw(i) for i in range(1, 6)])
    )
    stats = await runner_mod.run_source(
        descriptor(), state=state, http=object(), enqueue=fake_enqueue, max_documents=2
    )
    assert stats.enqueued == 2
    assert stats.stopped_at_limit is True
    assert state.released[-1]["cursor"] == {"page": 2}


async def test_locked_and_disabled_sources_do_nothing(monkeypatch, enqueued):
    _, fake_enqueue = enqueued
    locked = await runner_mod.run_source(
        descriptor(), state=FakeState(locked=True), enqueue=fake_enqueue
    )
    assert locked.status == "locked"
    disabled = await runner_mod.run_source(
        descriptor(enabled=False), state=FakeState(), enqueue=fake_enqueue
    )
    assert disabled.status == "disabled"


async def test_a_crashing_source_is_recorded_as_failed(monkeypatch, enqueued):
    _, fake_enqueue = enqueued
    state = FakeState()

    async def boom(**kwargs):
        raise RuntimeError("queue down")

    monkeypatch.setattr(runner_mod, "connector_class", lambda s: fake_connector([raw(1)]))
    stats = await runner_mod.run_source(descriptor(), state=state, http=object(), enqueue=boom)
    assert stats.status == "failed"
    assert "queue down" in stats.error
    assert state.released[-1]["success"] is False


# -- connector walk ---------------------------------------------------------


class FakeHttp:
    def __init__(self, pages: dict[str, str]):
        self.pages = pages
        self.requested: list[str] = []

    async def get_text(self, url):
        self.requested.append(url)
        return self.pages.get(url, "<html></html>")

    async def get_bytes(self, url):
        return PDF


def listing_pages():
    listing = (FIXTURES / "listing_uu_page1.html").read_text()
    return {"https://peraturan.go.id/uu?page=1": listing}


async def test_bulk_walk_skips_known_instruments():
    from src.sourcing.connectors.peraturan_go_id import parse_listing

    slugs = parse_listing(listing_pages()["https://peraturan.go.id/uu?page=1"])
    known = {f"id:uu:{s.split('-no-')[1].split('-tahun-')[0]}:{s[-4:]}" for s in slugs[:5]}
    http = FakeHttp(listing_pages())
    conn = PeraturanGoIdConnector(descriptor(), http, known)
    records = [r async for r in conn.sync({})]
    assert len(records) == len(slugs) - 5
    assert conn.cursor_hint["bulk_complete"] is True


async def test_delta_walk_stops_at_a_page_with_nothing_new():
    from src.sourcing.connectors.peraturan_go_id import parse_listing
    from src.sourcing.models import canonical_from_slug

    slugs = parse_listing(listing_pages()["https://peraturan.go.id/uu?page=1"])
    http = FakeHttp(listing_pages())
    conn = PeraturanGoIdConnector(descriptor(), http, {canonical_from_slug(s) for s in slugs})
    records = [r async for r in conn.sync({"bulk_complete": True})]
    assert records == []
    assert http.requested == ["https://peraturan.go.id/uu?page=1"]


# -- HTTP client ------------------------------------------------------------


async def test_client_retries_transient_errors_with_backoff():
    responses = iter([httpx.Response(503), httpx.Response(200, text="ok")])
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    client = PoliteClient(
        100,
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda req: next(responses))),
        sleep=fake_sleep,
    )
    assert await client.get_text("https://example.test/x") == "ok"
    assert 1 in sleeps  # 2**0 back-off after the 503
    await client.close()


async def test_client_does_not_retry_not_found():
    client = PoliteClient(
        100, client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    )
    with pytest.raises(SourceUnavailableError, match="404"):
        await client.get_text("https://example.test/missing")
    assert client.requests_made == 1
    await client.close()


async def test_client_spaces_requests_to_the_rate_limit():
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    client = PoliteClient(
        0.5,
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
        sleep=fake_sleep,
    )
    await client.get_text("https://example.test/a")
    await client.get_text("https://example.test/b")
    assert sleeps and 1.5 < sleeps[-1] <= 2.0
    await client.close()


# -- descriptors and back-off ----------------------------------------------


def test_shipped_descriptors_load_and_only_verified_sources_are_enabled():
    descriptors = {d.source_id: d for d in load_descriptors()}
    assert descriptors["peraturan_go_id"].enabled is True
    assert descriptors["kemenkeu_feed"].enabled is False


def test_schedule_is_read_in_jakarta_time():
    trigger = descriptor().trigger()
    start = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)  # a Sunday
    fire = trigger.get_next_fire_time(None, start)
    assert fire.weekday() == 6 and fire.hour == 3  # Sunday 03:00 WIB
    assert fire.utcoffset() == timedelta(hours=7)


@pytest.mark.parametrize(
    "expr,weekday,hour",
    [("0 3 * * 7", 6, 3), ("0 4 * * *", 0, 4), ("30 2 * * 1-5", 0, 2), ("0 5 * * 1", 0, 5)],
)
def test_standard_cron_weekday_numbering(expr, weekday, hour):
    from src.sourcing.descriptors import cron_trigger

    start = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)  # Sunday 07:00 WIB
    fire = cron_trigger(expr, "Asia/Jakarta").get_next_fire_time(None, start)
    assert (fire.weekday(), fire.hour) == (weekday, hour)


@pytest.mark.parametrize(
    "bad", [{"schedule": "not cron"}, {"timezone": "Mars/Base"}, {"rate_limit_rps": 50}]
)
def test_invalid_descriptors_are_rejected(bad):
    with pytest.raises(ValueError):
        descriptor(**bad)


def test_backoff_policy():
    now = datetime(2026, 11, 29, 12, tzinfo=UTC)
    assert SourcingStateStore.should_skip_scheduled(None, now) is None
    assert "degraded" in SourcingStateStore.should_skip_scheduled({"status": "degraded"}, now)
    recent = {"consecutive_failures": 3, "last_run_at": now - timedelta(hours=2)}
    assert "daily" in SourcingStateStore.should_skip_scheduled(recent, now)
    old = {"consecutive_failures": 3, "last_run_at": now - timedelta(hours=30)}
    assert SourcingStateStore.should_skip_scheduled(old, now) is None
