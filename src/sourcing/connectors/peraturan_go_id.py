"""peraturan.go.id connector — paginated listing walk + detail-page parse.

The portal has no API (verified 2026-07 and 2026-11): listings are HTML at
``/{type}?page=N`` and each instrument has a detail page
``/id/{type}-no-{n}-tahun-{year}`` with a metadata table, relation lists
(amended by, revokes, implementing regulations) and the PDF link. The PDF
href is read from the page, never derived from the slug (the file names do
not follow the slug).
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator
from typing import Any, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from src.sourcing.connectors.base import SourcingConnector
from src.sourcing.models import SLUG_RE, RawRecord

logger = logging.getLogger(__name__)

# Relation labels on detail pages → stable keys.
RELATION_KEYS = {
    "diubah oleh": "amended_by",
    "mengubah": "amends",
    "dicabut oleh": "revoked_by",
    "dicabut": "revoked_by",
    "mencabut": "revokes",
    "dilaksanakan oleh (peraturan pelaksana)": "implemented_by",
    "dilaksanakan oleh": "implemented_by",
    "melaksanakan": "implements",
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_listing(html: str) -> list[str]:
    """Detail slugs on a listing page, in page order, de-duplicated."""
    soup = BeautifulSoup(html, "lxml")
    seen: dict[str, None] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].split("?")[0].split("#")[0]
        if SLUG_RE.match(href):
            seen.setdefault(href, None)
    return list(seen)


def parse_detail(html: str, detail_url: str, source_id: str) -> RawRecord:
    """Extract the metadata table, relations and PDF link from a detail page."""
    soup = BeautifulSoup(html, "lxml")
    slug = "/" + detail_url.split("://", 1)[-1].split("/", 1)[-1].split("?")[0]

    fields: dict[str, str] = {}
    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            th, td = row.find("th"), row.find("td")
            if th and td:
                fields.setdefault(_clean(th.get_text(" ")), _clean(td.get_text(" ")))

    h1 = soup.find("h1")
    title = _clean(h1.get_text(" ")) if h1 else ""

    pdf = soup.find("a", href=re.compile(r"\.pdf(\?|$)", re.IGNORECASE))
    binary_url = urljoin(detail_url, pdf["href"]) if pdf else None

    relations: dict[str, list[str]] = {}
    for label in soup.find_all("b"):
        key = RELATION_KEYS.get(_clean(label.get_text(" ")).rstrip(" :").lower())
        if not key:
            continue
        ul = label.find_next_sibling("ul")
        if not ul:
            continue
        slugs = relations.setdefault(key, [])
        for a in ul.find_all("a", href=True):
            href = a["href"].split("?")[0]
            if SLUG_RE.match(href) and href not in slugs:
                slugs.append(href)

    return RawRecord(
        source_id=source_id,
        detail_url=detail_url,
        slug=slug,
        title=title,
        fields=fields,
        binary_url=binary_url,
        relations=relations,
    )


class PeraturanGoIdConnector(SourcingConnector):
    """Walk listings type by type (newest first).

    Bulk mode resumes from the cursor and skips instruments already ingested.
    Once every type has been walked (``bulk_complete``), runs switch to delta
    mode: each type is read from page 1 and the walk stops at the first page
    with nothing new.

    Cursor: ``{"doc_type": "uu", "page": 3, "done_types": [...], "bulk_complete": false}``.
    """

    endpoint_style = "html_peraturan_go_id"

    async def sync(self, cursor: dict[str, Any]) -> AsyncIterator[RawRecord]:
        types: list[str] = list(self.descriptor.doc_types)
        delta = bool(cursor.get("bulk_complete"))
        done = set() if delta else set(cursor.get("done_types", []))
        start_type: Optional[str] = None if delta else cursor.get("doc_type")
        start_page = 1 if delta else int(cursor.get("page", 1))

        for doc_type in types:
            if doc_type in done:
                continue
            page = start_page if doc_type == start_type else 1
            while True:
                url = f"{self.descriptor.base_url.rstrip('/')}/{doc_type}?page={page}"
                slugs = parse_listing(await self.http.get_text(url))
                if not slugs:
                    break
                new = [s for s in slugs if not self.is_known(s)]
                self.cursor_hint = {
                    "doc_type": doc_type,
                    "page": page,
                    "done_types": sorted(done),
                    "bulk_complete": delta,
                }
                if delta and not new:
                    break  # newest-first listing: nothing newer beyond this page
                for slug in new:
                    detail_url = urljoin(self.descriptor.base_url, slug)
                    detail = await self.http.get_text(detail_url)
                    yield parse_detail(detail, detail_url, self.descriptor.source_id)
                page += 1
            done.add(doc_type)
            self.cursor_hint = {
                "doc_type": None,
                "page": 1,
                "done_types": sorted(done),
                "bulk_complete": delta or set(types) <= done,
            }

    async def fetch_binary(self, url: str) -> bytes:
        return await self.http.get_bytes(url)
