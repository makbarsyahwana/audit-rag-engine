"""Records harvested from legal sources and the rules that validate them."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.models.document import DocumentStatus, SourceProvenance


class QuarantineError(ValueError):
    """A record that must not be ingested; the reason is stored with the raw payload.

    ``expected`` marks gaps that are normal for the source (e.g. old
    instruments the portal never digitised). Expected quarantines do not
    count toward the run's suspect ratio; unexpected ones (parse or mapping
    failures) do, because they usually mean the page layout changed.
    """

    def __init__(self, reason: str, *, expected: bool = False) -> None:
        super().__init__(reason)
        self.expected = expected


class RawRecord(BaseModel):
    """What a connector scraped, before validation. Kept verbatim in quarantine."""

    source_id: str
    detail_url: str
    slug: str = ""
    title: str = ""
    fields: dict[str, str] = Field(default_factory=dict)
    binary_url: Optional[str] = None
    relations: dict[str, list[str]] = Field(default_factory=dict)


class SourcedRecord(BaseModel):
    """A validated legal instrument, ready to download and enqueue."""

    source_id: str
    jurisdiction: str
    canonical_id: str
    instrument_name: str
    instrument_type: str
    number: str
    year: int
    status: DocumentStatus
    enacted_on: Optional[date] = None
    gazette_number: Optional[str] = None  # Lembaran Negara (LN)
    gazette_supplement: Optional[str] = None  # Tambahan Lembaran Negara (TLN)
    source_url: str
    binary_url: str
    relations: dict[str, list[str]] = Field(default_factory=dict)
    license: str = "id-public-record"
    attribution: str = ""
    is_official: bool = True
    language: str = "id"

    def filename(self) -> str:
        return f"{self.canonical_id.replace(':', '-')}.pdf"

    def provenance(self, retrieved_at: datetime) -> SourceProvenance:
        return SourceProvenance(
            source_id=self.source_id,
            source_url=self.source_url,
            canonical_id=self.canonical_id,
            license=self.license,
            attribution=self.attribution,
            is_official=self.is_official,
            retrieved_at=retrieved_at,
            language=self.language,
            document_status=self.status,
            relations=self.relations,
        )


# ---------------------------------------------------------------------------
# peraturan.go.id mapping (SOURCING_STRATEGY_ID.md §3)
# ---------------------------------------------------------------------------

# /id/{type}-no-{number}-tahun-{year}
SLUG_RE = re.compile(r"^/id/(?P<type>[a-z]+)-no-(?P<number>[0-9a-z.\-]+?)-tahun-(?P<year>\d{4})$")

_MONTHS = {
    "januari": 1,
    "februari": 2,
    "maret": 3,
    "april": 4,
    "mei": 5,
    "juni": 6,
    "juli": 7,
    "agustus": 8,
    "september": 9,
    "oktober": 10,
    "november": 11,
    "desember": 12,
}


def canonical_from_slug(slug: str) -> Optional[str]:
    """``/id/uu-no-27-tahun-2022`` → ``id:uu:27:2022`` (None if not a detail slug)."""
    m = SLUG_RE.match(slug)
    if not m:
        return None
    return f"id:{m['type']}:{m['number']}:{m['year']}"


def parse_indonesian_date(value: str) -> Optional[date]:
    """``17 Oktober 2022`` → date(2022, 10, 17); None when unparseable."""
    m = re.match(r"^\s*(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\s*$", value or "")
    if not m:
        return None
    month = _MONTHS.get(m.group(2).lower())
    if not month:
        return None
    try:
        return date(int(m.group(3)), month, int(m.group(1)))
    except ValueError:
        return None


def map_status(raw: str) -> DocumentStatus:
    """Map the portal's status text; anything unrecognised is quarantined, not guessed."""
    value = (raw or "").strip().lower()
    if value == "berlaku":
        return DocumentStatus.ACTIVE
    if "dicabut" in value or "tidak berlaku" in value:
        return DocumentStatus.REPEALED
    raise QuarantineError(f"unknown status {raw!r}")


def map_peraturan_record(raw: RawRecord, jurisdiction: str = "ID") -> SourcedRecord:
    """Validate a scraped peraturan.go.id detail page. Raises QuarantineError."""
    canonical = canonical_from_slug(raw.slug)
    if not canonical:
        raise QuarantineError(f"cannot derive canonical_id from {raw.slug!r}")
    m = SLUG_RE.match(raw.slug)
    assert m is not None
    number, year = m["number"], int(m["year"])

    fields = raw.fields
    table_number = fields.get("Nomor", "").strip()
    table_year = fields.get("Tahun", "").strip()
    if table_number and table_number.lower() != number.lower():
        raise QuarantineError(f"slug number {number!r} != page number {table_number!r}")
    if table_year and table_year != str(year):
        raise QuarantineError(f"slug year {year} != page year {table_year!r}")

    name = raw.title.strip()
    if not name:
        jenis = fields.get("Jenis/Bentuk Peraturan", "").title()
        about = fields.get("Tentang", "").title()
        if jenis and about:
            name = f"{jenis} Nomor {number} Tahun {year} Tentang {about}"
    if not name:
        raise QuarantineError("empty instrument name")

    if not raw.binary_url:
        # Common for pre-1975 instruments that were never digitised.
        raise QuarantineError("no PDF link on the detail page", expected=True)

    return SourcedRecord(
        source_id=raw.source_id,
        jurisdiction=jurisdiction,
        canonical_id=canonical,
        instrument_name=name,
        instrument_type=m["type"],
        number=number,
        year=year,
        status=map_status(fields.get("Status", "")),
        enacted_on=parse_indonesian_date(fields.get("Ditetapkan Tanggal", "")),
        gazette_number=fields.get("Nomor Pengundangan") or None,
        gazette_supplement=fields.get("Nomor Tambahan") or None,
        source_url=raw.detail_url,
        binary_url=raw.binary_url,
        relations={
            key: [c for c in (canonical_from_slug(s) for s in slugs) if c]
            for key, slugs in raw.relations.items()
        },
    )


def to_quarantine_doc(raw: RawRecord, reason: str, *, expected: bool) -> dict[str, Any]:
    return {
        "source_id": raw.source_id,
        "canonical_id": canonical_from_slug(raw.slug),
        "detail_url": raw.detail_url,
        "reason": reason,
        "expected": expected,
        "raw": raw.model_dump(),
    }
