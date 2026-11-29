"""peraturan.go.id parser and record validation, against saved pages (2026-11-29)."""

from datetime import date
from pathlib import Path

import pytest

from src.models.document import DocumentStatus
from src.sourcing.connectors.peraturan_go_id import parse_detail, parse_listing
from src.sourcing.models import (
    QuarantineError,
    canonical_from_slug,
    map_peraturan_record,
    map_status,
    parse_indonesian_date,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "sourcing" / "peraturan"
BASE = "https://peraturan.go.id"


def page(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def detail(slug: str):
    return parse_detail(page(f"{slug}.html"), f"{BASE}/id/{slug}", "peraturan_go_id")


def test_listing_yields_detail_slugs_in_order_without_duplicates():
    slugs = parse_listing(page("listing_uu_page1.html"))
    assert len(slugs) == len(set(slugs))
    assert 15 <= len(slugs) <= 20
    assert all(s.startswith("/id/uu-no-") for s in slugs)


def test_detail_metadata_and_pdf_link():
    raw = detail("uu-no-27-tahun-2022")
    assert raw.title == "Undang-undang Nomor 27 Tahun 2022 Tentang Pelindungan Data Pribadi"
    assert raw.fields["Status"] == "Berlaku"
    assert raw.fields["Nomor Pengundangan"] == "196"
    # The real file name, which does not follow the slug.
    assert raw.binary_url == f"{BASE}/files/Salinan+UU+Nomor+27+Tahun+2022.pdf"


def test_detail_relations_amended_and_implemented():
    raw = detail("uu-no-11-tahun-2008")
    assert raw.relations["amended_by"] == ["/id/uu-no-19-tahun-2016", "/id/uu-no-1-tahun-2024"]
    assert raw.relations["implemented_by"] == ["/id/pp-no-82-tahun-2012"]


def test_detail_relations_are_deduplicated():
    raw = detail("uu-no-13-tahun-2003")
    revokes = raw.relations["revokes"]
    assert len(revokes) == len(set(revokes))
    assert "/id/uu-no-25-tahun-1997" in revokes


def test_record_mapping():
    rec = map_peraturan_record(detail("uu-no-27-tahun-2022"))
    assert rec.canonical_id == "id:uu:27:2022"
    assert rec.instrument_type == "uu"
    assert rec.year == 2022
    assert rec.status == DocumentStatus.ACTIVE
    assert rec.enacted_on == date(2022, 10, 17)
    assert rec.gazette_number == "196"
    assert rec.gazette_supplement == "6820"
    assert rec.filename() == "id-uu-27-2022.pdf"


def test_relations_are_stored_as_canonical_ids():
    rec = map_peraturan_record(detail("uu-no-11-tahun-2008"))
    assert rec.relations["amended_by"] == ["id:uu:19:2016", "id:uu:1:2024"]
    assert rec.relations["implemented_by"] == ["id:pp:82:2012"]
    prov = rec.provenance(retrieved_at=__import__("datetime").datetime(2026, 11, 29))
    assert prov.canonical_id == "id:uu:11:2008"
    assert prov.relations["amended_by"][0] == "id:uu:19:2016"


def test_missing_pdf_is_an_expected_quarantine():
    raw = detail("uu-no-27-tahun-2022").model_copy(update={"binary_url": None})
    with pytest.raises(QuarantineError) as exc:
        map_peraturan_record(raw)
    assert exc.value.expected is True


def test_number_mismatch_is_quarantined():
    raw = detail("uu-no-27-tahun-2022")
    raw.fields["Nomor"] = "28"
    with pytest.raises(QuarantineError) as exc:
        map_peraturan_record(raw)
    assert exc.value.expected is False


def test_unknown_status_is_quarantined_not_guessed():
    raw = detail("uu-no-27-tahun-2022")
    raw.fields["Status"] = "Dalam Proses"
    with pytest.raises(QuarantineError, match="unknown status"):
        map_peraturan_record(raw)


def test_empty_name_is_quarantined():
    raw = detail("uu-no-27-tahun-2022").model_copy(update={"title": ""})
    raw.fields.pop("Tentang")
    with pytest.raises(QuarantineError, match="empty instrument name"):
        map_peraturan_record(raw)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("Berlaku", DocumentStatus.ACTIVE),
        ("Tidak Berlaku Dicabut Oleh : Undang-Undang Nomor 7 Tahun 2017", DocumentStatus.REPEALED),
    ],
)
def test_status_values_seen_on_the_portal(value, expected):
    assert map_status(value) == expected


def test_helpers():
    assert canonical_from_slug("/id/perppu-no-1-tahun-2022") == "id:perppu:1:2022"
    assert canonical_from_slug("/uu?page=2") is None
    assert parse_indonesian_date("21 April 2008") == date(2008, 4, 21)
    assert parse_indonesian_date("") is None
    assert parse_indonesian_date("31 Februari 2020") is None


def test_perppu_fixture_maps():
    rec = map_peraturan_record(detail("perppu-no-1-tahun-2022"))
    assert rec.canonical_id == "id:perppu:1:2022"
    assert rec.binary_url.startswith(BASE)
