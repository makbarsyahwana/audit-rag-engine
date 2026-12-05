"""Re-index payloads rebuild what enqueue_document sent, provenance included."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "reindex_documents",
    Path(__file__).resolve().parents[2] / "scripts" / "reindex_documents.py",
)
reindex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reindex)


def _doc(**meta):
    return {
        "_id": "doc-1",
        "engagement_id": "__global__",
        "source_path": "__global__/doc-1/id-uu-27-2022.pdf",
        "filename": "id-uu-27-2022.pdf",
        "doc_type": "regulation",
        "corpus_scope": "global",
        "source_system": "scraper",
        "mime_type": "application/pdf",
        "metadata": {"title": "UU 27/2022", **meta},
    }


def test_scraped_document_keeps_its_provenance_and_jurisdiction():
    payload = reindex.build_payload(
        _doc(
            source_url="https://peraturan.go.id/id/uu-no-27-tahun-2022",
            canonical_id="id:uu:27:2022",
            license="id-public-record",
            is_official=True,
        ),
        "ID",
        extract=False,
    )
    assert payload["document_id"] == "doc-1"
    assert payload["jurisdiction"] == "ID"
    assert payload["source_metadata"]["canonical_id"] == "id:uu:27:2022"
    assert payload["source_metadata"]["source_url"].startswith("https://peraturan.go.id")
    assert payload["skip_extraction"] is True


def test_uploaded_document_has_no_provenance():
    payload = reindex.build_payload(_doc(), None, extract=True)
    assert payload["source_metadata"] is None
    assert payload["skip_extraction"] is False
