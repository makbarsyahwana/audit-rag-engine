"""Phase 0 OCR spike (SOURCING_STRATEGY_ID.md §6 item 1).

Downloads ~20 peraturan.go.id PDFs stratified by decade (taken from the probe
report), measures how many are image scans without a text layer, and how long
Docling takes per document with OCR on (en + id).

Usage:
    python scripts/sourcing_spike/ocr_spike.py PROBE_REPORT OUT_DIR [--per-decade 3]

Writes OUT_DIR/ocr_report.json and OUT_DIR/texts/<canonical>.md (Markdown
export, reused by the embedding benchmark).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pypdfium2 as pdfium  # noqa: E402

from src.ingestion.chunker import chunk_document  # noqa: E402
from src.ingestion.converter import convert_document, create_converter  # noqa: E402
from src.sourcing.http import PoliteClient  # noqa: E402

BASE = "https://peraturan.go.id"
# Always included: the laws the embedding benchmark questions are written against.
ANCHORS = {
    "id:uu:27:2022": f"{BASE}/files/Salinan+UU+Nomor+27+Tahun+2022.pdf",
    "id:uu:11:2008": f"{BASE}/files/UU+11+Tahun+2008.pdf",
    "id:uu:13:2003": f"{BASE}/files/UU+13-2003.pdf",
}
SCANNED_CHARS_PER_PAGE = 100


def text_layer_chars_per_page(pdf_bytes: bytes) -> tuple[int, float]:
    pdf = pdfium.PdfDocument(pdf_bytes)
    pages = len(pdf)
    chars = sum(len(pdf[i].get_textpage().get_text_range().strip()) for i in range(pages))
    return pages, chars / max(pages, 1)


async def main(probe: Path, out: Path, per_decade: int) -> None:
    report = json.loads(probe.read_text())
    by_decade: dict[int, list[dict]] = defaultdict(list)
    for rec in report["records"]:
        if rec.get("ok") and rec.get("pdf"):
            by_decade[rec["year"] // 10 * 10].append(rec)
    sample = {cid: url for cid, url in ANCHORS.items()}
    for decade in sorted(by_decade):
        for rec in by_decade[decade][:per_decade]:
            sample.setdefault(rec["canonical_id"], rec["pdf"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "texts").mkdir(exist_ok=True)
    converter = create_converter(do_ocr=True)
    http = PoliteClient(0.5, timeout_s=120)
    rows = []
    try:
        for canonical_id, url in sample.items():
            row: dict = {"canonical_id": canonical_id, "url": url}
            try:
                data = await http.get_bytes(url)
                row["bytes"] = len(data)
                row["is_pdf"] = data[:5] == b"%PDF-"
                if not row["is_pdf"]:
                    row["error"] = "not a PDF (portal returned something else)"
                    rows.append(row)
                    continue
                pages, cpp = text_layer_chars_per_page(data)
                row.update(
                    pages=pages,
                    text_layer_chars_per_page=round(cpp),
                    scanned=cpp < SCANNED_CHARS_PER_PAGE,
                )
                with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
                    tmp.write(data)
                    tmp.flush()
                    t0 = time.time()
                    doc = convert_document(tmp.name, converter=converter)
                    row["convert_seconds"] = round(time.time() - t0, 1)
                markdown = doc.export_to_markdown()
                row["markdown_chars"] = len(markdown)
                row["chunks"] = len(chunk_document(doc))
                (out / "texts" / f"{canonical_id.replace(':', '-')}.md").write_text(markdown)
            except Exception as exc:  # report, keep going
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        await http.close()

    done = [r for r in rows if "convert_seconds" in r]
    scanned = [r for r in done if r["scanned"]]
    summary = {
        "documents": len(rows),
        "converted": len(done),
        "errors": [r for r in rows if "error" in r],
        "scanned_pct": round(100 * len(scanned) / max(len(done), 1), 1),
        "seconds_per_doc_text_layer": round(
            statistics.median([r["convert_seconds"] for r in done if not r["scanned"]] or [0]), 1
        ),
        "seconds_per_doc_scanned": round(
            statistics.median([r["convert_seconds"] for r in scanned] or [0]), 1
        ),
        "seconds_per_page_scanned": round(
            statistics.median([r["convert_seconds"] / max(r["pages"], 1) for r in scanned] or [0]),
            2,
        ),
        "chunks_per_doc_median": statistics.median([r["chunks"] for r in done] or [0]),
        "scanned_chars_per_page_after_ocr": [
            round(r["markdown_chars"] / max(r["pages"], 1)) for r in scanned
        ],
    }
    (out / "ocr_report.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("probe_report", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-decade", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(main(args.probe_report, args.out, args.per_decade))
