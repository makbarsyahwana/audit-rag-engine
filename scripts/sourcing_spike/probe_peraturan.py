"""Phase 0 probe of peraturan.go.id (SOURCING_STRATEGY_ID.md §6 items 3, 5, 6, 7).

Samples listing pages across instrument types and age, parses detail pages
with the production parser and reports:
  - parse / PDF-link / canonical_id success rates
  - status values seen (anything unmapped would be quarantined)
  - how often amendment and implementing-regulation links are present
  - mapping failures with reasons

Usage:
    python scripts/sourcing_spike/probe_peraturan.py OUT_DIR [--per-page N]

Writes OUT_DIR/probe_report.json and a few raw pages under OUT_DIR/fixtures/.
Polite: 0.5 requests/second.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.sourcing.connectors.peraturan_go_id import parse_detail, parse_listing  # noqa: E402
from src.sourcing.http import PoliteClient, SourceUnavailableError  # noqa: E402
from src.sourcing.models import QuarantineError, map_peraturan_record  # noqa: E402

BASE = "https://peraturan.go.id"
# (type, listing pages): page 1 is newest; later pages reach back decades.
SAMPLES = {
    "uu": [1, 25, 60, 90],
    "perppu": [1, 3],
    "pp": [1, 80, 200],
    "perpres": [1, 50, 120],
}


async def main(out: Path, per_page: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "fixtures").mkdir(exist_ok=True)
    http = PoliteClient(0.5)
    report: dict = {"pages": [], "records": [], "failures": []}
    statuses: Counter = Counter()
    try:
        for doc_type, pages in SAMPLES.items():
            for page in pages:
                url = f"{BASE}/{doc_type}?page={page}"
                try:
                    slugs = parse_listing(await http.get_text(url))
                except SourceUnavailableError as exc:
                    report["pages"].append({"url": url, "error": str(exc)})
                    continue
                report["pages"].append({"url": url, "slugs": len(slugs)})
                for slug in slugs[:per_page]:
                    detail_url = BASE + slug
                    try:
                        html = await http.get_text(detail_url)
                    except SourceUnavailableError as exc:
                        report["failures"].append(
                            {"url": detail_url, "stage": "fetch", "reason": str(exc)}
                        )
                        continue
                    raw = parse_detail(html, detail_url, "peraturan_go_id")
                    statuses[raw.fields.get("Status", "<missing>")] += 1
                    if len([r for r in report["records"] if r["type"] == doc_type]) < 1:
                        (out / "fixtures" / f"{slug.strip('/').replace('/', '_')}.html").write_text(
                            html
                        )
                    entry = {
                        "type": doc_type,
                        "listing_page": page,
                        "slug": slug,
                        "has_pdf": bool(raw.binary_url),
                        "pdf": raw.binary_url,
                        "status": raw.fields.get("Status"),
                        "relations": {k: len(v) for k, v in raw.relations.items()},
                        "fields": sorted(raw.fields),
                    }
                    try:
                        rec = map_peraturan_record(raw)
                        entry.update(
                            ok=True,
                            canonical_id=rec.canonical_id,
                            year=rec.year,
                            enacted_on=str(rec.enacted_on) if rec.enacted_on else None,
                        )
                    except QuarantineError as exc:
                        entry.update(ok=False, reason=str(exc))
                        report["failures"].append(
                            {"url": detail_url, "stage": "map", "reason": str(exc)}
                        )
                    report["records"].append(entry)
                    status = f"ok={entry.get('ok')} pdf={entry['has_pdf']}"
                    print(f"{doc_type:8} p{page:<4} {slug:40} {status}", flush=True)
    finally:
        await http.close()

    recs = report["records"]
    n = len(recs) or 1
    report["summary"] = {
        "detail_pages": len(recs),
        "requests": http.requests_made,
        "mapped_ok_pct": round(100 * sum(r.get("ok", False) for r in recs) / n, 1),
        "pdf_link_pct": round(100 * sum(r["has_pdf"] for r in recs) / n, 1),
        "enacted_date_pct": round(100 * sum(bool(r.get("enacted_on")) for r in recs) / n, 1),
        "status_values": dict(statuses),
        "with_relations_pct": round(100 * sum(bool(r["relations"]) for r in recs) / n, 1),
        "relation_kinds": dict(Counter(k for r in recs for k in r["relations"])),
        "years": dict(sorted(Counter((r.get("year") or 0) // 10 * 10 for r in recs).items())),
    }
    (out / "probe_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-page", type=int, default=9)
    args = parser.parse_args()
    asyncio.run(main(args.out, args.per_page))
