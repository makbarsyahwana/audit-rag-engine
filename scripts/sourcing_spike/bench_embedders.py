"""Phase 0 embedding benchmark (SOURCING_STRATEGY.md §5, SOURCING_STRATEGY_ID.md §5).

English auditor questions must retrieve the right article (Pasal) of
Indonesian statutes. Each statute text from the OCR spike is split into
articles; every article of every statute is a candidate, and each question
has one gold article. Reports recall@1/5/10 and MRR per model.

Usage:
    python scripts/sourcing_spike/bench_embedders.py TEXTS_DIR GOLD_JSON OUT_JSON

GOLD_JSON: [{"q": "...", "doc": "id-uu-27-2022", "pasal": 46, "check": "3 x 24"}]
"check" is a phrase that must appear in the gold article; questions whose
check fails are reported and excluded, so a mis-split article cannot skew
the scores.

Models (skipped with a note when unavailable):
  qwen3-embedding-8b       OpenRouter (current EMBEDDING_MODEL), 1536 dims
  text-embedding-3-small   OpenRouter, 1536 dims
  bge-m3                   local Ollama (http://localhost:11434), 1024 dims
"""

from __future__ import annotations

import asyncio
import difflib
import json
import math
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import settings  # noqa: E402

OPENROUTER = "https://openrouter.ai/api/v1"
MODELS = [
    {
        "name": "qwen3-embedding-8b",
        "base": OPENROUTER,
        "model": "qwen/qwen3-embedding-8b",
        "dims": 1536,
        "key": "openrouter",
    },
    {
        "name": "text-embedding-3-small",
        "base": OPENROUTER,
        "model": "openai/text-embedding-3-small",
        "dims": 1536,
        "key": "openrouter",
    },
    {
        "name": "bge-m3",
        "base": "http://localhost:11434/v1",
        "model": "bge-m3",
        "dims": None,
        "key": None,
    },
]
PASAL_RE = re.compile(r"^\s*(?:#+\s*)?Pasal\s+(\d+)\s*$", re.MULTILINE | re.IGNORECASE)
MAX_CHARS = 2000  # roughly the 512-token chunk the pipeline produces


def split_articles(doc_id: str, text: str) -> list[dict]:
    marks = list(PASAL_RE.finditer(text))
    articles = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.start() : end].strip()
        articles.append({"doc": doc_id, "pasal": int(m.group(1)), "text": body[:MAX_CHARS]})
    return articles


async def embed(client: httpx.AsyncClient, spec: dict, texts: list[str]) -> list[list[float]]:
    headers = {}
    if spec["key"] == "openrouter":
        headers["Authorization"] = f"Bearer {settings.openrouter_api_key}"
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 64):
        body = {"model": spec["model"], "input": texts[i : i + 64]}
        if spec["dims"]:
            body["dimensions"] = spec["dims"]
        r = await client.post(f"{spec['base']}/embeddings", json=body, headers=headers)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        vectors.extend(d["embedding"] for d in data)
    return vectors


def phrase_present(phrase: str, text: str, min_ratio: float = 0.8) -> bool:
    """Typo-tolerant check: every word of *phrase* has a close match in *text*.

    The portal's PDF text layers carry the publisher's OCR slips
    ("persetqjuan" for "persetujuan"), so exact matching rejects valid gold
    articles. Numbers and short words must match exactly.
    """
    tokens = set(re.findall(r"[\w,]+", text.lower()))
    for word in re.findall(r"[\w,]+", phrase.lower()):
        if word in tokens:
            continue
        if len(word) <= 3 or word.replace(",", "").isdigit():
            return False
        if not difflib.get_close_matches(word, tokens, n=1, cutoff=min_ratio):
            return False
    return True


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


async def main(texts_dir: Path, gold_path: Path, out_path: Path) -> None:
    articles: list[dict] = []
    for path in sorted(texts_dir.glob("*.md")):
        articles.extend(split_articles(path.stem, path.read_text(encoding="utf-8")))
    # First occurrence wins: the elucidation (Penjelasan) at the end of a
    # statute repeats "Pasal N" headings, usually followed by "Cukup jelas".
    index: dict[tuple[str, int], int] = {}
    for i, a in enumerate(articles):
        index.setdefault((a["doc"], a["pasal"]), i)

    gold, rejected = [], []
    for item in json.loads(gold_path.read_text()):
        i = index.get((item["doc"], item["pasal"]))
        if i is None or not phrase_present(item["check"], articles[i]["text"]):
            rejected.append(item)
        else:
            gold.append({**item, "target": i})
    print(
        f"{len(articles)} candidate articles from {len(list(texts_dir.glob('*.md')))} statutes; "
        f"{len(gold)} questions ({len(rejected)} rejected by check)"
    )

    results = {
        "candidates": len(articles),
        "questions": len(gold),
        "rejected": rejected,
        "models": {},
    }
    async with httpx.AsyncClient(timeout=120) as client:
        for spec in MODELS:
            try:
                doc_vecs = await embed(client, spec, [a["text"] for a in articles])
                q_vecs = await embed(client, spec, [g["q"] for g in gold])
            except Exception as exc:  # report and continue with the next model
                results["models"][spec["name"]] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                print(spec["name"], "unavailable:", exc)
                continue
            ranks = []
            for g, qv in zip(gold, q_vecs):
                scores = sorted(
                    ((cosine(qv, dv), j) for j, dv in enumerate(doc_vecs)), reverse=True
                )
                ranks.append(next(r for r, (_, j) in enumerate(scores, 1) if j == g["target"]))
            n = len(ranks) or 1
            metrics = {
                "recall@1": round(sum(r <= 1 for r in ranks) / n, 3),
                "recall@5": round(sum(r <= 5 for r in ranks) / n, 3),
                "recall@10": round(sum(r <= 10 for r in ranks) / n, 3),
                "mrr": round(sum(1 / r for r in ranks) / n, 3),
                "dims": len(doc_vecs[0]) if doc_vecs else None,
                "misses_at_10": [g["q"] for g, r in zip(gold, ranks) if r > 10],
            }
            results["models"][spec["name"]] = metrics
            print(spec["name"], {k: v for k, v in metrics.items() if k != "misses_at_10"})
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
