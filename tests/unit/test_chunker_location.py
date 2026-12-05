"""Chunks keep their heading path and page (they were silently dropped)."""

from types import SimpleNamespace

from src.ingestion.chunker import chunk_document


class _FakeChunker:
    def __init__(self, chunks):
        self._chunks = chunks

    def chunk(self, _doc):
        return iter(self._chunks)

    def contextualize(self, chunk):
        return "\n".join([*chunk.meta.headings, chunk.text])


def _docling_chunk(text, headings, pages):
    box = SimpleNamespace(l=1.0, t=2.0, r=3.0, b=4.0)
    items = [SimpleNamespace(prov=[SimpleNamespace(page_no=p, bbox=box)]) for p in pages]
    return SimpleNamespace(text=text, meta=SimpleNamespace(headings=headings, doc_items=items))


def test_heading_path_and_first_page_come_from_chunk_meta():
    chunk = _docling_chunk("(1) Dalam hal terjadi kegagalan ...", ["UU PDP", "Pasal 46"], [15, 14])
    [result] = chunk_document(None, chunker=_FakeChunker([chunk]))
    meta = result["metadata"]
    assert meta["section"] == "Pasal 46"
    assert meta["heading_path"] == ["UU PDP", "Pasal 46"]
    assert meta["page_number"] == 14
    assert meta["bbox"]["page"] == 14


def test_content_carries_the_heading_so_a_passage_keeps_its_article_label():
    chunk = _docling_chunk("(1) Dalam hal terjadi kegagalan ...", ["Pasal 46"], [14])
    [result] = chunk_document(None, chunker=_FakeChunker([chunk]))
    assert result["content"].startswith("Pasal 46\n(1) Dalam hal")
    assert result["content_preview"].startswith("(1) Dalam hal")


def test_chunks_without_headings_or_pages_are_unchanged():
    chunk = SimpleNamespace(text="Plain text", meta=SimpleNamespace(headings=None, doc_items=[]))
    [result] = chunk_document(None, chunker=_FakeChunker([chunk]))
    assert result["content"] == "Plain text"
    assert result["metadata"]["page_number"] is None and result["metadata"]["section"] is None
