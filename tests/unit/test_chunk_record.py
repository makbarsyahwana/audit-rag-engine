"""Chunk records must carry a unique MongoDB _id."""

from src.models.chunk import ChunkRecord


def _chunk(chunk_id: str) -> dict:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id="doc-1",
        engagement_id="eng-1",
        chunk_index=0,
        content="text",
    ).model_dump(by_alias=True)


def test_mongo_id_is_the_chunk_id():
    # Live bug: "_id": None made every insert after the first fail with E11000.
    a, b = _chunk("c-1"), _chunk("c-2")
    assert a["_id"] == "c-1"
    assert b["_id"] == "c-2"


def test_explicit_id_is_kept():
    record = ChunkRecord(
        _id="custom", chunk_id="c-1", document_id="d", engagement_id="e",
        chunk_index=0, content="t",
    )
    assert record.model_dump(by_alias=True)["_id"] == "custom"
