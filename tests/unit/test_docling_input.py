"""Plain text and JSON uploads reach Docling as Markdown (it rejects .txt/.json)."""

from src.ingestion.converter import convert_document, create_converter, docling_input


def test_plain_text_is_read_as_markdown():
    data, suffix = docling_input(b"Control UI-TEST-01 applies.", "notes.TXT")
    assert (data, suffix) == (b"Control UI-TEST-01 applies.", ".md")


def test_json_is_wrapped_in_a_code_block():
    data, suffix = docling_input(b'{"control": "CHG-01"}', "export.json")
    assert suffix == ".md"
    assert data.decode() == '```json\n{"control": "CHG-01"}\n```\n'


def test_other_formats_pass_through():
    assert docling_input(b"%PDF", "a.pdf") == (b"%PDF", ".pdf")


def test_docling_converts_the_rewrapped_text(tmp_path):
    data, suffix = docling_input(b"Control UI-TEST-01: uploads must be indexed.", "t.txt")
    path = tmp_path / f"upload{suffix}"
    path.write_bytes(data)
    doc = convert_document(path, converter=create_converter())
    assert "UI-TEST-01" in doc.export_to_markdown()
