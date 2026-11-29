"""OCR is used only for scans and images; text-layer PDFs skip it."""

from src.ingestion.converter import needs_ocr


def _pdf(page_texts: list[str]) -> bytes:
    """Minimal valid PDF, one page per entry (empty string = blank page)."""
    objects: list[bytes] = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(page_texts)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_texts)} >>".encode())
    font_id = 3 + 2 * len(page_texts)
    for i, text in enumerate(page_texts):
        content_id = 4 + 2 * i
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode() if text else b""
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
    out += (trailer + f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


LINE = "Pasal 1 Dalam Undang-Undang ini yang dimaksud dengan Data Pribadi adalah data"


def test_text_layer_pdf_skips_ocr():
    assert needs_ocr(_pdf([LINE, LINE]), "uu-27-2022.pdf") is False


def test_pdf_with_a_scanned_page_uses_ocr():
    assert needs_ocr(_pdf([LINE, ""]), "lampiran.pdf") is True


def test_unreadable_pdf_falls_back_to_ocr():
    assert needs_ocr(b"%PDF-1.7 truncated", "broken.pdf") is True


def test_images_need_ocr_and_office_files_do_not():
    assert needs_ocr(b"\x89PNG", "scan.PNG") is True
    assert needs_ocr(b"PK\x03\x04", "policy.docx") is False
