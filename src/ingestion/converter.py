"""Docling DocumentConverter wrapper for all supported formats."""

import importlib.util
import logging
from pathlib import Path
from typing import Optional, Union

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    PdfPipelineOptions,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument

from src.config import settings

logger = logging.getLogger(__name__)


def ocr_languages() -> list[str]:
    """EasyOCR languages from OCR_LANGUAGES (comma-separated, default "en,id")."""
    langs = [code.strip() for code in settings.ocr_languages.split(",") if code.strip()]
    return langs or ["en"]


# A page with fewer extractable characters than this is treated as a scan.
MIN_TEXT_LAYER_CHARS = 50
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def needs_ocr(file_data: bytes, filename: str) -> bool:
    """Whether a document needs the OCR pipeline.

    Docling OCRs every embedded image above a small area threshold, even on
    pages that already carry a text layer (signatures, seals, logos). On
    recent Indonesian statutes that made conversion ~10x slower for no text
    gain (Phase 0, 2026-11-29). OCR only when some PDF page has no usable
    text layer, or for images.
    """
    suffix = Path(filename).suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        return True
    if suffix != ".pdf":
        return False  # Office/text formats are parsed, not rasterised
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(file_data)
        try:
            for index in range(len(pdf)):
                text = pdf[index].get_textpage().get_text_range()
                if len(text.strip()) < MIN_TEXT_LAYER_CHARS:
                    return True
            return False
        finally:
            pdf.close()
    except Exception as exc:  # unreadable here: let Docling decide, with OCR
        logger.warning("Text-layer check failed for %s (%s); using OCR", filename, exc)
        return True


def create_converter(
    do_ocr: bool = True,
    do_table_structure: bool = True,
    ocr_lang: Optional[list[str]] = None,
) -> DocumentConverter:
    """Create a Docling DocumentConverter with PDF pipeline options.

    Args:
        do_ocr: Enable OCR for scanned PDFs and images.
        do_table_structure: Enable table structure recognition.
        ocr_lang: OCR languages (default: OCR_LANGUAGES setting, "en,id").

    Returns:
        Configured DocumentConverter instance.
    """
    # Docling raises ImportError at conversion time when the OCR engine is
    # missing, which fails every PDF, including ones with a text layer.
    # Degrade to text-layer extraction instead and say so loudly.
    if do_ocr and importlib.util.find_spec("easyocr") is None:
        logger.error(
            "EasyOCR is not installed; converting without OCR. Scanned PDFs will "
            "produce no text. Install the 'easyocr' dependency to enable OCR."
        )
        do_ocr = False

    # Scanned Indonesian statutes need the Indonesian model; English-only OCR
    # garbles them.
    ocr_options = EasyOcrOptions(lang=ocr_lang or ocr_languages())
    table_options = TableStructureOptions(do_cell_matching=True)

    pdf_pipeline_options = PdfPipelineOptions(
        do_ocr=do_ocr,
        ocr_options=ocr_options,
        do_table_structure=do_table_structure,
        table_structure_options=table_options,
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_pipeline_options),
        }
    )

    logger.info(
        "DocumentConverter created (ocr=%s, ocr_lang=%s, table_structure=%s)",
        do_ocr,
        ocr_options.lang,
        do_table_structure,
    )
    return converter


# Docling has no reader for plain text or JSON, only Markdown, so uploads
# the UI and the file validator accept (.txt, .json) failed conversion with
# "File format not allowed". They are handed to Docling as Markdown; the
# stored original is unchanged.
_PLAIN_TEXT_SUFFIXES = {".txt", ".text", ".log"}
_FENCED_SUFFIXES = {".json": "json"}


def docling_input(file_data: bytes, filename: str) -> tuple[bytes, str]:
    """Bytes and file suffix to give Docling for this upload."""
    suffix = Path(filename).suffix.lower()
    if suffix in _PLAIN_TEXT_SUFFIXES:
        return file_data, ".md"
    if suffix in _FENCED_SUFFIXES:
        text = file_data.decode("utf-8", errors="replace")
        return f"```{_FENCED_SUFFIXES[suffix]}\n{text}\n```\n".encode(), ".md"
    return file_data, Path(filename).suffix


def convert_document(
    source: Union[str, Path],
    converter: Optional[DocumentConverter] = None,
) -> DoclingDocument:
    """Convert a document file to a DoclingDocument.

    Args:
        source: Path to the document file.
        converter: Optional pre-configured converter. Creates default if None.

    Returns:
        Parsed DoclingDocument with full structure and provenance.
    """
    if converter is None:
        converter = create_converter()

    source_path = Path(source) if isinstance(source, str) else source
    logger.info("Converting document: %s", source_path.name)

    result = converter.convert(str(source_path))
    doc: DoclingDocument = result.document

    logger.info(
        "Conversion complete: %s — pages=%s",
        source_path.name,
        getattr(doc, "num_pages", "?"),
    )
    return doc
