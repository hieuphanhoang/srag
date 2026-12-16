"""Tests for PDF conversion (text layer + OCR of scanned pages), extension
routing, and batched ChromaDB upserts. No external services needed."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from ingest.converter import ConverterManager, DocFormat
from ingest.scanner import SUPPORTED_EXTENSIONS
from store.chromadb_store import ChromaStore

TEXT_LINE = "Quarterly revenue grew by forty percent."
SCANNED_LINE = "Invoice 77812 total amount due"


def _text_image(text: str) -> Image.Image:
    image = Image.new("RGB", (1400, 200), "white")
    ImageDraw.Draw(image).text((40, 60), text, fill="black", font=ImageFont.load_default(size=56))
    return image


def _build_pdf(path: Path, pages: list[tuple[str, str]]) -> Path:
    """Write a PDF; each page is ("text", line) or ("scan", line)."""
    pdf = canvas.Canvas(str(path))
    for kind, line in pages:
        if kind == "text":
            pdf.setFont("Helvetica", 14)
            pdf.drawString(72, 750, line)
        else:
            pdf.drawImage(ImageReader(_text_image(line)), 36, 600, width=520, height=74)
        pdf.showPage()
    pdf.save()
    return path


@pytest.fixture(scope="module")
def manager() -> ConverterManager:
    return ConverterManager()


def test_text_pdf_uses_text_layer(manager, tmp_path):
    result = manager.convert(_build_pdf(tmp_path / "text.pdf", [("text", TEXT_LINE)]))
    assert result.success, result.error
    assert TEXT_LINE in result.text
    assert "ocr_pages" not in result.metadata


def test_scanned_pdf_is_ocrd(manager, tmp_path):
    result = manager.convert(_build_pdf(tmp_path / "scan.pdf", [("scan", SCANNED_LINE)]))
    assert result.success, result.error
    assert "77812" in result.text
    assert result.metadata["ocr_pages"] == [0]


def test_mixed_pdf_keeps_page_order(manager, tmp_path):
    pdf = _build_pdf(tmp_path / "mixed.pdf", [("text", TEXT_LINE), ("scan", SCANNED_LINE)])
    result = manager.convert(pdf)
    assert result.success, result.error
    assert result.metadata["ocr_pages"] == [1]
    assert result.text.index("forty percent") < result.text.index("77812")


def test_extension_routing(manager):
    assert manager._infer_format(Path("a.doc")) == DocFormat.DOCX
    assert manager._infer_format(Path("a.MARKDOWN")) == DocFormat.MD
    assert manager._infer_format(Path("a.png")) is None


def test_scanner_matches_converter_table():
    assert SUPPORTED_EXTENSIONS == set(ConverterManager.DEFAULT_EXTENSIONS)
    assert {".pptx", ".xlsx"} <= SUPPORTED_EXTENSIONS
    assert not {".png", ".jpg", ".jpeg"} & SUPPORTED_EXTENSIONS


def test_upsert_splits_into_max_batch_size(tmp_path, monkeypatch):
    store = ChromaStore(persist_directory=str(tmp_path / "chroma"))
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 3)
    collection_cls = type(store.get_or_create_collection("batch"))
    batch_sizes = []
    real_upsert = collection_cls.upsert

    def spy_upsert(self, **kwargs):
        batch_sizes.append(len(kwargs["ids"]))
        return real_upsert(self, **kwargs)

    monkeypatch.setattr(collection_cls, "upsert", spy_upsert)
    n = 10
    store.upsert("batch", {
        "ids": [f"id{i}" for i in range(n)],
        "documents": [f"doc {i}" for i in range(n)],
        "metadatas": [{"i": i} for i in range(n)],
        "embeddings": [[float(i), 1.0, 0.0] for i in range(n)],
    })
    assert batch_sizes == [3, 3, 3, 1]
    assert store.get_or_create_collection("batch").count() == n
