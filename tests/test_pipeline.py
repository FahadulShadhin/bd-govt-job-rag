"""Failure detection in process_pdf -- fake engine, no OCR, no subprocesses."""

from __future__ import annotations

import pymupdf
import pytest

from jobrag.ocr.base import Block, PageOCR
from jobrag.pipeline import process_pdf


def _make_pdf(path, pages: int = 1):
    """A text-less PDF (every page is scanned from OCR's point of view)."""
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=595, height=842)
    doc.save(path)
    doc.close()
    return path


class _FakeEngine:
    """Yields a block per page only for pages listed in ``with_content``."""

    name = "fake"

    def __init__(self, with_content: set[int]):
        self.with_content = with_content

    def run(self, images, page_indices, progress=None):
        pages = [
            PageOCR(
                page=i,
                width=img.width,
                height=img.height,
                blocks=(
                    [
                        Block(
                            label="Text",
                            reading_order=0,
                            html="<p>কন্টেন্ট</p>",
                            bbox=(0, 0, 10, 10),
                            confidence=0.9,
                        )
                    ]
                    if i in self.with_content
                    else []
                ),
                engine=self.name,
                source="ocr",
            )
            for i, img in zip(page_indices, images)
        ]
        if progress is not None:
            for _ in page_indices:
                progress()
        return pages

    def close(self):
        pass


def _patch_engine(monkeypatch, with_content: set[int]):
    monkeypatch.setattr(
        "jobrag.pipeline.get_engine",
        lambda name, dpi=None: _FakeEngine(with_content),
    )


def test_total_empty_output_raises_instead_of_writing_empty_files(
    tmp_path, monkeypatch
):
    pdf = _make_pdf(tmp_path / "blank.pdf")
    _patch_engine(monkeypatch, with_content=set())

    with pytest.raises(RuntimeError, match="no text extracted"):
        process_pdf(pdf, out_root=tmp_path / "out")

    assert not (tmp_path / "out" / "blank" / "document.md").exists()


def test_partial_empty_page_is_a_warning_not_a_failure(tmp_path, monkeypatch):
    pdf = _make_pdf(tmp_path / "two.pdf", pages=2)
    _patch_engine(monkeypatch, with_content={0})  # page 1 empty, page 2 has text

    result = process_pdf(pdf, out_root=tmp_path / "out")

    assert any("page(s) 2" in w for w in result.warnings)
    assert (tmp_path / "out" / "two" / "document.md").exists()
    text = (tmp_path / "out" / "two" / "document.txt").read_text()
    assert "কন্টেন্ট" in text


def test_garbled_text_layer_page_routes_to_ocr(tmp_path, monkeypatch):
    """A legacy-font 'text layer' (no Bangla) must not bypass OCR."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Application Form for recruitment. " * 10)
    pdf = tmp_path / "legacy.pdf"
    doc.save(pdf)
    doc.close()

    spawned = []

    def factory(name, dpi=None):
        engine = _FakeEngine(with_content={0})
        spawned.append(engine)
        return engine

    monkeypatch.setattr("jobrag.pipeline.get_engine", factory)

    result = process_pdf(pdf, out_root=tmp_path / "out")

    assert spawned, "garbled text-layer page should have been routed to OCR"
    assert result.ocr_pages == 1
    assert result.text_pages == 0
    text = (tmp_path / "out" / "legacy" / "document.txt").read_text()
    assert "কন্টেন্ট" in text
