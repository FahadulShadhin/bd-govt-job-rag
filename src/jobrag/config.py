"""Pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace

#: Default render DPI per engine. Surya is a VLM tuned for ~192 DPI pages;
#: Tesseract needs more pixels for glyph-level Bangla segmentation.
ENGINE_DEFAULT_DPI: dict[str, int] = {
    "surya": 192,
    "tesseract": 300,
}

TABLE_STYLES = ("records", "markdown")

#: Block labels that only repeat page furniture (printed page numbers, scanned
#: margin marks) and add nothing to retrieval.
DROP_LABELS = ("PageFooter", "PageHeader")


@dataclass(frozen=True)
class OcrConfig:
    """Settings for a single pipeline run."""

    #: OCR engine: "surya" (default, layout + table aware) or "tesseract" (fallback).
    engine: str = "surya"
    #: Render DPI. ``None`` -> engine default.
    dpi: int | None = None
    #: 0-based page indices to process. ``None`` -> every page.
    pages: tuple[int, ...] | None = None
    #: How tables are written into markdown: "records" (RAG friendly) or "markdown" (GFM).
    table_style: str = "records"
    #: Minimum characters of embedded text for a page to skip OCR.
    min_text_chars: int = 20
    #: Force a re-run even when up-to-date outputs already exist.
    force: bool = False
    #: Draw a progress bar while processing (TTY only, unless forced).
    progress: bool = True
    #: OCR block labels to drop from the rendered output.
    drop_labels: tuple[str, ...] = DROP_LABELS

    @property
    def effective_dpi(self) -> int:
        if self.dpi:
            return self.dpi
        return ENGINE_DEFAULT_DPI.get(self.engine, 300)

    def with_(self, **kwargs) -> "OcrConfig":
        return replace(self, **kwargs)


def parse_page_range(spec: str | None, page_count: int) -> tuple[int, ...] | None:
    """Parse a 1-based page range like ``"1,3-5"`` into 0-based indices."""
    if not spec:
        return None
    wanted: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, _, hi = part.partition("-")
            start, end = int(lo), int(hi)
        else:
            start = end = int(part)
        if start < 1 or end > page_count or start > end:
            raise ValueError(
                f"page range {part!r} out of bounds for a {page_count}-page document"
            )
        wanted.extend(range(start - 1, end))
    return tuple(dict.fromkeys(wanted))
