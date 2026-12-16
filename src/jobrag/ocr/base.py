"""OCR engine interface and shared result types.

Engines return layout-aware blocks so the renderer can rebuild headings,
paragraphs and tables instead of a flat wall of text.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass
class Block:
    """One layout region on a page (paragraph, table, heading, ...)."""

    label: str
    reading_order: int
    html: str
    bbox: BBox
    confidence: float | None = None

    def dump(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "label": self.label,
            "reading_order": self.reading_order,
            "bbox": [round(v, 2) for v in self.bbox],
            "html": self.html,
        }
        if self.confidence is not None:
            data["confidence"] = round(self.confidence, 4)
        return data


@dataclass
class PageOCR:
    """OCR output for a single page."""

    page: int  # 0-based
    width: float
    height: float
    blocks: list[Block] = field(default_factory=list)
    engine: str = ""
    source: str = "ocr"  # "ocr" (scanned) or "text" (embedded text layer)
    seconds: float = 0.0

    @property
    def text(self) -> str:
        return " ".join(b.html for b in self.blocks)

    def dump(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "source": self.source,
            "engine": self.engine,
            "size": [round(self.width, 2), round(self.height, 2)],
            "seconds": round(self.seconds, 3),
            "blocks": [b.dump() for b in self.blocks],
        }


class OCREngine(ABC):
    """Turns rendered page images into layout-aware blocks."""

    name: str = "abstract"
    #: Render DPI this engine expects when the caller does not override it.
    default_dpi: int = 300

    @abstractmethod
    def run(
        self,
        images: Sequence[Any],
        page_indices: Sequence[int],
        progress: Callable[[], None] | None = None,
    ) -> list[PageOCR]:
        """OCR ``images`` (PIL images) and return one PageOCR per image.

        ``page_indices`` carries the 0-based page number of each image so
        results stay aligned with the source PDF.

        ``progress`` (optional) is called once per page as it finishes, so a
        caller can drive a progress bar. Engines that cannot report per-page
        may ignore it; the caller reconciles the count afterwards.
        """

    def close(self) -> None:
        """Release any long-lived process/server. Safe to call twice."""


def order_blocks(blocks: Iterable[Block]) -> list[Block]:
    """Sort blocks into reading order (order first, then top-to-bottom)."""
    return sorted(blocks, key=lambda b: (b.reading_order, b.bbox[1], b.bbox[0]))
