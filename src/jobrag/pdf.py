"""PDF access: text-layer detection, page rendering, text-layer extraction.

Government circulars arrive in three flavours:

* **scanned images** (most of what we have) -- no text at all, so every page
  goes through OCR;
* **digitally produced PDFs** -- they carry a proper text layer, so OCR would
  only add noise. Those pages are extracted directly, including tables via
  PyMuPDF's table finder, so both flavours produce the same block structure;
* **legacy-font exports** -- they *claim* a text layer, but with no ToUnicode
  every Bangla glyph extracts as Latin garbage. Those are detected
  (``_text_layer_usable``) and routed back to OCR like scans.
"""

from __future__ import annotations

import logging
import re
import time
from html import escape
from pathlib import Path
from typing import Any, Sequence

import pymupdf

from .ocr.base import Block, PageOCR, order_blocks

logger = logging.getLogger(__name__)

_LETTERS = re.compile(r"[A-Za-z\u0980-\u09FF]")
_BANGLA = re.compile(r"[\u0980-\u09FF]")
#: Below this share of Bangla letters a "text layer" counts as garbage.
_MIN_BANGLA_RATIO = 0.05


def _text_layer_usable(text: str, min_text_chars: int = 20) -> bool:
    """Whether an embedded text layer can be trusted.

    A digitally produced circular carries plenty of Bangla letters. A
    legacy-font export (documents/NACTAR_final.pdf) declares
    Helvetica/WinAnsi with ``ToUnicode=null``: every Bangla glyph comes back
    as Latin garbage while ASCII fragments survive -- ``cfrr q(:`` for
    ``ক্রঃ নং``, ``qov.bd`` for ``gov.bd`` -- so the layer has many letters
    but *zero* Bangla. Such pages must take the OCR path.

    Too few letters isn't judged here (the caller's ``min_text_chars`` has
    the first word); a genuinely English page reads the same as garbage and
    simply gets OCR'd -- slower, never wrong.
    """
    letters = _LETTERS.findall(text)
    if len(letters) < min_text_chars:
        return False
    bangla = _BANGLA.findall(text)
    return len(bangla) >= _MIN_BANGLA_RATIO * len(letters)


class PdfSource:
    """Wraps a PDF for rendering and text-layer inspection."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.doc = pymupdf.open(self.path)

    # -- basics ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.doc)

    @property
    def page_count(self) -> int:
        return len(self.doc)

    def close(self) -> None:
        self.doc.close()

    def __enter__(self) -> "PdfSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- text layer -----------------------------------------------------
    def embedded_text(self, page_no: int) -> str:
        return self.doc[page_no].get_text("text")

    def has_text_layer(self, page_no: int, min_text_chars: int = 20) -> bool:
        """True when the page carries a usable embedded text layer."""
        text = self.embedded_text(page_no)
        if _text_layer_usable(text, min_text_chars):
            return True
        if len(_LETTERS.findall(text)) >= min_text_chars:
            # Enough characters, but no Bangla: legacy-font garbage.
            logger.info(
                "page %d: text layer carries no usable Bangla "
                "(legacy font encoding) - routing to OCR",
                page_no + 1,
            )
        return False

    # -- rendering ------------------------------------------------------
    def render(self, page_no: int, dpi: int) -> Any:
        """Render a page to a PIL RGB image."""
        from PIL import Image

        pix = self.doc[page_no].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    def render_many(
        self, page_nos: Sequence[int], dpi: int
    ) -> list[Any]:
        return [self.render(n, dpi) for n in page_nos]

    # -- text-layer blocks ----------------------------------------------
    def extract_text_page(self, page_no: int) -> PageOCR:
        """Build a PageOCR from the embedded text layer (no OCR)."""
        started = time.time()
        page = self.doc[page_no]
        rect = page.rect

        tables = []
        try:
            finder = page.find_tables()
            tables = list(finder.tables)
        except Exception:  # pragma: no cover - table finder is best effort
            logger.debug("find_tables failed on page %s", page_no, exc_info=True)

        table_boxes = [tuple(t.bbox) for t in tables]
        table_blocks: list[Block] = []
        for order, table in enumerate(tables):
            grid = table.extract() or []
            rows = [[(cell or "").strip() for cell in row] for row in grid]
            rows = [r for r in rows if any(r)]
            if not rows:
                continue
            width = max(len(r) for r in rows)
            rows = [r + [""] * (width - len(r)) for r in rows]
            html = "<table>" + "".join(
                "<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>"
                for row in rows
            ) + "</table>"
            table_blocks.append(
                Block(
                    label="Table",
                    reading_order=order,
                    html=html,
                    bbox=tuple(table.bbox),
                )
            )

        text_blocks: list[Block] = []
        for x0, y0, x1, y1, text, _block_no, block_type in page.get_text("blocks"):
            if block_type != 0 or not text.strip():
                continue
            if _inside_table((x0, y0, x1, y1), table_boxes):
                continue
            escaped = escape(text).replace("\n", "<br>")
            text_blocks.append(
                Block(
                    label="Text",
                    reading_order=0,
                    html=f"<p>{escaped}</p>",
                    bbox=(x0, y0, x1, y1),
                )
            )

        # PyMuPDF emits blocks roughly in reading order; sort spatially as a
        # fallback for pages where it does not.
        text_blocks = sorted(text_blocks, key=lambda b: (round(b.bbox[1] / 12), b.bbox[0]))
        for i, block in enumerate(text_blocks):
            block.reading_order = i

        blocks = order_blocks(table_blocks + text_blocks)
        return PageOCR(
            page=page_no,
            width=rect.width,
            height=rect.height,
            blocks=blocks,
            engine="text-layer",
            source="text",
            seconds=time.time() - started,
        )


def _inside_table(box: tuple[float, float, float, float], tables: Sequence[tuple]) -> bool:
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    for tx0, ty0, tx1, ty1 in tables:
        if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
            return True
    return False
