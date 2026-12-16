"""Tesseract OCR engine (fallback).

Used when Surya is unavailable or too heavy. Tesseract has no table model, so
the page comes back as ordered paragraphs rather than structured tables.

Language matters here: ``script/Bengali`` recognises Bangla glyphs better but
drops some Latin words, while ``ben+eng`` keeps URLs and English terms but
makes slightly more Bangla errors. The default favours mixed-content safety.
"""

from __future__ import annotations

import html
import logging
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Sequence

from .base import Block, OCREngine, PageOCR

logger = logging.getLogger(__name__)

TSV_COLUMNS = (
    "level page_num block_num par_num line_num word_num "
    "left top width height conf text"
).split()


class TesseractEngine(OCREngine):
    name = "tesseract"
    default_dpi = 300

    def __init__(self, dpi: int | None = None, lang: str = "ben+eng", psm: int = 6):
        self.dpi = dpi or self.default_dpi
        self.lang = lang
        self.psm = psm
        if shutil.which("tesseract") is None:
            raise RuntimeError(
                "tesseract binary not found on PATH. Install it with "
                "`brew install tesseract tesseract-lang`."
            )

    def run(
        self,
        images: Sequence[Any],
        page_indices: Sequence[int],
        progress: Callable[[], None] | None = None,
    ) -> list[PageOCR]:
        pages: list[PageOCR] = []
        for page_idx, image in zip(page_indices, images):
            with tempfile.TemporaryDirectory(prefix="jobrag-") as tmp:
                src = Path(tmp) / "page.png"
                image.save(src, format="PNG")
                tsv = self._recognise(src)
            pages.append(
                PageOCR(
                    page=page_idx,
                    width=image.width,
                    height=image.height,
                    blocks=self._to_blocks(tsv),
                    engine=self.name,
                    source="ocr",
                )
            )
            if progress is not None:
                progress()
        return pages

    # -- helpers --------------------------------------------------------
    def _recognise(self, image_path: Path) -> str:
        cmd = [
            "tesseract",
            str(image_path),
            "stdout",
            "-l",
            self.lang,
            "--psm",
            str(self.psm),
            "tsv",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"tesseract failed: {proc.stderr.strip()[:400]}")
        return proc.stdout

    def _to_blocks(self, tsv: str) -> list[Block]:
        # (block, par) -> list of (line_no, left, top, right, bottom, text)
        paragraphs: "OrderedDict[tuple[int, int], dict[int, list]]" = OrderedDict()

        for row in tsv.splitlines()[1:]:
            parts = row.split("\t")
            if len(parts) != len(TSV_COLUMNS):
                continue
            rec = dict(zip(TSV_COLUMNS, parts))
            if rec["level"] != "5":  # word level
                continue
            text = rec["text"].strip()
            if not text or float(rec["conf"]) < 0:
                continue

            left, top = int(rec["left"]), int(rec["top"])
            right = left + int(rec["width"])
            bottom = top + int(rec["height"])
            key = (int(rec["block_num"]), int(rec["par_num"]))
            line_no = int(rec["line_num"])

            lines = paragraphs.setdefault(key, {})
            box = lines.setdefault(line_no, [left, top, right, bottom, []])
            box[0] = min(box[0], left)
            box[1] = min(box[1], top)
            box[2] = max(box[2], right)
            box[3] = max(box[3], bottom)
            box[4].append(text)

        blocks: list[Block] = []
        for order, (_, lines) in enumerate(paragraphs.items()):
            # Rebuild lines in line_num order, separated so <br> survives.
            rendered: list[str] = []
            box = [10**9, 10**9, -10**9, -10**9]
            for line_no in sorted(lines):
                x0, y0, x1, y1, words = lines[line_no]
                rendered.append(html.escape(" ".join(words)))
                box[0] = min(box[0], x0)
                box[1] = min(box[1], y0)
                box[2] = max(box[2], x1)
                box[3] = max(box[3], y1)
            blocks.append(
                Block(
                    label="Text",
                    reading_order=order,
                    html="<p>" + "<br>".join(rendered) + "</p>",
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )
        return blocks
