"""Read back the per-page OCR artefact (``pages.json``).

This is the single definition of the on-disk page schema.  Both ``jobrag
render`` (Stage 1 re-render) and the Stage 2 chunker load pages through here,
so the two cannot drift apart -- a schema change breaks exactly one place.

Schema (written by ``pipeline.process_pdf``)::

    {
      "source": "...", "engine": "...", "dpi": 192, "table_style": "records",
      "pages": [
        {"page": 0, "source": "ocr", "engine": "surya",
         "size": [w, h], "seconds": 1.2,
         "blocks": [{"label", "reading_order", "bbox", "html", "confidence"}]}
      ]
    }

Note the page dimensions live under ``"size"`` (a ``[w, h]`` pair), not under
top-level ``"width"``/``"height"`` keys.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ocr.base import Block, PageOCR


def pages_from_payload(payload: dict[str, Any]) -> list[PageOCR]:
    """Rebuild ``PageOCR`` objects from a decoded ``pages.json`` payload."""
    pages: list[PageOCR] = []
    for raw in payload.get("pages", []):
        # ``size`` is the real key; the width/height fallbacks keep this
        # tolerant of hand-written fixtures.
        size = raw.get("size") or [raw.get("width", 0), raw.get("height", 0)]
        pages.append(
            PageOCR(
                page=raw["page"],
                width=size[0],
                height=size[1],
                engine=raw.get("engine", ""),
                source=raw.get("source", "ocr"),
                seconds=raw.get("seconds", 0.0),
                blocks=[
                    Block(
                        label=b["label"],
                        reading_order=b["reading_order"],
                        html=b["html"],
                        bbox=tuple(b["bbox"]),
                        confidence=b.get("confidence"),
                    )
                    for b in raw.get("blocks", [])
                ],
            )
        )
    return pages


def load_pages(pages_path: str | Path) -> list[PageOCR]:
    """Load ``PageOCR`` objects from a ``pages.json`` file."""
    payload = json.loads(Path(pages_path).read_text(encoding="utf-8"))
    return pages_from_payload(payload)


def load_pages_for_document(out_dir: str | Path) -> tuple[list[PageOCR], str, str]:
    """Load the pages of one output directory plus provenance.

    Returns
    -------
    (pages, source_name, fingerprint)
        ``source_name`` is the stem of the original PDF as recorded in
        ``meta.json`` (falling back to the output directory name).  It is what
        ends up in chunk metadata as ``source_pdf``, so a retrieved chunk can
        always be traced back to its document.

        ``fingerprint`` is the SHA-256 of the source PDF recorded at OCR time.
        Indexers use it to detect that a document has not changed, so an
        unchanged document is never re-embedded.  Empty string when unknown.
    """
    out_dir = Path(out_dir)
    pages = load_pages(out_dir / "pages.json")

    source = out_dir.name
    fingerprint = ""
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        recorded = meta.get("source")
        if recorded:
            source = Path(recorded).stem
        fingerprint = meta.get("fingerprint") or ""

    return pages, source, fingerprint
