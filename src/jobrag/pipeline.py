"""End-to-end extraction: PDF -> blocks -> markdown/text + structured JSON."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import DROP_LABELS, OcrConfig
from .ocr import get_engine
from .ocr.base import Block, PageOCR
from .pages_io import load_pages
from .pdf import PdfSource
from .progress import progress_bar, progress_enabled
from .render import render_pages, render_text

logger = logging.getLogger(__name__)

OUTPUT_FILES = ("document.md", "document.txt", "pages.json", "meta.json")


@dataclass
class DocumentResult:
    source: Path
    out_dir: Path
    pages: int
    ocr_pages: int
    text_pages: int
    seconds: float
    engine: str
    cached: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def markdown_path(self) -> Path:
        return self.out_dir / "document.md"

    @property
    def text_path(self) -> Path:
        return self.out_dir / "document.txt"

    def summary(self) -> str:
        state = "cached" if self.cached else f"processed in {self.seconds:.1f}s"
        return (
            f"{self.source.name}: {self.pages} page(s) "
            f"({self.ocr_pages} OCR'd, {self.text_pages} text-layer) "
            f"-> {self.out_dir} [{state}]"
        )


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_up_to_date(meta_path: Path, fingerprint: str, config: OcrConfig) -> bool:
    if config.force or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("fingerprint") != fingerprint:
        return False
    out_dir = meta_path.parent
    return all((out_dir / name).exists() for name in OUTPUT_FILES)


def process_pdf(
    pdf_path: str | Path,
    out_root: str | Path = "output",
    config: OcrConfig | None = None,
) -> DocumentResult:
    """Extract text from one PDF and write the artefacts for it."""
    config = config or OcrConfig()
    source = PdfSource(pdf_path)
    started = time.time()

    try:
        fingerprint = _fingerprint(source.path)
        out_dir = Path(out_root) / source.path.stem
        meta_path = out_dir / "meta.json"
        if _is_up_to_date(meta_path, fingerprint, config):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            logger.info("up to date, skipping %s", source.path.name)
            return DocumentResult(
                source=source.path,
                out_dir=out_dir,
                pages=meta.get("pages", source.page_count),
                ocr_pages=meta.get("ocr_pages", 0),
                text_pages=meta.get("text_pages", 0),
                seconds=0.0,
                engine=meta.get("engine", config.engine),
                cached=True,
            )

        page_nos = (
            list(config.pages)
            if config.pages is not None
            else list(range(source.page_count))
        )
        if not page_nos:
            raise ValueError(f"no pages selected in {source.path.name}")

        # --- split pages by whether they already have a text layer --------
        text_pages: list[int] = []
        scanned_pages: list[int] = []
        for page_no in page_nos:
            if source.has_text_layer(page_no, config.min_text_chars):
                text_pages.append(page_no)
            else:
                scanned_pages.append(page_no)
        logger.info(
            "%s: %d scanned page(s) -> OCR, %d text page(s) -> direct extraction",
            source.path.name,
            len(scanned_pages),
            len(text_pages),
        )

        results: dict[int, PageOCR] = {}
        warnings: list[str] = []

        with progress_bar(
            total=len(page_nos),
            desc=source.path.name,
            enabled=progress_enabled(no_progress=not config.progress),
        ) as bar:
            for page_no in text_pages:
                results[page_no] = source.extract_text_page(page_no)
                bar.update(1)

            if scanned_pages:
                engine = get_engine(config.engine, dpi=config.effective_dpi)
                try:
                    dpi = config.effective_dpi
                    for start in range(0, len(scanned_pages), _BATCH_SIZE):
                        batch = scanned_pages[start : start + _BATCH_SIZE]
                        logger.info(
                            "OCR batch %d-%d at %d dpi with %s",
                            start + 1,
                            start + len(batch),
                            dpi,
                            engine.name,
                        )
                        images = source.render_many(batch, dpi)
                        ticked = 0

                        def tick() -> None:
                            nonlocal ticked
                            ticked += 1
                            bar.update(1)

                        pages = engine.run(images, batch, progress=tick)
                        # engines that cannot report per-page still advance the bar
                        bar.update(len(batch) - ticked)
                        # An engine can degrade to empty pages without raising
                        # (surya does when its layout parse fails) -- surface it.
                        empty = [p.page + 1 for p in pages if not p.blocks]
                        if empty:
                            msg = (
                                f"page(s) {', '.join(map(str, empty))}: no content "
                                "extracted (blank page or OCR failure)"
                            )
                            warnings.append(msg)
                            logger.warning("%s: %s", source.path.name, msg)
                        for page in pages:
                            page.seconds = time.time() - started
                            results[page.page] = page
                finally:
                    engine.close()

        missing = [p for p in page_nos if p not in results]
        if missing:
            warnings.append(f"no OCR result for page(s): {[m + 1 for m in missing]}")

        ordered = [results[p] for p in page_nos if p in results]
        if not ordered:
            raise RuntimeError(f"extraction produced no text from {source.path.name}")

        markdown = render_pages(
            ordered,
            table_style=config.table_style,
            drop_labels=config.drop_labels,
        )
        plain = render_text(ordered, drop_labels=config.drop_labels)
        if not plain.strip():
            # Never report success with empty artefacts: engines can return
            # empty pages instead of raising (see NDR20261127).
            empty = [p.page + 1 for p in ordered if not p.blocks]
            detail = (
                f" (page(s) {', '.join(map(str, empty))} produced no OCR blocks)"
                if empty
                else ""
            )
            raise RuntimeError(
                f"no text extracted from {source.path.name}{detail} - "
                "retry with --force, or use --engine tesseract"
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "document.md").write_text(markdown, encoding="utf-8")
        (out_dir / "document.txt").write_text(plain, encoding="utf-8")
        (out_dir / "pages.json").write_text(
            json.dumps(
                {
                    "source": str(source.path),
                    "engine": config.engine,
                    "dpi": config.effective_dpi,
                    "table_style": config.table_style,
                    "pages": [p.dump() for p in ordered],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        meta = {
            "source": str(source.path),
            "fingerprint": fingerprint,
            "pages": source.page_count,
            "processed_pages": len(ordered),
            "ocr_pages": len(scanned_pages),
            "text_pages": len(text_pages),
            "engine": config.engine,
            "dpi": config.effective_dpi,
            "table_style": config.table_style,
            "characters": len(markdown),
            "warnings": warnings,
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return DocumentResult(
            source=source.path,
            out_dir=out_dir,
            pages=source.page_count,
            ocr_pages=len(scanned_pages),
            text_pages=len(text_pages),
            seconds=time.time() - started,
            engine=config.engine,
            warnings=warnings,
        )
    finally:
        source.close()


_BATCH_SIZE = 4


def load_document(out_dir: str | Path) -> dict[str, Any]:
    """Read back the artefacts for one processed PDF."""
    out_dir = Path(out_dir)
    return {
        "meta": json.loads((out_dir / "meta.json").read_text(encoding="utf-8")),
        "markdown": (out_dir / "document.md").read_text(encoding="utf-8"),
        "text": (out_dir / "document.txt").read_text(encoding="utf-8"),
        "pages": json.loads((out_dir / "pages.json").read_text(encoding="utf-8")),
    }


def rerender(
    out_dir: str | Path,
    table_style: str = "records",
    drop_labels: tuple[str, ...] = DROP_LABELS,
) -> Path:
    """Rebuild document.md/.txt from a stored pages.json.

    Lets output formatting be tuned without paying for another OCR pass.
    """
    out_dir = Path(out_dir)
    pages = load_pages(out_dir / "pages.json")

    (out_dir / "document.md").write_text(
        render_pages(pages, table_style=table_style, drop_labels=drop_labels),
        encoding="utf-8",
    )
    (out_dir / "document.txt").write_text(
        render_text(pages, drop_labels=drop_labels), encoding="utf-8"
    )
    return out_dir
