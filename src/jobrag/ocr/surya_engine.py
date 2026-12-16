"""Surya OCR engine.

Surya 2.5 is a VLM that returns layout + content in a single full-page call,
which is why it reconstructs the tables in these circulars as real HTML with
``rowspan`` instead of scrambling the columns.

It spawns a local OpenAI-compatible inference server (llamacpp by default) on
first use, so the predictor is created once and reused for every page batch.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Callable, Sequence

from .base import Block, OCREngine, PageOCR

logger = logging.getLogger(__name__)


def _tune_inference_env() -> None:
    """Give dense/oversized pages enough generation room.

    llama-server splits ``--ctx-size`` across ``--parallel`` slots, so surya's
    default 8x12288 leaves only ~7k tokens of generation after image+prompt.
    A page bigger than A4 (documents/NDR20261127.pdf: 1780x1622 pt) then hits
    ``finish_reason=length``, surya rejects the truncated full-page output by
    design, and the block-mode fallback's layout call fails too -- the engine
    degrades to an empty page without raising.

    Re-divide the budget into fewer, bigger slots: 4 slots (== our _BATCH_SIZE,
    so batch concurrency is unchanged) of 32768, and let full-page requests use
    24576 of that. The surya-2.5 model is ~1.1 GB, so the larger KV cache is
    fine on this machine.

    ``setdefault`` keeps any user-provided env in charge. Must run before the
    first ``import surya`` -- settings are parsed once at import time.
    """
    os.environ.setdefault("SURYA_INFERENCE_PARALLEL", "4")
    os.environ.setdefault("SURYA_INFERENCE_CTX_PER_SLOT", "32768")
    os.environ.setdefault("SURYA_MAX_TOKENS_FULL_PAGE", "24576")


@contextmanager
def _page_ticks(progress: Callable[[], None] | None):
    """Report per-page progress from inside Surya's batched call.

    Surya wraps its batch in a tqdm bar -- imported lazily *inside* the call,
    one tick per completed page. Swapping that class for a silent twin keeps
    the batched throughput (measured ~1.7x faster than calling the predictor
    once per page) while our outer bar still advances page by page, and it
    removes the inner bar so the two never fight over the terminal.

    Ticks are counted in ``__iter__``, *not* only in ``update()``: tqdm's
    iteration skips ``update()`` while its display window is shut, and skips
    it entirely when ``disable=True`` (which we set to hide the bar) -- so an
    ``update()``-only hook would never fire in a real run.

    If a future Surya version stops using tqdm here the patch simply never
    fires: no ticks, the inner bar reappears, and the caller's reconciliation
    advances the outer bar at the end of the batch.
    """
    if progress is None:
        yield
        return
    import tqdm as tqdm_mod

    original = tqdm_mod.tqdm

    class _PageTickTqdm(original):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True  # hide Surya's inner bar
            super().__init__(*args, **kwargs)

        def __iter__(self):
            # tqdm's own __iter__ skips self.update() while the display
            # window is shut -- and takes a fast path that skips it
            # entirely when disabled. Count yielded items here instead:
            # one tick per page, exact regardless of throttling.
            for obj in self.iterable:
                yield obj
                progress()

        def update(self, n: float = 1):
            # direct update() calls (outside iteration) still tick
            for _ in range(int(n)):
                progress()
            return super().update(n)

    tqdm_mod.tqdm = _PageTickTqdm
    try:
        yield
    finally:
        tqdm_mod.tqdm = original


class SuryaEngine(OCREngine):
    name = "surya"
    #: Matches surya's own IMAGE_DPI_HIGHRES (recognition quality sweet spot).
    default_dpi = 192

    def __init__(self, dpi: int | None = None):
        self.dpi = dpi or self.default_dpi
        self._manager: Any = None
        self._predictor: Any = None

    # -- lazy setup -----------------------------------------------------
    def _ensure(self) -> Any:
        if self._predictor is None:
            # Tuned env must be set before surya's settings are imported.
            _tune_inference_env()
            # Imported lazily so `--engine tesseract` works without surya installed.
            from surya.inference import SuryaInferenceManager
            from surya.recognition import RecognitionPredictor

            logger.info("starting surya inference backend (first run downloads weights)")
            self._manager = SuryaInferenceManager()
            self._predictor = RecognitionPredictor(self._manager)
        return self._predictor

    # -- OCR ------------------------------------------------------------
    def run(
        self,
        images: Sequence[Any],
        page_indices: Sequence[int],
        progress: Callable[[], None] | None = None,
    ) -> list[PageOCR]:
        if not images:
            return []
        predictor = self._ensure()

        # Full-page mode: one request per page returns layout + text together.
        with _page_ticks(progress):
            results = predictor(list(images), full_page=True)

        pages: list[PageOCR] = []
        for idx, (page_idx, image, result) in enumerate(zip(page_indices, images, results)):
            blocks: list[Block] = []
            for block in result.blocks:
                if getattr(block, "skipped", False) or getattr(block, "error", False):
                    continue
                order = getattr(block, "reading_order", idx)
                blocks.append(
                    Block(
                        label=getattr(block, "label", "Text") or "Text",
                        reading_order=int(order),
                        html=getattr(block, "html", "") or "",
                        bbox=tuple(getattr(block, "bbox", (0.0, 0.0, 0.0, 0.0))),
                        confidence=getattr(block, "confidence", None),
                    )
                )
            pages.append(
                PageOCR(
                    page=page_idx,
                    width=image.width,
                    height=image.height,
                    blocks=blocks,
                    engine=self.name,
                    source="ocr",
                )
            )
        return pages

    def close(self) -> None:
        self._predictor = None
        if self._manager is not None:
            try:
                self._manager.backend.stop()
            except Exception:  # pragma: no cover - best effort teardown
                logger.debug("failed to stop surya backend", exc_info=True)
            self._manager = None
