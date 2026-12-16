"""OCR engine registry."""

from __future__ import annotations

from .base import Block, OCREngine, PageOCR, order_blocks
from .surya_engine import SuryaEngine
from .tesseract_engine import TesseractEngine

__all__ = ["Block", "OCREngine", "PageOCR", "order_blocks", "get_engine", "available_engines"]

_ENGINES = {
    "surya": SuryaEngine,
    "tesseract": TesseractEngine,
}


def available_engines() -> tuple[str, ...]:
    return tuple(_ENGINES)


def get_engine(name: str, dpi: int | None = None, **kwargs) -> OCREngine:
    """Instantiate an engine by name. Unknown names raise with the valid set."""
    try:
        cls = _ENGINES[name]
    except KeyError:
        raise ValueError(
            f"unknown OCR engine {name!r}; choose one of {', '.join(_ENGINES)}"
        ) from None
    return cls(dpi=dpi, **kwargs)
