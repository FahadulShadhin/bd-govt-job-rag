"""A single progress bar for a document's OCR run.

Built on tqdm, with a twist: log lines are routed *above* the bar
(``tqdm_logging_redirect``) instead of corrupting it, so ``INFO`` batch
messages and the bar coexist on the same terminal.

The bar is only shown on an interactive stderr; ``--no-progress`` or
``JOBRAG_NO_PROGRESS=1`` turns it off. When disabled the yielded bar is a
silent no-op with the same API, so callers never branch.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import Iterator

from tqdm import tqdm
from tqdm.contrib.logging import tqdm_logging_redirect


def progress_enabled(no_progress: bool = False) -> bool:
    """Whether a bar should be drawn for this run."""
    if no_progress or os.environ.get("JOBRAG_NO_PROGRESS"):
        return False
    return sys.stderr.isatty()


@contextmanager
def progress_bar(
    total: int,
    desc: str,
    enabled: bool = True,
    **kwargs,
) -> Iterator[tqdm]:
    """Yield a page-count bar; update it with ``bar.update(n)``."""
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("mininterval", 0.5)
    with tqdm_logging_redirect(
        total=total,
        desc=desc,
        unit="page",
        dynamic_ncols=True,
        disable=not enabled,
        **kwargs,
    ) as bar:
        yield bar
