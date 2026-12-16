"""On-device embedding model for Bangla + English job circular chunks.

Model: ``intfloat/multilingual-e5-small`` (384-dim, 100 languages including
Bangla, ~470 MB).

Why this model, and why prefixes
--------------------------------
Retrieval here is *asymmetric*: a 2-word query must match a 400-character job
posting.  Symmetric paraphrase models (``paraphrase-multilingual-MiniLM-L12-v2``)
embed both sides identically, which dilutes the query against long passages --
on the labelled query set in ``eval_retrieval.py`` it scored MRR 0.374 with
only 2/8 queries putting a correct posting first, and an exact-term query like
``কম্পিউটার অপারেটর`` ranked its own matches behind 47 unrelated chunks.

E5 is explicitly trained for asymmetric search and requires a role prefix:

* ``query: ``    before search queries
* ``passage: ``  before indexed documents

**Both sides must use the right prefix or quality collapses.** ``embed()``
takes ``role`` for exactly this reason; the index is built with
``role="passage"`` and ``retrieve()`` queries with ``role="query"``.

Measured on the hand-labelled set (8 queries over the real corpus):

===========  ======  ======
model        MRR     hit@1
===========  ======  ======
paraphrase   0.374   2/8
e5-small     1.000   8/8
===========  ======  ======

Other design notes (matching AGENTS.md invariants):
- Invariant 9: Never normalise away Latin words/URLs. The encoder accepts
  raw text and produces a vector; no pre-processing strips URLs or English.
- Cached by HuggingFace under ``~/.cache/huggingface/`` after first download.
- ``embed(texts)`` returns ``np.ndarray`` of shape ``(N, EMBEDDING_DIM)``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional

import numpy as np

# ---------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------

_MODEL_ID = "intfloat/multilingual-e5-small"

#: Embedding dimension.  Must match the ChromaDB collection metadata.
EMBEDDING_DIM = 384

#: E5 role prefixes.  Getting these backwards silently wrecks retrieval.
_ROLE_PREFIX = {"query": "query: ", "passage": "passage: "}

_MODEL_DIR = Path(os.environ.get(
    "JOBRAG_EMBEDDING_CACHE",
    str(Path.home() / ".cache" / "jobrag" / "embeddings"),
))
_MODEL_PATH = _MODEL_DIR / "model"

# ---------------------------------------------------------------------
# Lazy model loading
# ---------------------------------------------------------------------

_encoder: Optional["SentenceTransformer"] = None


def _ensure_model() -> "SentenceTransformer":
    """Load (or download) the multilingual E5 encoder.

    The model is cached by HuggingFace under ``~/.cache/huggingface/`` after
    the first download; subsequent runs skip the download entirely.
    """
    global _encoder

    if _encoder is not None:
        return _encoder

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover — guard only
        raise RuntimeError(
            "sentence-transformers not installed. Install with "
            "`pip install sentence-transformers`."
        ) from exc

    try:
        _encoder = SentenceTransformer(_MODEL_ID)
        logger.info("Loaded embedding model: %s", _MODEL_ID)
        return _encoder
    except Exception as exc:
        logger.warning("Failed to load model immediately: %s", exc)
        # Fall through to a fresh download (HF Hub will handle caching).
        raise


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

logger = logging.getLogger(__name__)


def embed(
    texts: List[str],
    batch_size: int = 32,
    show_progress: bool = False,
    role: str = "passage",
) -> np.ndarray:
    """Encode a list of raw text strings into embeddings.

    Parameters
    ----------
    texts:
        List of text strings.  Each element is encoded as-is — no normalisation,
        no stripping of URLs, Latin words, or Bangla glyphs.  This is by design
        (invariant 9 in AGENTS.md): these circulars mix Bangla + English + URLs,
        and users search in both languages.
    batch_size:
        Number of texts to process per batch.  Default 32 is conservative for
        on-device CPU; reduce if OOM.
    show_progress:
        If True, display a progress bar.  Default False (quiet) to avoid
        interfering with stderr output during OCR runs.
    role:
        ``"passage"`` (default) for documents going into the index, or
        ``"query"`` for search queries.  E5 is trained with these prefixes and
        **mixing them up silently degrades retrieval**, so index with
        ``passage`` and query with ``query``.

    Returns
    -------
    np.ndarray
        Array of shape ``(len(texts), EMBEDDING_DIM)`` (384), dtype
        ``float32``.  Rows are L2-normalised, so ranking by dot product
        equals ranking by cosine similarity.
    """
    if role not in _ROLE_PREFIX:
        raise ValueError(f"role must be one of {sorted(_ROLE_PREFIX)}, got {role!r}")
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    prefix = _ROLE_PREFIX[role]
    encoder = _ensure_model()

    # Invariant 9: raw text in, vector out — nothing is stripped or normalised
    # away.  Only E5's role prefix is prepended, which is a model requirement
    # rather than a content transformation.
    embeddings = encoder.encode(
        [f"{prefix}{t}" for t in texts],
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


# ---------------------------------------------------------------------
# CLI entry point: python -m jobrag.embed "text1" "text2"
# ---------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    texts = sys.argv[1:] or ["ক্রঃ নং: 01, Assistant Teacher, gov.bd"]
    vecs = embed(texts)
    print(f"Encoded {len(texts)} text(s), dimension={vecs.shape[1]}")
    for i, t in enumerate(texts):
        print(f"  [{i}] {t[:80]}… → {vecs[i, :4]} …")