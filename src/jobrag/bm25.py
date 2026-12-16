"""Pure-Python BM25 lexical search for Bangla + English circular chunks.

The vector store already holds every chunk's text, so the lexical index is
built from those same rows at query time.  That keeps one source of truth:
deleting or re-indexing a document changes both the embeddings and the BM25
corpus together, with no second index to persist or invalidate.

Why BM25 alongside embeddings
-----------------------------
Dense retrieval is strong on paraphrases (``অনলাইনে আবেদন`` for an English
"online application" query) but can miss an exact rare token such as a post
name or a URL.  BM25 rewards an exact term in proportion to how rare it is in
the corpus, which is exactly the failure mode of a semantic-only search.
``retriever.retrieve`` fuses the two rankings (see ``reciprocal_rank_fusion``)
rather than comparing their scores directly -- BM25 scores and cosine
distances are not on the same scale.

Tokenisation notes
------------------
* Bengali letters, marks and digits are matched as one token
  (``[\\u0980-\\u09FF]+``); punctuation such as ``।`` separates words.
* Latin text is case-folded, so ``Teacher`` and ``teacher`` match.
* URLs are split into their labels (``www.taxeszonesylhet.gov.bd`` ->
  ``www``, ``taxeszonesylhet``, ``gov``, ``bd``); the same tokenizer runs on
  the query, so an exact URL query still matches.
* ZWJ/ZWNJ are removed before matching because OCR inserts them
  inconsistently inside Bengali conjuncts.
* The *stored* text is never altered -- only the token stream used for
  matching (invariant 9: never normalise away Latin words or URLs).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

#: Bengali block + Latin/digits.  ``\w`` alone misses Bengali vowel signs
#: (they are combining marks), so the block is matched explicitly.
_WORD_RE = re.compile(r"[0-9a-z_\u0980-\u09FF]+")

_ZWJ = "\u200c\u200d"


def tokenize(text: str) -> List[str]:
    """Split *text* into lower-cased word tokens for BM25 matching.

    The transformation is for matching only; the caller's stored document
    text is untouched.
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.translate({ord(ch): None for ch in _ZWJ})
    return _WORD_RE.findall(normalized.casefold())


class BM25Index:
    """An in-memory Okapi BM25 index over a list of chunk texts.

    Parameters
    ----------
    documents:
        Chunk texts in their original form.
    ids:
        Optional stable IDs (ChromaDB chunk IDs).  Defaults to the index as a
        string, which is enough for standalone use and evaluation.
    metadatas:
        Optional per-document metadata (``source_pdf``, ``page``,
        ``post_name``, …), returned with each hit.
    k1, b:
        Standard BM25 parameters.  The defaults are the usual
        ``k1=1.5`` / ``b=0.75``.
    """

    def __init__(
        self,
        documents: Sequence[str],
        ids: Optional[Sequence[str]] = None,
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = list(documents)
        count = len(self.documents)
        self.ids = list(ids) if ids is not None else [str(i) for i in range(count)]
        self.metadatas = (
            [dict(m or {}) for m in metadatas]
            if metadatas is not None
            else [{} for _ in range(count)]
        )
        if len(self.ids) != count or len(self.metadatas) != count:
            raise ValueError("documents, ids and metadatas must have equal length")

        self.k1 = float(k1)
        self.b = float(b)
        self._tokens = [tokenize(document) for document in self.documents]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._avgdl = (sum(self._lengths) / count) if count else 0.0

        postings: Dict[str, List[tuple[int, int]]] = {}
        for index, tokens in enumerate(self._tokens):
            for term, frequency in Counter(tokens).items():
                postings.setdefault(term, []).append((index, frequency))
        self._postings = postings

        # Lucene/ATIRE-style IDF: always positive, unlike the classic formula
        # which goes negative for a term appearing in more than half the corpus.
        self._idf = {
            term: math.log(1.0 + (count - len(entries) + 0.5) / (len(entries) + 0.5))
            for term, entries in postings.items()
        }

    def __len__(self) -> int:
        return len(self.documents)

    def search(
        self,
        query: str,
        top_k: int = 10,
        post: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return the highest-scoring chunks for *query*.

        Only documents with a positive BM25 score are returned: a query whose
        terms are absent must yield ``[]`` rather than an arbitrary tail of
        the corpus (which would pollute a hybrid ranking).

        ``post`` is the same case-insensitive substring filter used by the
        semantic path; it is applied before truncating to *top_k*.
        """
        if top_k <= 0 or not self.documents:
            return []

        terms = tokenize(query)
        if not terms:
            return []

        query_counts = Counter(terms)
        scores = [0.0] * len(self.documents)
        for term, query_frequency in query_counts.items():
            entries = self._postings.get(term)
            if not entries:
                continue
            idf = self._idf[term]
            for index, term_frequency in entries:
                length = self._lengths[index]
                denominator = term_frequency + self.k1 * (
                    1.0 - self.b + self.b * length / (self._avgdl or 1.0)
                )
                scores[index] += (
                    idf
                    * (term_frequency * (self.k1 + 1.0) / denominator)
                    * query_frequency
                )

        # Deterministic ties: earlier corpus position wins.
        order = sorted(
            (index for index, score in enumerate(scores) if score > 0.0),
            key=lambda index: (-scores[index], index),
        )

        needle = post.casefold() if post else None
        hits: List[Dict[str, Any]] = []
        for index in order:
            metadata = dict(self.metadatas[index])
            if needle is not None:
                if needle not in str(metadata.get("post_name", "")).casefold():
                    continue
            hits.append({
                "id": self.ids[index],
                "document": self.documents[index],
                "metadata": metadata,
                "bm25_score": float(scores[index]),
            })
            if len(hits) >= top_k:
                break
        return hits


#: Standard RRF damping and the default per-retriever weights.  Both
#: retrievers count equally; rank fusion only needs the ordering.
RRF_K = 60
DEFAULT_RRF_WEIGHTS: tuple[float, ...] = (1.0, 1.0)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Any]],
    top_k: int,
    k: int = RRF_K,
    weights: Optional[Sequence[float]] = None,
) -> List[Any]:
    """Fuse ranked lists of hashable items with weighted RRF.

    ``score(item) = sum(weight_i / (k + rank_i))``.  Rank fusion avoids the
    impossible comparison of a BM25 score with a cosine distance; it only
    needs each retriever's ordering.  ``k=60`` is the standard damping value
    from the original RRF paper.

    Ties keep the order in which an item was first seen, which makes the
    result deterministic.
    """
    if weights is None:
        weights = list(DEFAULT_RRF_WEIGHTS)

    scores: Dict[Any, float] = {}
    first_seen: Dict[Any, int] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, 1):
            if item not in scores:
                first_seen[item] = len(first_seen)
                scores[item] = 0.0
            scores[item] += float(weight) / (k + rank)

    ordered = sorted(
        scores,
        key=lambda item: (-scores[item], first_seen[item]),
    )
    return ordered[:top_k]
