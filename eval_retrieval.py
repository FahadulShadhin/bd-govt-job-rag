"""Offline retrieval-quality evaluation (not part of the pytest suite).

Compares embedding models on a hand-labelled query set drawn from the real
documents in ``output/``.  Relevance is defined as "the chunk contains the
query's key term", which is a deliberately strict, objective proxy for
"this posting is what the user asked for".

Run:  python eval_retrieval.py
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from jobrag.bm25 import DEFAULT_RRF_WEIGHTS, BM25Index, reciprocal_rank_fusion
from jobrag.chunking import chunk_output_dir

# (query, substring that makes a chunk relevant)
QUERIES = [
    ("কম্পিউটার অপারেটর", "কম্পিউটার অপারেটর"),
    ("সহকারী পরিচালক", "সহকারী পরিচালক"),
    ("মেডিকেল অফিসার", "মেডিকেল অফিসার"),
    ("সহকারী শিক্ষক", "শিক্ষক"),
    ("পরীক্ষার ফি জমাদান", "পরীক্ষার ফি"),
    ("বয়সসীমা", "বয়সসীমা"),
    ("শিক্ষাগত যোগ্যতা", "শিক্ষাগত যোগ্যতা"),
    ("online application deadline", "অনলাইনে আবেদন"),
]

# name -> (model id, query prefix, passage prefix)
MODELS = {
    "paraphrase-mlm (baseline)": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""
    ),
    "multilingual-e5-small (used)": (
        "intfloat/multilingual-e5-small", "query: ", "passage: "
    ),
}


def load_corpus() -> list[str]:
    import pathlib

    texts: list[str] = []
    for d in sorted(pathlib.Path("output").iterdir()):
        if (d / "pages.json").exists():
            texts.extend(c["text"] for c in chunk_output_dir(d))
    return texts


def evaluate(texts: list[str], model_id: str, q_prefix: str, p_prefix: str) -> dict:
    """Rank the corpus for every query and score semantic / BM25 / hybrid.

    ``MRR`` is the mean of 1/rank of the first relevant chunk; ``hit@1`` is
    how many queries put a relevant chunk first.  A chunk is relevant when it
    contains the query's key term -- strict and objective, though it
    under-credits genuinely relevant paraphrases.
    """
    model = SentenceTransformer(model_id)
    passages = model.encode(
        [f"{p_prefix}{t}" for t in texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    lexical = BM25Index(texts)
    ranks: dict[str, list[int]] = {"semantic": [], "bm25": [], "hybrid": []}

    for query, needle in QUERIES:
        qv = model.encode(
            [f"{q_prefix}{query}"], normalize_embeddings=True, show_progress_bar=False
        )[0]
        semantic_order = [int(i) for i in np.argsort(-passages @ qv)]
        lexical_order = [int(hit["id"]) for hit in lexical.search(query, top_k=len(texts))]
        hybrid_order = reciprocal_rank_fusion(
            [semantic_order, lexical_order], top_k=len(texts),
            weights=DEFAULT_RRF_WEIGHTS,
        )

        for mode, order in (
            ("semantic", semantic_order),
            ("bm25", lexical_order),
            ("hybrid", hybrid_order),
        ):
            # Rank = position in the sorted order, not the chunk's own id.
            ranks[mode].append(
                next(
                    (k + 1 for k, idx in enumerate(order) if needle in texts[idx]),
                    len(texts) + 1,
                )
            )

    return {
        mode: {
            "mrr": float(np.mean([1.0 / r for r in mode_ranks])),
            "hit@1": sum(1 for r in mode_ranks if r == 1),
            "ranks": mode_ranks,
        }
        for mode, mode_ranks in ranks.items()
    }


def main() -> None:
    texts = load_corpus()
    print(f"corpus: {len(texts)} chunks, {len(QUERIES)} queries\n")
    header = f"{'model':32} {'mode':10} {'MRR':>6} {'hit@1':>7}  ranks"
    print(header)
    print("-" * len(header))
    for name, (model_id, q_prefix, p_prefix) in MODELS.items():
        results = evaluate(texts, model_id, q_prefix, p_prefix)
        for mode in ("semantic", "bm25", "hybrid"):
            r = results[mode]
            print(
                f"{name:32} {mode:10} {r['mrr']:6.3f} "
                f"{r['hit@1']:3d}/{len(QUERIES):<3}  "
                f"{[int(x) for x in r['ranks']]}"
            )
        print()


if __name__ == "__main__":
    main()
