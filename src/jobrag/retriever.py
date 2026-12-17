"""Retrieval pipeline for Bangla + English job circular chunks.

Ties together the on-device embedding model and the ChromaDB vector store:

* ``index_document`` / ``build_index`` -- chunk a document, embed it, store it.
  Both are idempotent: the source PDF's fingerprint from ``meta.json`` is kept
  alongside each chunk, so an unchanged document is skipped entirely and a
  changed one has its stale rows replaced.  Nothing here can trigger a re-OCR
  (invariant 8).
* ``retrieve`` -- hybrid retrieval: dense embeddings (E5) plus lexical BM25
  over the same ChromaDB rows, fused with Reciprocal Rank Fusion (RRF).

Key design (matching AGENTS.md invariants):
- Invariant 9: Query text passed raw to ``embed()`` — no normalisation away
  from Latin words, URLs, or Bangla glyphs.  BM25 tokenisation also keeps
  Latin words/URLs and Bengali marks intact (case-folding only).
- Invariant 10: Retrieved chunks preserve field shapes (বয়সসীমা,
  পদের সংখ্যা, বেতন স্কেল) so callers can pattern-match.
- ChromaDB is the only chunk store.  The BM25 index is rebuilt from those
  rows per query, so deleting/re-indexing a document updates both sides
  together and no second index can go stale.
- Embedding and storage are fully on-device.  *Answer generation*
  (the chat UI) may call an external LLM when the user configures one in
  ``.env``; retrieval itself never sends anything over the network.
"""

from __future__ import annotations

import logging
import pathlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import jobs_db
from .bm25 import DEFAULT_RRF_WEIGHTS, BM25Index, reciprocal_rank_fusion
from .chunking import chunk_document
from .chunks_md import write_chunks_md
from .embedding import embed
from .vector_store import (
    add_chunks,
    delete_document,
    document_status,
    load_chunks,
    search,
)

_logger = logging.getLogger(__name__)

#: ``hybrid`` (default) = E5 + BM25; ``semantic`` = embeddings only;
#: ``bm25`` = exact keyword matching only.
RETRIEVAL_MODES = ("hybrid", "semantic", "bm25")


# ---------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------

def _sync_jobs_db(source_pdf: str, chunks: Sequence[Dict[str, Any]]) -> None:
    """Refresh structured rows for one document; never fail indexing over it."""
    try:
        jobs_db.sync_document_jobs_db(source_pdf, chunks)
    except Exception as exc:  # SQLite lock / permission error
        _logger.warning("Structured DB sync failed for %s: %s", source_pdf, exc)


def _backfill_jobs_db(
    source_pdf: str, chunks: Sequence[Dict[str, Any]], fingerprint: str = ""
) -> None:
    """Populate structured rows for an unchanged document when missing/stale.

    Covers two cases without re-embedding or re-OCR: the first run after the
    structured layer was added (no ``jobs.sqlite`` yet), and a changed
    projection after an extraction improvement.  A no-op when the source is
    already present with matching fingerprint and record count.
    """
    expected = sum(1 for chunk in chunks if chunk.get("meta", {}).get("kind") == "record")
    try:
        stored_count, stored_fp, populated = jobs_db.source_status(source_pdf)
    except Exception:
        stored_count, stored_fp, populated = 0, "", False
    needs_sync = (
        not populated
        or (fingerprint and stored_fp != fingerprint)
        or stored_count != expected
    )
    if needs_sync:
        _sync_jobs_db(source_pdf, chunks)


def index_document(
    out_dir: str | Path,
    table_style: str = "records",
    force: bool = False,
) -> Dict[str, Any]:
    """Chunk, embed and store one ``jobrag ocr`` output directory.

    Parameters
    ----------
    out_dir:
        An output directory containing ``pages.json`` (and ideally
        ``meta.json`` for provenance).
    table_style:
        ``"records"`` (default) or ``"markdown"``.  Use ``records`` for
        retrieval — it is what makes a chunk one complete job posting.
    force:
        Re-embed even when the stored fingerprint matches.

    Returns
    -------
    dict with ``document``, ``chunks``, ``embedded`` and ``status``
    (``"indexed"``, ``"unchanged"`` or ``"empty"``).
    """
    out_dir = pathlib.Path(out_dir)
    pages_path = out_dir / "pages.json"
    if not pages_path.exists():
        raise FileNotFoundError(f"no pages.json in {out_dir}")

    chunks = chunk_document(pages_path, table_style=table_style)
    if not chunks:
        _logger.warning("No chunks produced from %s", out_dir)
        write_chunks_md(out_dir, chunks, out_dir.name)
        return {"document": out_dir.name, "chunks": 0, "embedded": 0, "status": "empty"}

    source_pdf = chunks[0]["meta"].get("source_pdf", out_dir.name)
    fingerprint = chunks[0]["meta"].get("fingerprint", "")

    # Always keep the human-readable chunk export in sync with the chunks,
    # even when the vector index is already up to date (also backfills old
    # outputs that predate chunks.md).
    write_chunks_md(out_dir, chunks, source_pdf)

    if not force and fingerprint:
        stored_count, stored_fp = document_status(source_pdf)
        if stored_fp == fingerprint and stored_count == len(chunks):
            _backfill_jobs_db(source_pdf, chunks, fingerprint)
            _logger.info(
                "%s: unchanged (%d chunks already indexed) — skipping",
                source_pdf,
                stored_count,
            )
            return {
                "document": source_pdf,
                "chunks": len(chunks),
                "embedded": 0,
                "status": "unchanged",
            }

    # Fingerprint differs (or force): drop the stale rows first so a shrunken
    # document cannot leave orphaned chunks behind.
    if document_status(source_pdf)[0]:
        delete_document(source_pdf)

    texts = [c["text"] for c in chunks]
    vectors = embed(texts)
    add_chunks(chunks, vectors)
    _sync_jobs_db(source_pdf, chunks)

    _logger.info("%s: indexed %d chunks", source_pdf, len(chunks))
    return {
        "document": source_pdf,
        "chunks": len(chunks),
        "embedded": len(chunks),
        "status": "indexed",
    }


def build_index(
    pages_dir: str | Path = "output",
    table_style: str = "records",
    force: bool = False,
) -> Dict[str, Any]:
    """Index every ``pages.json`` found under *pages_dir*.

    Walks one level of *pages_dir* for ``jobrag ocr`` output directories,
    indexes each, and returns an aggregate summary.

    Example
    -------
    >>> from jobrag.retriever import build_index
    >>> build_index("output")["embedded"]
    293
    """
    base = pathlib.Path(pages_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"not a directory: {pages_dir}")

    summary = {
        "documents": 0,
        "chunks": 0,
        "embedded": 0,
        "unchanged": 0,
        "skipped": [],
    }

    for out_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        if not (out_dir / "pages.json").exists():
            continue
        try:
            result = index_document(out_dir, table_style=table_style, force=force)
        except Exception as exc:  # one bad document must not abort the run
            _logger.warning("Failed to index %s: %s", out_dir, exc)
            summary["skipped"].append(out_dir.name)
            continue

        summary["documents"] += 1
        summary["chunks"] += result["chunks"]
        summary["embedded"] += result["embedded"]
        if result["status"] == "unchanged":
            summary["unchanged"] += 1

    return summary


# ---------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------

def build_where(
    source: Optional[str] = None,
    max_age: Optional[int] = None,
    vacancies: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Compose a ChromaDB ``where`` clause from structured filters.

    ``source`` matches a PDF stem exactly, ``max_age`` keeps postings whose
    age limit is *at most* that many years (``age_max <= N``), and
    ``vacancies`` keeps postings with *at least* that many open posts.

    Documents that lack a filtered key are excluded -- a record with no age
    field is not "age 0" and must not match an age filter.
    """
    conditions: List[Dict[str, Any]] = []
    if source:
        conditions.append({"source_pdf": source})
    if max_age is not None:
        conditions.append({"age_max": {"$lte": int(max_age)}})
    if vacancies is not None:
        conditions.append({"vacancies": {"$gte": int(vacancies)}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _hit_key(hit: Dict[str, Any]) -> str:
    """Stable identity for fusing a semantic and a lexical hit."""
    if hit.get("id"):
        return str(hit["id"])
    meta = hit.get("metadata") or {}
    return (
        f"{meta.get('source_pdf', '')}:{meta.get('page', '')}:"
        f"{str(hit.get('document', ''))[:80]}"
    )


def _lexical_search(
    query: str,
    top_k: int,
    where: Optional[Dict[str, Any]],
    post: Optional[str],
) -> List[Dict[str, Any]]:
    """BM25 over the same chunks ChromaDB stores (no second index)."""
    rows = load_chunks(where=where)
    if not rows:
        return []
    index = BM25Index(
        [row["document"] for row in rows],
        ids=[row["id"] for row in rows],
        metadatas=[row["metadata"] for row in rows],
    )
    return index.search(query, top_k=top_k, post=post)


def _fuse(
    semantic_hits: Sequence[Dict[str, Any]],
    lexical_hits: Sequence[Dict[str, Any]],
    top_k: int,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """Merge two rankings with weighted RRF and keep both score types.

    A chunk found by both retrievers rises above chunks found by only one;
    ``distance`` stays available for semantic hits and ``bm25_score`` for
    lexical hits, so the CLI can explain why a result ranked where it did.
    """
    semantic_keys = [_hit_key(hit) for hit in semantic_hits]
    lexical_keys = [_hit_key(hit) for hit in lexical_hits]
    fused = reciprocal_rank_fusion(
        [semantic_keys, lexical_keys],
        top_k=top_k,
        k=rrf_k,
        weights=DEFAULT_RRF_WEIGHTS,
    )

    semantic_by_key = {_hit_key(hit): hit for hit in semantic_hits}
    lexical_by_key = {_hit_key(hit): hit for hit in lexical_hits}
    semantic_rank = {key: rank for rank, key in enumerate(semantic_keys, 1)}
    lexical_rank = {key: rank for rank, key in enumerate(lexical_keys, 1)}

    results: List[Dict[str, Any]] = []
    for key in fused:
        semantic = semantic_by_key.get(key)
        lexical = lexical_by_key.get(key)
        base = dict(semantic or lexical or {})
        base["metadata"] = dict(base.get("metadata") or {})

        sources = []
        score = 0.0
        if semantic is not None:
            sources.append("semantic")
            score += 1.0 / (rrf_k + semantic_rank[key])
            if "distance" in semantic:
                base["distance"] = semantic["distance"]
        if lexical is not None:
            sources.append("bm25")
            score += 1.0 / (rrf_k + lexical_rank[key])
            if "bm25_score" in lexical:
                base["bm25_score"] = lexical["bm25_score"]

        base["rrf_score"] = score
        base["sources"] = sources
        base["match"] = "+".join(sources)
        results.append(base)

    return results


def retrieve(
    query: str,
    top_k: int = 50,
    where: Optional[Dict[str, Any]] = None,
    post: Optional[str] = None,
    mode: str = "hybrid",
) -> List[Dict[str, Any]]:
    """Retrieve the top-k chunks for *query*.

    Parameters
    ----------
    query:
        Natural language query in Bangla, English, or mixed.  Passed raw to
        ``embed()`` (invariant 9) — no preprocessing strips URLs or English.
    top_k:
        Number of results to return.
    where:
        Optional ChromaDB ``where`` filter, e.g.
        ``{"source_pdf": "NDR20261127"}`` or ``build_where(...)``.
    post:
        Optional post-name substring filter, e.g. ``"কম্পিউটার"``.  Applied
        to both retrievers because ChromaDB metadata has no substring
        operator, so candidates are over-fetched and narrowed client-side.
    mode:
        ``"hybrid"`` (default) fuses E5 semantic search with BM25 exact-term
        search using Reciprocal Rank Fusion.  ``"semantic"`` and ``"bm25"``
        expose either half alone for debugging/evaluation.

    Returns
    -------
    List[Dict]
        Each dict has ``"id"``, ``"document"`` (the chunk text) and
        ``"metadata"``.  Semantic hits also carry ``"distance"``; BM25 hits
        carry ``"bm25_score"``; hybrid hits carry ``"rrf_score"``,
        ``"sources"`` and ``"match"``.
    """
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    mode = (mode or "hybrid").lower()
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, got {mode!r}")

    # A substring filter can drop many candidates, so widen the fetch and
    # narrow afterwards rather than returning fewer than top_k by accident.
    filtered_k = top_k * 10 if post else top_k
    hybrid_k = top_k * 10 if post else max(top_k * 4, 20)

    if mode == "bm25":
        results = _lexical_search(query, filtered_k, where, post)[:top_k]
        _logger.info("Retrieved %d BM25 results for %r", len(results), query[:60])
        return results

    # role="query" is mandatory: E5 indexes with "passage: " and searches with
    # "query: ".  Swapping them silently wrecks ranking.
    query_embedding = embed([query], role="query")[0]  # shape (EMBEDDING_DIM,)
    fetch_k = hybrid_k if mode == "hybrid" else filtered_k
    semantic_hits = search(query_embedding, top_k=fetch_k, where=where)

    if post:
        needle = post.casefold()
        semantic_hits = [
            hit
            for hit in semantic_hits
            if needle in str(hit.get("metadata", {}).get("post_name", "")).casefold()
        ]

    if mode == "semantic":
        results = semantic_hits[:top_k]
        _logger.info(
            "Retrieved %d semantic results for %r", len(results), query[:60]
        )
        return results

    lexical_hits = _lexical_search(query, hybrid_k, where, post)
    results = _fuse(semantic_hits, lexical_hits, top_k=top_k)
    _logger.info(
        "Retrieved %d hybrid results (%d semantic, %d BM25) for %r",
        len(results),
        len(semantic_hits),
        len(lexical_hits),
        query[:60],
    )
    return results


def format_results(results: List[Dict[str, Any]], query: str) -> str:
    """Render retrieval results as readable plain text for the CLI."""
    if not results:
        return f"No results found for: {query}"

    lines = [f"Top {len(results)} results for: {query}", "=" * 60]
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        match = r.get("match") or (
            "semantic" if "distance" in r else "bm25" if "bm25_score" in r else "?"
        )
        header = f"\n#{i}  match: {match}"
        if "rrf_score" in r:
            header += f"  rrf: {float(r['rrf_score']):.4f}"
        lines.append(header)
        if "distance" in r:
            lines.append(f"    distance: {float(r['distance']):.4f}")
        if "bm25_score" in r:
            lines.append(f"    bm25   : {float(r['bm25_score']):.3f}")
        lines.append(f"    source : {meta.get('source_pdf', '?')}")
        lines.append(f"    page   : {int(meta.get('page', 0)) + 1}")
        if meta.get("post_name"):
            lines.append(f"    post   : {meta['post_name']}")
        facts = []
        if "age_max" in meta:
            facts.append(f"age ≤ {meta['age_max']}")
        if "vacancies" in meta:
            facts.append(f"vacancies {meta['vacancies']}")
        if facts:
            lines.append(f"    facts  : {', '.join(facts)}")
        lines.append(f"    kind   : {meta.get('kind', '?')}")
        lines.append("    " + "-" * 56)
        lines.extend("    " + ln for ln in r.get("document", "").splitlines())
    return "\n".join(lines)


# -----------------------------------------------------------------
# CLI entry point: python -m jobrag.retriever "query"
# -----------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('Usage: python -m jobrag.retriever "query" [top_k] [mode]')
        print("       python -m jobrag.retriever --index [dir]")
        print(f"       mode: {' | '.join(RETRIEVAL_MODES)} (default: hybrid)")
        sys.exit(2)

    if sys.argv[1] == "--index":
        target = sys.argv[2] if len(sys.argv) > 2 else "output"
        stats = build_index(target)
        print(
            f"Indexed {stats['documents']} document(s): "
            f"{stats['embedded']} chunk(s) embedded, "
            f"{stats['unchanged']} unchanged, "
            f"{stats['chunks']} total"
        )
        sys.exit(0)

    query = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    mode = sys.argv[3] if len(sys.argv) > 3 else "hybrid"
    print(format_results(retrieve(query, top_k=top_k, mode=mode), query))
