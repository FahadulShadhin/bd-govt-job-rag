"""On-device vector store using ChromaDB.

Provides a minimal API for storing chunk embeddings and retrieving the most
similar chunks for a given query embedding.  ChromaDB is embedded/local — no
API keys, no external services.  The persistent path is under
``~/.cache/jobrag/vectorstore/`` so the database survives across runs.

Key design notes (matching AGENTS.md invariants):
- Invariant 9: Metadata stored alongside chunks preserves Bangla + English
  text intact; no normalisation away from Latin words or URLs.
- Invariant 10: Field-shape checks (বয়সসীমা ≈ ``^\\d{2} ব``, পদের সংখ্যা ≈
  ``^\\d{2} টি``, etc.) can be applied by callers on retrieved chunks.
- The store is purely on-device — ChromaDB files live under the project's
  cache directory; nothing is sent over the network.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .embedding import EMBEDDING_DIM

# ---------------------------------------------------------------------
# Persistent path
# ---------------------------------------------------------------------

_DATA_DIR = Path(os.environ.get(
    "JOBRAG_VECTORSTORE_DIR",
    str(Path.home() / ".cache" / "jobrag" / "vectorstore"),
))
_PERSIST_DIR = _DATA_DIR / "chroma"

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Lazy collection handle
# ---------------------------------------------------------------------

_client: Optional["chromadb.PersistentClient"] = None
_collection: Optional["chromadb.Collection"] = None


def _ensure_client() -> tuple["chromadb.PersistentClient", "chromadb.Collection"]:
    """Create (or reuse) the ChromaDB persistent client + collection.

    Returns
    -------
    (client, collection) — the same objects are returned on subsequent calls.
    """
    global _client, _collection

    if _client is not None and _collection is not None:
        return _client, _collection

    # Imported here so that merely importing this module stays cheap; the
    # ChromaDB stack is only pulled in when a store is actually touched.
    import chromadb

    _PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    _logger.info("Initialising ChromaDB at %s", _PERSIST_DIR)

    _client = chromadb.PersistentClient(path=str(_PERSIST_DIR))

    # We use a single collection for all job‑circular chunks.  The collection
    # metadata records the embedding dimension so we can catch mismatches early.
    _collection = _client.get_or_create_collection(
        name="jobcirculars",
        metadata={"embedding_dim": EMBEDDING_DIM},
    )

    _logger.info("Collection ready: %d documents", _collection.count())
    return _client, _collection


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def default_chunk_id(index: int, chunk: Dict[str, Any]) -> str:
    """Deterministic ChromaDB id for *chunk* at *index* within its document.

    Uses provenance + position rather than just the text, so re-indexing the
    same document overwrites its own rows instead of duplicating them.  Kept
    public so the Markdown chunk export shows the same ids as the database.
    """
    meta = chunk.get("meta", {})
    seed = (
        f"{meta.get('source_pdf', 'unknown')}"
        f":{meta.get('page', 0)}:{index}:{chunk.get('text', '')[:80]}"
    )
    short = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10]
    return f"chunk_{index:04d}_{short}"


def add_chunks(
    chunks: List[Dict[str, Any]],
    embeddings: np.ndarray,
    ids: Optional[List[str]] = None,
) -> List[str]:
    """Store chunks with their embeddings in the ChromaDB collection.

    Parameters
    ----------
    chunks:
        List of chunk dictionaries as returned by ``chunking.chunk_blocks()``.
        Each dict must have a ``"text"`` key (the ``**label:** value`` lines).
    embeddings:
        Array of shape ``(N, D)`` where ``N == len(chunks)`` and ``D == 384``
        (MiniLM dimension).  Rows correspond 1‑to‑1 with ``chunks``.
    ids:
        Optional list of string IDs for the chunks.  If ``None``, UUID‑based
        IDs are generated from the chunk text (first 8 words lower‑cased, with a
        short hash suffix to guarantee uniqueness).

    Returns
    -------
    List[str]
        The IDs that were written (either user‑provided or generated).
    """
    client, collection = _ensure_client()

    N = len(chunks)
    if N == 0:
        _logger.warning("No chunks to add")
        return []

    if embeddings.shape[0] != N:
        raise ValueError(
            f"Mismatch: {N} chunks but embeddings have shape {embeddings.shape}"
        )

    # Build IDs if not provided.  IDs are derived from the document's
    # provenance + position rather than the text, so re-indexing the same
    # document overwrites its own rows instead of duplicating them.
    if ids is None:
        ids = [default_chunk_id(i, chunk) for i, chunk in enumerate(chunks)]

    # ChromaDB expects lists; convert numpy types to Python natives.
    ids_list = list(ids)
    documents = [chunks[i].get("text", "") for i in range(N)]
    metadatas = []
    for i in range(N):
        m: Dict[str, Any] = {
            "source_pdf": chunks[i]["meta"].get("source_pdf", "unknown"),
            "page": int(chunks[i]["meta"].get("page", 0)),
            "kind": str(chunks[i]["meta"].get("kind", "record")),
            "n_fields": int(chunks[i]["meta"].get("n_fields", 0)),
            "has_fields": bool(chunks[i]["meta"].get("has_fields", False)),
        }
        # Optional provenance that lets an indexer skip unchanged documents.
        fingerprint = chunks[i]["meta"].get("fingerprint")
        if fingerprint:
            m["fingerprint"] = str(fingerprint)
        post_name = chunks[i]["meta"].get("post_name")
        if post_name:
            m["post_name"] = str(post_name)
        # Filterable scalars (see chunking._extract_scalars).  Only written
        # when present: ChromaDB excludes documents missing a filtered key,
        # so a record without an age field must not carry a fake age.
        for key in ("age_max", "vacancies"):
            value = chunks[i]["meta"].get(key)
            if value is not None:
                m[key] = int(value)
        metadatas.append(m)

    # ``upsert`` (not ``add``): re-indexing the same document replaces its
    # rows, so the operation is idempotent.
    collection.upsert(
        ids=ids_list,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    _logger.info("Added %d chunks (total in collection: %d)", N, collection.count())
    return ids_list


def search(
    query_embedding: np.ndarray,
    top_k: int = 50,
    where: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Search the vector store for the most similar chunks.

    Parameters
    ----------
    query_embedding:
        Array of shape ``(D,)`` (384 for MiniLM).  The query text is *not*
        encoded here — the caller should pass a pre‑computed embedding.
    top_k:
        Number of results to return.
    where:
        Optional ChromaDB ``where`` filter dict.  Useful for restricting searches
        to a particular PDF or page range.  Keys must match metadata keys
        (``"source_pdf"``, ``"page"``, ``"has_fields"``).

    Returns
    -------
    List[Dict]
        Each dict has keys:
        - ``"id"``: the chunk ID
        - ``"document"``: the chunk text (``**label:** value`` lines)
        - ``"metadata"``: the chunk metadata (source PDF, page, etc.)
        - ``"distance"``: ChromaDB distance metric (lower is more similar).
    """
    client, collection = _ensure_client()

    if collection.count() == 0:
        _logger.warning("Vector store is empty — no results")
        return []

    # Ensure the query embedding is a 1‑D float list.
    q = np.asarray(query_embedding, dtype=np.float32)
    if q.ndim != 1:
        raise ValueError("query_embedding must be 1‑D array")
    if q.shape[0] != collection.metadata["embedding_dim"]:  # type: ignore[attr-defined]
        raise ValueError(
            f"Query dimension {q.shape[0]} does not match collection "
            f"dimension {collection.metadata['embedding_dim']}"
        )

    results = collection.query(
        query_embeddings=[q.tolist()],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # ChromaDB returns parallel lists; build the user‑friendly output.
    hits: List[Dict[str, Any]] = []
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": float(results["distances"][0][i]),
                }
            )

    _logger.info("Search returned %d results (query dim: %d)", len(hits), q.shape[0])
    return hits


def load_chunks(
    where: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return every stored chunk (optionally narrowed by a ChromaDB filter).

    Used by the BM25 lexical side of hybrid retrieval.  ChromaDB remains the
    only chunk store, so keyword and semantic search cannot drift apart when
    a document is added, replaced or deleted.

    Returns a list of ``{"id", "document", "metadata"}`` dicts.
    """
    _, collection = _ensure_client()
    got = collection.get(where=where, include=["documents", "metadatas"])
    ids = list(got.get("ids") or [])
    documents = list(got.get("documents") or [])
    metadatas = list(got.get("metadatas") or [])
    # ChromaDB returns parallel lists; be defensive about a short/empty tail.
    return [
        {
            "id": ids[i],
            "document": documents[i] if i < len(documents) else "",
            "metadata": dict(metadatas[i] or {}) if i < len(metadatas) else {},
        }
        for i in range(len(ids))
    ]


# ---------------------------------------------------------------------
# Provenance helpers -- used to make indexing idempotent
# ---------------------------------------------------------------------

def document_status(source_pdf: str) -> tuple[int, str]:
    """Return ``(chunk_count, fingerprint)`` already stored for a document.

    An indexer compares the fingerprint against the one in ``meta.json``: if
    they match, the document is unchanged and re-embedding it would be wasted
    work (invariant 8 -- nothing here ever triggers a re-OCR).
    """
    _, collection = _ensure_client()
    got = collection.get(where={"source_pdf": source_pdf}, include=["metadatas"])
    metadatas = got.get("metadatas") or []
    fingerprints = {m.get("fingerprint", "") for m in metadatas if m}
    fingerprints.discard("")
    fingerprint = fingerprints.pop() if len(fingerprints) == 1 else ""
    return len(got.get("ids") or []), fingerprint


def delete_document(source_pdf: str) -> int:
    """Remove every chunk belonging to *source_pdf*.  Returns rows removed.

    The structured job-record projection (``jobs_db``) is pruned in the same
    call so deleting a circular can never leave stale rows behind in
    exhaustive list/count queries.
    """
    _, collection = _ensure_client()
    got = collection.get(where={"source_pdf": source_pdf}, include=[])
    ids = got.get("ids") or []
    if ids:
        collection.delete(ids=ids)
        _logger.info("Deleted %d stale chunks for %s", len(ids), source_pdf)
    try:
        from .jobs_db import delete_source

        delete_source(source_pdf)
    except Exception as exc:  # structured DB is auxiliary; never block pruning
        _logger.warning("Could not prune structured rows for %s: %s", source_pdf, exc)
    return len(ids)


def count() -> int:
    """Total chunks in the store."""
    _, collection = _ensure_client()
    return collection.count()


# ---------------------------------------------------------------------
# Convenience: add all chunks from a document's pages.json
# ---------------------------------------------------------------------

def add_document(document_path: str | Path, embeddings: np.ndarray) -> List[str]:
    """Load chunks from a ``pages.json`` file and add them to the store.

    Parameters
    ----------
    document_path:
        Path to ``pages.json`` (produced by Stage 1 OCR), or the output
        directory that contains it.
    embeddings:
        Array of shape ``(N, EMBEDDING_DIM)`` — one embedding per chunk, in
        exactly the order ``chunk_document`` returns them.  Most callers
        should use ``jobrag.retriever.index_document`` instead, which chunks
        and embeds in one step.
    """
    from jobrag.chunking import chunk_document

    path = Path(document_path)
    if path.is_dir():
        path = path / "pages.json"
    chunks = chunk_document(path, table_style="records")
    if not chunks:
        _logger.warning("No chunks found in %s", document_path)
        return []

    # If the caller passed fewer embeddings than chunks, we can't proceed.
    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings"
        )

    return add_chunks(chunks, embeddings)


# ---------------------------------------------------------------------
# CLI helper (optional)
# ---------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python -m jobrag.vector_store add|search ...")
        sys.exit(2)

    command = sys.argv[1]

    if command == "add":
        # python -m jobrag.vector_store add /path/to/pages.json /path/to/embeddings.npy
        pages_path = sys.argv[2]
        emb_path = sys.argv[3]
        embeddings = np.load(emb_path)
        ids = add_document(pages_path, embeddings)
        print(f"Added chunks with IDs: {ids}")

    elif command == "search":
        # python -m jobrag.vector_store search query_embedding.npy [top_k]
        emb_path = sys.argv[2]
        top_k = int(sys.argv[3]) if len(sys.argv) > 3 else 50
        emb = np.load(emb_path)
        hits = search(emb, top_k=top_k)
        for h in hits:
            print(f'ID: {h["id"]}')
            print(f'  doc (first 120): {h["document"][:120]}…')
            print(f'  meta: {h["metadata"]}')
            print(f'  dist: {h["distance"]:.4f}')
            print()