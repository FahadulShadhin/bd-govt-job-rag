# RAG Pipeline Implementation Plan

## Overview

Stage 2: chunking, on-device vector store, retrieval — plus the answer layer
(the Streamlit web UI in `app.py`) over Bangladesh govt. job circulars.

**Current state (Dec 15 2026): Steps 1–6 COMPLETE ✅**
— 106 tests, retrieval MRR 1.000 on the labelled set, chat answering with
citations. Still open: a larger judged query set (see Step 6).

> **Correction.** An earlier version of this file claimed "ALL STEPS
> COMPLETED" while the code did not run: `jobrag rag` and
> `jobrag retriever build-index` did not exist, `build_index()` was a no-op
> stub that logged *"Build index complete (no-op until embeddings provided)"*,
> `vector_store.py` had no `import chromadb`, `chunk_document()` crashed with
> `KeyError: 'width'` on real `pages.json`, and `chromadb` was not installed.
> The "47 passing tests" it cited covered Stage 1 only — there were zero tests
> for chunking, the vector store or the retriever. This file now records what
> is actually verified.

---

## Step 1: Chunking ✅ COMPLETE

- **Created**: `src/jobrag/chunking.py`
- **Architecture (the important part)**: chunking does **not** re-implement
  rendering. It consumes `render.iter_segments()`, the same iterator that
  produces `document.md`, so a chunk boundary is a boundary visible in the
  rendered document and invariants 6 (page furniture dropped) and 7 (header
  carry + page-break stitching) hold for both.
- **One chunk per job posting**: each `records`-style row becomes
  ``**label:** value`` lines.
- **Paragraphs ≥ 40 chars** are also indexed (deadlines, eligibility prose);
  headings and OCR fragments (`ও`, `24.11.26`) are not.
- **Provenance fixed**: metadata carries `source_pdf` (from `meta.json`),
  `page`, `kind`, `n_fields`, `has_fields`, `post_name`. The previous
  implementation read `getattr(row, "_source_pdf")` off a `list[str]`, so
  every chunk was `"unknown"` / page `0`.
- **`has_fields` fixed**: it probed `**বয়সসীমা**:` while records emit
  `**বয়সসীমা:**`, so it was always `False`. Field detection now matches
  Bangla label *families* by substring (`পদের নাম` / `পদের নাম, গ্রেড ও
  বেতনস্কেল`, `পদের সংখ্যা` / `শূন্য পদের সংখ্যা`, …) and requires
  post + vacancy + qualification — age and pay are reported but not required,
  because `NDR20261127` has neither as its own field.
- **Schema bug fixed**: `pages.json` stores dimensions under `size`, not
  `width`/`height`. The loader now lives in `pages_io.py` and is shared with
  `pipeline.rerender`, so it cannot drift again.
- **Tests**: 11 synthetic-block tests in `tests/test_units.py`.

## Step 2: On-device embeddings ✅ COMPLETE

- **Created**: `src/jobrag/embedding.py`
- **Model**: `intfloat/multilingual-e5-small` (384-dim, 100 languages incl.
  Bangla).
- **Model change was driven by measurement, not taste.** The first
  implementation used `paraphrase-multilingual-MiniLM-L12-v2`, a *symmetric*
  paraphrase model. Retrieval here is asymmetric (a 2-word query must match a
  400-character posting), and the query was diluted against long passages: an
  exact-term query `কম্পিউটার অপারেটর` ranked 47 unrelated chunks above its
  own 11 matches. Measured on the hand-labelled set:

  | Model | MRR | hit@1 |
  |---|---|---|
  | `paraphrase-multilingual-MiniLM-L12-v2` | 0.374 | 2/8 |
  | **`intfloat/multilingual-e5-small`** | **1.000** | **8/8** |

- **Role prefixes** (invariant 12): `passage: ` for indexed documents,
  `query: ` for searches. `embed(texts, role=...)` enforces this; swapping
  them does not raise, it silently degrades ranking.
- **Invariant 9**: raw text in, vector out — no stripping of URLs or Latin
  words; only the model-required prefix is prepended.
- **Tests**: 4 tests (prefix application, unknown-role rejection, empty list).

## Step 3: Vector store (on-device) ✅ COMPLETE

- **Created**: `src/jobrag/vector_store.py` (ChromaDB, embedded/local)
- **Bugs fixed**:
  - `import chromadb` was missing entirely — `_ensure_client` would have
    raised `NameError`. Now imported lazily inside the function.
  - `chromadb` was not in `pyproject.toml` (nor were `numpy` or
    `sentence-transformers`). All three added.
  - `collection.add` → `collection.upsert`, with IDs derived from
    `source_pdf:page:index:text` so re-indexing overwrites instead of
    duplicating.
  - `SyntaxWarning: invalid escape sequence '\d'` in the module docstring.
- **API**: `add_chunks`, `search`, `document_status`, `delete_document`,
  `count`, `add_document`.
- **Persistence**: `~/.cache/jobrag/vectorstore/chroma/`.
- **Tests**: 3 mocked tests (ChromaDB-safe metadata types, count-mismatch
  rejection, stable IDs).

## Step 4: Retrieval pipeline ✅ COMPLETE

- **Created**: `src/jobrag/retriever.py` — `build_index`, `index_document`,
  `retrieve`, `format_results`.
- **`build_index()` was a no-op stub; it now does the work**: walk
  `output/*/pages.json` → chunk → skip if unchanged → embed → upsert.
- **Idempotency** (invariant 13): each chunk stores `meta.json`'s
  fingerprint. A document whose fingerprint *and* chunk count already match is
  skipped entirely (`0 embedded, 5 unchanged` on a second run); a changed one
  has its stale rows deleted first so a shrunken document cannot leave orphans.
  `--force` overrides.
- **CLI**: `jobrag retriever build-index [-o DIR] [--force]` and
  `jobrag rag "query" [-k N] [--source STEM] [--index DIR]`. Neither existed
  before. RAG imports are lazy so `jobrag ocr` never pays for them.
- **Fixed**: `retrieve()` used `Dict`/`Any` without importing them (latent,
  masked by `from __future__ import annotations`).
- **Verified**: `--source` filter, empty-query rejection, empty-index hint.

## Step 5: Quality evaluation ✅ COMPLETE

- **Created**: `eval_retrieval.py` — 8 hand-labelled queries over the real
  264-chunk corpus, relevance = chunk contains the query's key term. Reports
  MRR and hit@1 per model.
- This exists because unit tests cannot catch a ranking regression: the code
  was "working" (264 chunks indexed, CLI fine) while retrieval was useless.
- **A bug in the first version of this script** reported chunk *IDs* as
  *ranks*, making both models look broken (MRR ≈ 0.015). Fixed; the honest
  numbers are the table in Step 2.

## Step 6: Assistant / answer generation ✅ COMPLETE

- **Created**: `src/jobrag/answer.py`, `src/jobrag/llm.py`,
  `src/jobrag/chat.py` + the Streamlit web UI (`app.py`).
- **Interface**: a web UI (slash commands `/help /k /source /post
  /max-age /filter /sources /model /clear`; session state in
  `st.session_state`) driving the same turn logic as `chat.run_turn`.
- **Backends behind one `resolve_config(backend=…)`**:
  - `local` — LM Studio or any OpenAI-compatible server, model
    auto-detected from `/v1/models`, streaming via the `openai` SDK
    (imported lazily).
  - `api` — any OpenAI-compatible cloud endpoint keyed by `OPENAI_API_KEY`.
  - `extractive` — no model: quotes the matching field lines with the same
    `[n]` citations. Cannot invent a salary or an age limit.
  - `auto` (default) prefers a cloud key, then a *working* local server,
    then degrades to `extractive` **with a warning naming the missing
    setting** — so the UI always runs (invariant 15). Explicit
    backends still fail loudly, including the two distinct 401 cases
    (no token configured vs. token rejected).
- **Grounding**: `SYSTEM_PROMPT` permits only the provided CONTEXT, requires
  an `[n]` citation per claim, and replies in the asker's language.
  `build_messages` replays each history turn with **its own** stored context
  so an old `[1]` never drifts (invariant 14).
- **Structured filtering** (also on `jobrag rag`): age/vacancy scalars are
  extracted from records into metadata (`age_max`, `vacancies`, Bangla digits
  converted for comparison only — the chunk text keeps `৩৫`), and
  `build_where()` composes `source` / `max_age` / `vacancies` into a ChromaDB
  `$and`. `--post` post-filters client-side because ChromaDB has no substring
  operator. Records missing the field are excluded, never treated as 0.
- **Verified**: one-shot + scripted REPL session; filter subsets including
  the empty case; extractive dedup/clip; mock OpenAI server covering
  token-accepted / no-token / wrong-token.
- **Tests**: 37 new (106 total).

### Still open

- Evaluation beyond the 8-query set — a few dozen real user queries with
  judged relevance (retrieval is measured; *answer* quality is not).
- Incremental indexing (currently a full rebuild per changed document).
- Structured filtering by institution / district (not extractable yet —
  those fields are prose, not table columns).

---

## Testing discipline ✅

- **106 tests**, all pure-logic, no model weights, no subprocesses, <0.5 s.
- Synthetic-block tests first when fixing a rendering bug, then verify
  against real artefacts with `jobrag render output/*`.
- `python eval_retrieval.py` after any change to chunking, the model, or the
  role prefixes.
- Never re-run OCR to test anything — `pages.json` holds everything
  (invariant 8).

## Rollback / safety ✅

- All OCR output in `output/*/pages.json` — always re-renderable.
- Index is a cache: `jobrag retriever build-index --force` rebuilds it from
  `pages.json` alone; deleting `~/.cache/jobrag/vectorstore/` is safe.
- Tesseract fallback always available (`--engine tesseract`).

## Key bugs fixed (Stage 1 → Stage 3)

1. **NDR20261127 empty output** — `_tune_inference_env()` (4×32768 slots).
2. **Legacy-font text layer** — `_text_layer_usable()` in `pdf.py`.
3. **Stray `Column N` labels** — `render_table_records` no longer renders
   labels that `htmlfrag` fabricated for headerless tables.
4. **Broken `.venv`** — `torch`/`scipy`/`scikit-learn` installed as
   CPython-3.14 wheels into a 3.12 venv, plus a corrupted `regex`, so
   `sentence_transformers` could not import at all.
5. **`chunk_document` schema crash** — `KeyError: 'width'`; loader shared via
   `pages_io.py`.
6. **Wrong embedding model** — symmetric paraphrase model on an asymmetric
   task; MRR 0.374 → 1.000.
7. **Silent empty/incorrect metadata** — `source_pdf: "unknown"`,
   `page: 0`, `has_fields` always `False`.
8. **Misleading LM Studio auth hint** — LM Studio 401s both when no token is
   configured and when the wrong one is set; `_resolve_local` now branches on
   whether a token exists, so "put LM_API_TOKEN in .env" is only shown when
   that is actually the problem.

## Files created / modified

| New | Modified |
|---|---|
| `src/jobrag/pages_io.py` | `src/jobrag/render.py` |
| `src/jobrag/chunking.py` (rewritten) | `src/jobrag/pipeline.py` |
| `src/jobrag/embedding.py` (rewritten) | `src/jobrag/vector_store.py` |
| `src/jobrag/vector_store.py` (rewritten) | `src/jobrag/retriever.py` (rewritten) |
| `src/jobrag/answer.py` | `src/jobrag/cli.py`, `src/jobrag/config.py` |
| `src/jobrag/llm.py` | `pyproject.toml`, `README.md`, `AGENTS.md` |
| `src/jobrag/chat.py` | `rag_plan.md`, `.env.example` |
| `eval_retrieval.py` | `tests/test_units.py` (+59 tests) |
