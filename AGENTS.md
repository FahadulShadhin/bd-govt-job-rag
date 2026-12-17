# AGENTS.md

Guidance for agents/contributors working on this repo.

## What this project is

Stage 1 of a RAG pipeline over Bangladesh government job circulars: extract
Bangla + English text from PDFs (mostly **image-only scans**) so it can be
chunked and retrieved later. The circulars are table-heavy — one row = one job
post — so **preserving table structure is the core problem**, not just reading
glyphs.

Stage 1 (OCR extraction), Stage 2 (chunking, on-device embedding, ChromaDB
vector store, hybrid BM25 + semantic retrieval, retrieval CLI), the answer
layer (the Streamlit web UI in `app.py`, with LM Studio / cloud-API /
extractive backends and source citations), the automated circular crawler
(`crawler.py` / `jobrag crawl`, currently Alljobs by Teletalk), and the
structured job-records layer (`jobs_db.py` + `router.py`: SQLite projection
for exhaustive list/count/filter questions) are all implemented and tested
end-to-end.

## Commands

```bash
source .venv/bin/activate          # Python 3.12 (uv-managed)
uv pip install -e .                # install package + `jobrag` entry point
uv pip install pytest              # test deps
uv pip install -e ".[web]"        # optional: the Streamlit web UI

python -m pytest tests/ -q         # all tests, pure logic (streamlit tests skip if missing)
python eval_retrieval.py          # retrieval-quality eval (downloads models)

jobrag crawl                       # download new Teletalk circular PDFs into documents/
jobrag crawl --loop --interval 900 # background crawler worker, pairs with `jobrag watch documents/`
jobrag crawl --dry-run             # show what would be downloaded
jobrag crawl --max-pages 1         # only the newest 20 listings
jobrag crawl --max-jobs 5          # only the 5 newest listings
jobrag inspect <file.pdf>          # what would happen (text layer vs scanned)
jobrag ocr <file.pdf|dir> [-r]     # full run  (surya default, ~25 s/page)
jobrag ocr <file.pdf> --engine tesseract   # fallback, ~1.5 s/page
jobrag render output/<stem>        # rebuild .md/.txt from pages.json, no OCR

jobrag retriever build-index       # chunk + embed output/*/pages.json (idempotent)
jobrag rag "সহকারী শিক্ষক" [-k N] [--source STEM] [--post TEXT] [--max-age N] [--mode hybrid|semantic|bm25]
jobrag rag "সব পদ তালিকা দাও"      # exhaustive → structured SQLite (no top-K)
jobrag rag "how many vacancies are there?"   # exact aggregate
jobrag jobs stats                  # records / complete rows / circulars
jobrag jobs sync                   # rebuild jobs.sqlite from ChromaDB
jobrag jobs list --post কম্পিউটার --min-salary 24000
jobrag jobs query "how many vacancies are there?"
jobrag jobs list --qualification স্নাতক --limit 20 --json

jobrag watch documents/            # background: OCR new/changed PDFs + reindex
jobrag watch documents/ --crawl teletalk  # also crawl the site every --crawl-interval (900 s)
jobrag watch documents/ --once     # one pass (cron / launchd)
jobrag watch documents/ --once --crawl teletalk  # crawl + OCR + reindex once
```

The chat UI is the Streamlit app at the repository root:

```bash
uv pip install -e ".[web]"        # once
streamlit run app.py
```

Useful `ocr` flags: `--pages 1,3-5`, `--table-style records|markdown`,
`--dpi`, `--lang` (tesseract), `--force`, `--keep-page-numbers`,
`--no-progress` (or `JOBRAG_NO_PROGRESS=1`).

A per-page progress bar is drawn on interactive stderr while OCR runs; log
lines are routed above it (`tqdm_logging_redirect`). The bar is off when
stderr is not a TTY.

**Fast iteration loop:** OCR output is expensive (Surya spawns a local
`llama-server`), but `pages.json` stores everything. Change
`render.py`/`htmlfrag.py` → `jobrag render output/*` → re-inspect. Never
re-run OCR to test rendering changes.

## Architecture

```mermaid
flowchart TB
    CLI["cli.py<br/>jobrag ocr / render / inspect"]
    CFG["config.py<br/>OcrConfig · ENGINE_DEFAULT_DPI · DROP_LABELS"]
    PIPE["pipeline.py<br/>process_pdf: cache · page split · batching"]

    PDF["pdf.py<br/>text-layer probe · PyMuPDF find_tables · page rasterising"]

    subgraph ENGINES["ocr/ — pluggable engines (OCREngine ABC)"]
        SUR["surya_engine.py<br/>default · 192 dpi · layout + tables"]
        TESS["tesseract_engine.py<br/>fallback · 300 dpi · ben+eng"]
    end

    BASE["ocr/base.py<br/>Block · PageOCR · reading order"]

    HTML["htmlfrag.py<br/>HTML fragment → Paragraph / Table<br/>rowspan+colspan expansion"]
    REND["render.py<br/>records | markdown · header carry<br/>page-break stitching · drop labels"]

    OUT[("output/&lt;stem&gt;/<br/>document.md · document.txt<br/>pages.json · meta.json")]

    CLI --> CFG --> PIPE
    PIPE -->|"fingerprint up to date"| OUT
    PIPE --> PDF
    PDF -->|"scanned pages → PIL images"| ENGINES
    PDF -->|"text-layer pages → blocks"| BASE
    ENGINES --> BASE
    BASE -->|"block.html"| HTML
    HTML --> REND
    REND --> OUT
    PIPE -.->|"rerender()"| REND
```

### Query path (`jobrag rag` / chat / web UI)

```mermaid
flowchart LR
    ASK["router.py<br/>exhaustive list/count/filter?"]
    JOBS[("~/.cache/jobrag/jobs.sqlite<br/>job_records · circulars")]
    CHROMA[("ChromaDB<br/>jobcirculars")]
    RAG["retriever.py<br/>E5 + BM25 → RRF"]
    ANS["answer.py / llm.py<br/>grounded answer"]

    IDX["retriever.index_document<br/>chunk → embed"] --> CHROMA
    IDX -->|"sync_document_jobs_db"| JOBS
    ASK -->|"structured"| JOBS
    ASK -->|"open-ended"| CHROMA
    CHROMA --> RAG --> ANS
    JOBS -->|"deterministic list / count / total"| ANS
```

The router is deliberately conservative: explicit count/total markers,
explicit exhaustive-list markers, or concrete numeric/date filters take the
SQLite path. A lone mention of `পদ` / `বয়স` / `deadline` stays on RAG.

### Data flow (`jobrag ocr`)

0. Optional front door: `crawler.Crawler` (`jobrag crawl`, or `watch --crawl`)
   walks the site's listing pages, resolves each listing's PDF URL via the
   detail endpoint, validates the bytes are a PDF, and atomically writes
   `documents/<name>.pdf`. State in `~/.cache/jobrag/crawl-state.json` skips
   known jobs (no detail/download request); it never touches `output/` or
   ChromaDB itself — the watcher picks the new PDFs up on its next scan.
1. `pipeline.process_pdf` SHA-256-fingerprints the source; if `meta.json`
   matches the fingerprint + config, it short-circuits (`--force` overrides).
2. `pdf.PdfSource` probes each page: ≥ `min_text_chars` (20) of embedded text
   → **direct extraction** (PyMuPDF `find_tables()` + text blocks, no OCR);
   otherwise → **OCR**.
3. Scanned pages are rasterised at the engine's DPI and processed in batches
   of 4 (`_BATCH_SIZE`) through one `OCREngine` instance; `engine.close()`
   runs in `finally` (kills the llama-server).
4. Both paths yield the same shape: `list[PageOCR]` of ordered `Block`s whose
   `html` is `<p>…</p>` or `<table>…</table>`.
5. `render.render_pages` / `render_text` turn blocks into `document.md` /
   `document.txt`; `pages.json` keeps raw blocks (labels, bboxes,
   confidence), `meta.json` keeps provenance.

`jobrag render` re-runs step 5 only, from stored `pages.json`.

Indexing (`jobrag retriever build-index`, or the watcher) chunks every output,
embeds it into ChromaDB, and syncs the same chunks into
`~/.cache/jobrag/jobs.sqlite` through `jobs_db.sync_document_jobs_db` in one
SQLite transaction per document. An unchanged document is still checked for a
missing/stale structured projection (`source_status` fingerprint + record
count) and backfilled without re-embedding. Deleting a PDF prunes its chunks
and its structured rows together.

## Module reference

| Module | Responsibility | Key details |
| --- | --- | --- |
| `config.py` | `OcrConfig` frozen dataclass, DPI defaults (surya 192 / tesseract 300), `DROP_LABELS = ("PageFooter", "PageHeader")`, `parse_page_range` (1-based `"1,3-5"` → 0-based) | `config.with_(**kw)` to derive |
| `pdf.py` | text-layer detection, page rasterising (PIL), PyMuPDF `find_tables()` for text-layer pages, `order_blocks` | no OCR imports here |
| `ocr/base.py` | `Block(label, reading_order, html, bbox, confidence)`, `PageOCR(page, width, height, blocks, engine, source)`, `OCREngine.run(images, page_indices)` ABC | `source` is `"ocr"` or `"text"` |
| `ocr/surya_engine.py` | default engine; `RecognitionPredictor(...)(images, full_page=True)`; `_tune_inference_env` re-divides llama-server KV slots + raises the full-page token cap (must run before first `import surya`); spawns local `llama-server` on first use; labels: Text / Table / SectionHeader / PageFooter / ListGroup | emits `<h3>`, `<b>`, `<a href>`, `<td rowspan>` HTML |
| `ocr/tesseract_engine.py` | fallback; 300 dpi → TSV → paragraph blocks grouped by par/line; `-l ben+eng --psm 6` | no table structure |
| `htmlfrag.py` | HTML fragment parser → `Paragraph` / `Table`; unwraps inline tags; `_expand_spans` resolves `rowspan`/`colspan` into a rectangular grid | see invariants below |
| `render.py` | `iter_segments()` — **the single source of truth** for what a document contains; blocks → `Segment(kind, text, page, label)` with `_carry_headers` + page-break `_stitch` applied; `render_pages` joins segments into markdown, `parse_record_fields` is the exact inverse of `render_table_records` | `records` vs `markdown` table styles; synthetic `Column N` labels are never rendered |
| `pages_io.py` | the `pages.json` schema in one place: `load_pages`, `load_pages_for_document` → `(pages, source_pdf, fingerprint)` | page dimensions live under `size`, **not** `width`/`height` |
| `chunking.py` | `iter_segments` → embeddable chunks; one `record` = one complete job posting; `MIN_PARAGRAPH_CHARS = 40` drops OCR fragments; public `classify_labels` / `first_int` / `to_ascii_digits` shared with `jobs_db`; `_extract_scalars` pulls `age_max`/`vacancies` into metadata | metadata is ChromaDB-safe scalars only; Bangla digits become ints in metadata, **never** in the text |
| `chunks_md.py` | `render_chunks_md` / `write_chunks_md`: one document's chunks → readable `output/<stem>/chunks.md` (records as field/value tables, paragraphs as quotes, deterministic ChromaDB ids); written by `index_document` even for unchanged documents | no OCR, embedding or DB read; atomic `.tmp` + replace; empty outputs still get a `chunks.md` |
| `embedding.py` | `intfloat/multilingual-e5-small` (384-dim); `embed(texts, role="passage"\|"query")` | **role prefixes are mandatory** — see invariant 12 |
| `bm25.py` | pure-Python `BM25Index` + `tokenize` (Bangla + Latin + URLs, matching-only) + `reciprocal_rank_fusion` | no second persisted index — built from ChromaDB rows per query; see invariant 16 |
| `vector_store.py` | ChromaDB `jobcirculars` collection; `upsert` + deterministic ids (`default_chunk_id`, shared with `chunks.md`) + `fingerprint` metadata → idempotent indexing; `load_chunks` (BM25 corpus); `document_status` / `delete_document` | `import chromadb` is *inside* `_ensure_client`; `delete_document` also prunes `jobs_db` rows via `delete_source` (failure warns, never blocks pruning) |
| `retriever.py` | `build_index` / `index_document` / `retrieve(mode=hybrid\|semantic\|bm25)` / `_fuse` / `build_where` / `format_results` | skip logic compares `meta.json` fingerprint *and* chunk count; `index_document` writes/refreshes `chunks.md` before the skip check, syncs `jobs_db` after adding chunks, and backfills missing/stale structured rows on unchanged docs; hybrid fuses E5 + BM25 via RRF; `post=` filters both sides client-side (ChromaDB has no substring operator) |
| `jobs_db.py` | SQLite structured projection at `~/.cache/jobrag/jobs.sqlite` (`JOBRAG_JOBS_DB` overrides): `job_records` (post, vacancies, age limit, qualification, salary range, grade, deadline, source/page, raw chunk text) + `circulars` (deadline/start/fee/age fallback); extraction helpers, `sync_jobs_db`/`sync_document_jobs_db`/`delete_source`/`source_status`, `query_jobs`/`JobQuery`/`StructuredResult`, `result_to_hits`, `format_structured_answer` | derived from the same record chunks via `parse_record_fields` + shared label families; `has_fields=1` marks complete rows (post + vacancies + qualification); circular narrative fallback fills missing age limits; deadline extraction handles Bangla/English numeric + month dates, OCR-corrupted labels, "পর্যন্ত"/period phrasing, and year slip repair; aggregates ignore `limit`; no OCR/embedding/network |
| `router.py` | deterministic Bangla+English query router: `route_query(query) -> RouteDecision(structured, query=JobQuery, aggregate)` | conservative triggers: explicit count/total, explicit exhaustive list, or concrete numeric/date filter; `কতটি পদ` / `how many posts` / vacancy phrasing sums vacancies while `রেকর্ড`/`jobs`/`records` counts rows; salary (টাকা/হাজার/লাখ/k), age, vacancy, deadline (before/after/date), post and qualification filters; fact questions stay RAG |
| `answer.py` | `SYSTEM_PROMPT` (context-only grounding), `build_context` / `build_messages` (history replays **its own** context), `extractive_answer`, `format_sources` | citation numbering lives in `hit_label` — see invariant 14 |
| `llm.py` | `.env` parser (no dependency), `resolve_config(backend=auto\|local\|api\|extractive)`, `LLMClient` streaming wrapper; local context window auto-detected from LM Studio `/api/v0/models` (or `JOBRAG_CONTEXT_TOKENS`) | `openai` imported lazily; LM Studio model auto-detected from `/v1/models` |
| `chat.py` | chat turn logic: per-turn route (`structured_lookup`/`structured_for`) → deterministic structured answer or retrieve → answer → sources, slash commands (`/mode` included), `Session.mode`; session filters merge into structured `JobQuery`; `history_context_hits` clips huge lists for history while `session.last_hits` keeps all | structured answers skip the LLM/retrieval; citations reuse `result_to_hits` + `answer.hit_label`; `auto` degrades to extractive instead of refusing to run — invariant 15 |
| `../app.py` | the Streamlit web UI (not part of the package): minimal chat, `st.chat_input` pinned at the bottom, five clickable suggested questions in the empty state, streamed answers, per-answer sources (citation label plus retrieved chunk text), retrieval-mode selector, background-job log tail | structured branch mirrors RAG sources/history using clipped history context; reuses `chat.record_turn`/`no_hits_message` so UI history and no-hit messages match the CLI; sidebar widgets re-sync after setting slash commands; `watcher_log_tail()` tails `~/Library/Logs/jobrag/watch.log`
| `pipeline.py` | orchestration, fingerprint cache, batching, artefact writing, `load_document`, `rerender` | |
| `crawler.py` | `Crawler` + `JobSite` adapters (`TeletalkSite`: `/api/v1/govt-jobs/list?page=N&limit=20`, `/public-details?id=`, PDFs under `/media/<advertisement_file>`; `download_url` fallback), `HttpFetcher` (stdlib urllib, retries/backoff), `CrawlWorker` (`--loop`), atomic validated downloads into `documents/`, SHA-256 dedupe (same PDF under many listings / manual files is stored once and linked in state), state in `~/.cache/jobrag/crawl-state.json` | skip known jobs without a detail request; 7-day recheck for PDF-less listings (`--refresh` overrides); dry-run writes nothing; polite `--delay` between requests; `--max-pages` / `--max-jobs` cap a run; site adapters register in `SITES`; `CrawlWorker` loops every `--interval` seconds and holds an `fcntl` lock on a `.lock` file beside the crawl state |
| `watch.py` | `Watcher`: optionally crawl first (`--crawl SITE`, throttled by `crawl_interval`, failures warn without aborting), poll PDFs, OCR new/changed files via `process_pdf`, prune deleted PDFs (`output/<stem>` + `delete_document`), then `build_index`; state in `~/.cache/jobrag/watch-state.json`; retry backoff; `fcntl` lock | change detection is size+mtime; no re-OCR/re-embed for unchanged files; deletions get a grace period (`--delete-grace`, persisted as `missing_since`) and are never pruned while the watched root is missing or another live PDF shares the stem; crawl downloads land in the first watched directory |
| `progress.py` | `progress_bar` / `progress_enabled` — one tqdm bar per run, log lines routed above it | off unless stderr is a TTY; `--no-progress` / `JOBRAG_NO_PROGRESS=1` |
| `cli.py` | argparse: `ocr` / `render` / `inspect` / `crawl` / `rag` / `retriever build-index` / `jobs stats\|sync\|query\|list` / `watch` | thin; RAG and watcher imports are lazy so `jobrag ocr` never pays for them; `jobrag rag` routes through `chat.structured_lookup` first; `jobs query` routes natural language or falls back to post substring |

## Invariants — do not break these

1. **Engines return layout blocks, not flat text.** Anything added (PaddleOCR,
   cloud API…) implements `OCREngine.run` and registers in `ocr/__init__.py`.
2. **Both extraction paths must produce the same block structure** so the
   renderer is engine-agnostic.
3. **`rowspan`/`colspan` must be expanded before anything else touches cells**
   (`_expand_spans`). Surya omits covered cells in continuation rows; naive
   left-to-right collection shifts every later column (a post name lands under
   "ক্র. নং").
4. **Ragged rows must be realigned, not right-padded** (`_align_row`). Surya
   also drops whole cells from a `<tr>` (usually empty leading ones), so
   padding at the end shifts every later value one column left — `পদের নাম`
   would get `০১ টি`. Short rows are re-aligned by scoring blank placements
   against per-column content signatures (serial / count / age / qualification
   / salary) learned from the table's complete rows; gaps > 4 fall back to
   right-padding. Ties prefer the leftmost blanks.
5. **`records` table style is the default and the RAG-relevant one.** Each row
   becomes `**label:** value` lines so a retrieved chunk is one complete job
   posting. A GFM table row with a 400-char qualification cell chunks badly.
   `--table-style markdown` exists for faithfulness, not for retrieval.
6. **Page furniture is dropped** (`PageFooter`/`PageHeader`) — scanned page
   numbers are retrieval noise. `--keep-page-numbers` opts out.
7. **Cross-page artifacts are re-joined:** a row split by a page break
   (single non-empty cell) is stitched back via `_stitch` — the fragment
   extends the *field* it was cut from (`**শিক্ষাগত যোগ্যতা:** … tail`), never
   a bare line dangling after the salary; if the field can't be located it
   falls back to the record end. A table repeated on the next page without
   `<tr><th>` inherits the previous headers (`_carry_headers`, only when
   directly adjacent — a paragraph resets it).
8. **Rendering must never require re-OCR** — everything render needs is in
   `pages.json`.
9. **Keep Bangla + English mixed text intact.** Never normalise away Latin
   words/URLs (`Standard Aptitude Test`, `www.taxeszonesylhet.gov.bd`); the
   circulars mix both and users search in both.
10. **Never report success with empty output.** Engines can degrade to empty
    pages *without raising* (surya: full-page truncation → layout parse
    failure → 0 blocks; hit on `NDR20261127.pdf`). `process_pdf` must raise
    `RuntimeError` when extraction yields no text and record a warning for
    every OCR page that produced 0 blocks. Surya's KV/token budgets are
    tuned in `SuryaEngine._tune_inference_env`, which must run before the
    first `import surya` (settings parse once, at import time).
11. **Chunking consumes `render.iter_segments()` — never re-implement the
    walk.** A second implementation of block ordering, `_carry_headers` or
    `_stitch` drifts from `document.md` and silently breaks invariants 6/7 for
    the index while the rendered output still looks right. If a chunk needs a
    new shape, add it to `iter_segments` so both consumers get it.
12. **E5 role prefixes are mandatory.** `embed(..., role="passage")` when
    building the index, `role="query"` when searching. Swapping them does not
    raise — it quietly wrecks ranking (measured: MRR 0.374 → 1.000 just from
    fixing model+prefixes, see `eval_retrieval.py`).
13. **Indexing must be idempotent and must never re-OCR.** Chunks carry the
    source PDF's `meta.json` fingerprint; `build_index` skips a document whose
    fingerprint *and* chunk count already match, and wipes stale rows before
    re-indexing a changed one. Even when skipped for embedding, the document's
    `chunks.md` is refreshed, so watcher runs create it for new outputs and
    backfill older ones.
14. **Citation numbers are defined in exactly one place.** `answer.hit_label`
    produces `[n] source p.page · post`, and `build_context`, `format_sources`
    and `extractive_answer` all number hits by the same `enumerate(hits, 1)`.
    Re-numbering in any one of them makes a model's `[2]` point at the wrong
    chunk. Alongside it: `build_messages` replays each history turn with **its
    own** stored context, so an old answer's `[1]` keeps meaning what it meant.
15. **The chat UI must always be able to answer something.** The UI's `auto`
    backend degrades to the extractive backend (with a warning naming the
    missing setting) rather than refusing to run, and a backend that dies
    *before* the first token falls back mid-turn. Explicit `local`/`api`
    choices still fail loudly — a chosen backend must not be silently
    swapped. The extractive path only ever repeats bytes already in the
    index, so recruitment numbers are never invented.
16. **BM25 reads ChromaDB, never a second persisted index.** The lexical
    corpus is rebuilt from `vector_store.load_chunks` on each query, so
    deleting/re-indexing a document updates semantic and BM25 together. The
    BM25 tokenizer is **matching-only**: it case-folds Latin and drops
    ZWJ/ZWNJ/URL punctuation for tokens, but the stored chunk text is never
    normalised (invariant 9). Fusion is Reciprocal Rank Fusion on ranks, never
    a direct comparison of BM25 scores with cosine distances; `--post` must
    filter both candidate lists before truncation. The default RRF weights
    are equal; rank fusion only needs each retriever's ordering.
    `--mode semantic` and `--mode bm25` keep the halves debuggable; E5
    role prefixes (invariant 12) still apply on the semantic side.

17. **Prompt building respects the model's context window.** The LLM config
    reads the window from LM Studio's `/api/v0/models` (or `JOBRAG_CONTEXT_TOKENS`
    ); `build_messages` keeps the current context first, clips old history
    turns' own contexts to the remaining budget, and never renumbers old
    citations. If the prompt still overflows, `chat.iter_answer` retries
    with a smaller budget and only then falls back to the extractive
    answerer. The retry prefers the context window named in the server's
    error (`llm.context_limit_from_error`) over a blind 0.6× guess, because a
    session created before LM Studio was reachable has no detected window at
    all. `chat.Session.top_k` defaults to 15: the eval set's worst-ranked
    relevant chunk sits at rank 12, so 5 would lose it, while 15 still fits
    a 4k context after `build_messages` clips. Raise it only together with
    the model's context length.

18. **Crawling only writes PDFs into `documents/`; the watcher stays the single
    PDF → OCR → index path.** The crawler must not write `output/` or ChromaDB
    directly, must write atomically (`.part` + `os.replace`) only after
    verifying a `%PDF-` header, and must keep its state in
    `~/.cache/jobrag/crawl-state.json` so known jobs need no detail/download
    requests. Identical PDF bytes are saved once (SHA-256 lookup against state
    entries and pre-existing files in `documents/`); additional listings point
    to the kept filename instead of creating duplicate files — Teletalk
    attaches one circular to many separate job listings under distinct
    `advertisement-*.pdf` names, which would otherwise multiply OCR and index
    chunks. A crawl failure is a warning in the watcher, never a reason to
    skip scanning existing files. New sites implement the `JobSite` adapter
    and register in `SITES`; they do not fork the Crawler.

19. **The structured DB is a projection of ChromaDB, not a second source of
    truth.** `jobs_db` rows are derived from the same record chunks (and the
    raw chunk text is stored for citations), `sync_document_jobs_db` replaces
    one source in one transaction, and `vector_store.delete_document` prunes
    its rows. Indexing must never re-OCR or re-embed just to populate it; an
    unchanged document with a missing/stale projection is backfilled from the
    in-memory chunks. A structured-DB failure is a warning, never a reason to
    fail the retrieval index. Tests isolate `JOBRAG_JOBS_DB` via
    `tests/conftest.py` so they never touch the real cache.

20. **Exhaustive questions must never be answered from a top-K window.** The
    router is the only entry point: explicit count/total, explicit
    exhaustive-list, or concrete numeric/date filters go to SQLite;
    open-ended/fact questions (e.g. “কম্পিউটার অপারেটর পদের বয়সসীমা কত?”,
    “What is the online application deadline?”) stay on hybrid RAG. Keep the
    router conservative — adding a broad trigger that hijacks fact questions
    is worse than leaving a rare list query on RAG. Structured answers are
    formatted deterministically (`format_structured_answer`), not by the LLM,
    so totals and list lengths cannot be truncated or invented.

21. **Aggregates and citations are exact.** `query_jobs` applies `JobQuery`
    filters to every complete row; an aggregate ignores a display `limit`,
    while a list result honours it. `result_to_hits` preserves the row order
    used by the answer, and `answer.hit_label` remains the single citation
    formatter — a structured `[n]` and a RAG `[n]` mean the same thing.

22. **Huge structured lists keep their sources even when history is clipped.**
    `chat.history_context_hits` may store only a prefix in the LLM history to
    respect the context window, but `session.last_hits` must retain every row
    for `/sources` and the Streamlit source panel. Clipping is positional, so
    the stored `[n]` labels still point at the same rows.

## Known issues / in progress

- None open. Both sample documents render with 0 misaligned fields, 0 stray
  `Column N` labels and 0 orphaned page-break lines (checked by the sanity
  scan in Testing below).
- Resolved: **structured extraction gaps on the real corpus.** Circulars
  often state one age rule in the narrative instead of an age column; the
  projection now falls back to a circular-level upper limit
  (`extract_circular_age_max`, keyword-windowed so experience years never
  match). Deadline extraction handles Bangla/English numeric and month dates,
  OCR-corrupted “শেষ তারিখ” labels (`বশষ তাশরখ`, `রশষ তাত্ত্বরখ`), “পর্যন্ত”
  and application-period phrasing, and repairs a deadline year that predates
  the start date. All 44 current circulars now parse a deadline.
- Resolved: **oversized page → silent empty output** (`NDR20261127.pdf`,
  1780×1622 pt — a full-page scan). Surya's default 8×12288-token slots left
  too few generation tokens after image+prompt, so the dense full-page output
  hit `finish_reason=length`, was rejected as truncated by design, and the
  block-mode fallback's layout call then failed to parse — degrading to 0
  blocks while the pipeline still printed "processed in 154s". Fixed via
  `_tune_inference_env` (4×32768 slots, `max_tokens=24576`; same total-class
  budget, 4 == `_BATCH_SIZE`) plus invariant 10's detection. Re-verify with
  `jobrag ocr documents/NDR20261127.pdf --force`.
- Resolved: **legacy-font text layer** (`NACTAR_final.pdf`). PDFs exported
  with Helvetica/WinAnsi and ``ToUnicode=null`` cause every Bangla glyph to
  extract as Latin garbage (`cfrr q(:` → `ক্রঃ নং`). Added
  ``_text_layer_usable`` in `pdf.py` which requires a minimum share of Bangla
  letters (5%); pages failing this check are routed to OCR. Verified that
  NACTAR now takes the OCR path and produces correct output.
- Verified NOT to be a bug source: `surya --block_mode` produces the same
  ragged `<tr>`s as full-page mode — the raggedness originates in Surya, and
  is repaired in `htmlfrag._align_row`, not in the engine.
- Resolved: **stray `Column N` labels.** `htmlfrag` fabricates `Column 1..n`
  for tables that genuinely have no `<th>` row; `render_table_records` now
  emits those rows as bare values instead of inventing field names (carried
  headers are unaffected, because `_carry_headers` clears `positional_headers`).
- Resolved: **broken `.venv`** — `torch`, `scipy` and `scikit-learn` had been
  installed as CPython-3.14 wheels into a 3.12 venv (`_C.cpython-314-darwin.so`),
  plus a corrupted `regex` build, so `sentence_transformers` could not import at
  all. Fixed with `uv pip install --force-reinstall --python .venv/bin/python …`.
  Symptom to recognise: `ImportError: cannot import name '_regex'` or
  `Failed to load PyTorch C extensions` on import, not a code bug.

## Testing

- `tests/test_units.py` — pure logic: page-range parsing, HTML fragment
  parsing, span expansion, records/markdown rendering, header carry-over,
  Tesseract TSV grouping (monkeypatched `shutil.which`), surya env tuning,
  chunking (one chunk per posting, provenance, paragraph-length filter,
  `size` schema regression, `age_max`/`vacancies` extraction), embedding role
  prefixes, vector-store metadata shape, `retriever.index_document`
  skip/replace logic, hybrid fusion / BM25-only mode / mode validation,
  `build_where`/`--post` filtering, `.env` parsing and
  `resolve_config` for every backend, answer context/citation numbering,
  the extractive answerer, `chat.run_turn` + slash commands, and `LLMClient`
  streaming/error-mapping (SDK faked, no network, no ChromaDB, no model
  weights, no subprocesses; must stay fast (<0.5 s)).
- `tests/test_web_ui.py` — the Streamlit web UI (`app.py`): the output sink,
  backend configuration, slash-command results, source labels, the watcher
  log tail, plus
  `AppTest` flows for streaming, multi-turn history replay, no-hit turns,
  sidebar/slash-command sync, unusable-backend handling, and a structured
  list answer with SQLite-backed sources (skipped when streamlit is not
  installed; retrieval and the LLM are faked).
- `tests/test_jobs_db.py` — structured extraction + SQLite projection:
  age/deadline/fee/date parsing (including OCR-corrupted labels and year
  repair), record field extraction, sync/aggregate/filter/order/limit
  behaviour, one-source replacement + deletion, status/backfill signals,
  incomplete-row handling, `result_to_hits`, and deterministic answer
  formatting.
- `tests/test_router.py` — routing matrix: fact/conceptual questions stay on
  RAG; exhaustive list/count/sum-vacancy shapes, qualification/salary/age/
  vacancy/deadline/post filters, Bangla+English post extraction, and
  combined filters.
- `tests/test_structured_integration.py` — the seams: `index_document`
  sync/backfill/stale-replacement/failure tolerance, `delete_document`
  structured pruning, chat structured-vs-RAG routing and session filter
  merge, history-context clipping with full `last_hits`, `jobrag jobs
  stats|sync|query|list`, and `jobrag rag` structured routing/filters (no
  ChromaDB, model, network or OCR).
- The LM Studio path is **not** covered by unit tests (it needs a socket).
  Verified manually by running a throwaway `HTTPServer` that speaks the
  OpenAI protocol and asserting all three auth outcomes: token accepted →
  model auto-detected + tokens streamed, no token → "needs an auth token",
  wrong token → "rejected the auth token". Re-run that check after touching
  `llm.py`.
- `tests/test_bm25.py` — pure BM25 + fusion logic: Bangla/Latin/URL
  tokenisation (case-folding, ZWJ removal, matching-only), IDF ranking, empty
  query/index safety, `post` filter before truncation, RRF ordering, weights,
  and deterministic ties (no ChromaDB, no weights, milliseconds).
- `tests/test_progress.py` — progress bar enable/disable rules, bar rendering
  to a stream, and the `_page_ticks` hook (tqdm swapped in-process; no OCR).
- `tests/test_pipeline.py` — failure detection: all-empty extraction raises
  and writes nothing; a partially empty page becomes a warning (pymupdf-built
  PDFs + a fake engine, no OCR).
- `tests/test_watch.py` — the background watcher: new / changed / missing-output
  detection, deleted-PDF pruning (grace period, immediate `--once`, missing
  root safety, returning files, retry after a failed index delete, duplicate
  stems), state persistence, settle debounce, retry backoff, forced
  reprocessing after a settings change, lock refusal, recursive scans, and
  crawl integration (downloads processed, interval throttling, offline crawl
  warning) (pipeline, crawler and indexer faked; no OCR, no network, no
  embeddings).
- `tests/test_crawler.py` — the crawler with a faked HTTP transport:
  pagination/count/max-pages/max-jobs, detail resolution
  (`advertisement_file` and `download_url` fallback), media URL + filename,
  state-based skip of known jobs, content-hash dedupe (same bytes under two
  listings, and against a pre-existing manual PDF), PDF-less throttle +
  `--refresh`, deleted/corrupt local PDF replacement, non-PDF rejection +
  retry, detail/listing failure isolation, dry-run, politeness delay, corrupt
  state, and `HttpFetcher` retry/backoff rules (no network, milliseconds).
- When fixing a rendering bug, **add a synthetic-block test first** (build
  `Block`/`PageOCR` by hand), then verify against the real artefacts with
  `jobrag render output/*`.
- Real-data sanity check pattern: parse `document.md` records and assert field
  shapes (`বয়সসীমা` ≈ `^\d{2} ব…`, `পদের সংখ্যা` ≈ `^\d{2} টি`,
  `বেতন স্কেল` contains a salary figure, no stray `Column N` labels).
- **Retrieval quality is measured, not assumed**: `python eval_retrieval.py`
  ranks the real corpus against 8 hand-labelled queries and reports MRR /
  hit@1 per mode (`semantic`, `bm25`, `hybrid`). Re-run it after *any*
  change to chunking, the embedding model, the BM25 weighting, or the role
  prefixes — unit tests cannot catch a ranking regression.
  Current: `multilingual-e5-small` semantic MRR 1.000 (8/8),
  bm25 0.817 (6/8), hybrid 0.885 (7/8); the paraphrase-mlm baseline is
  0.374 (2/8) semantic / 0.817 (6/8) bm25 / 0.784 (6/8) hybrid.
- Full RAG pipeline (Stage 2): `jobrag ocr documents/ --force` →
  `jobrag retriever build-index` → `jobrag rag "query"`.  Verified against
  all 4 output directories (NACTAR, NDR, 2× advertisement circulars).
  Retrieval returns correct field shapes and no stray `Column N` labels.
- Structured layer (real corpus): the 44-document ChromaDB corpus projects to
  390 record chunks, 271 complete job rows across 40 sources, 2,893 listed
  vacancies and 44 parsed deadlines. Sample routed queries: “সব পদ তালিকা
  দাও” (271 rows), “how many vacancies are there?” (2,893), “মোট কতটি পদ
  আছে?” (2,893), “কতটি জব রেকর্ড আছে?” (271), salary ≥ 50,000 (9 rows),
  deadline ≤ 2026-12-31 (171 rows), “সহকারী শিক্ষক পদে কতটি শূন্যপদ আছে?”
  (57). Fact questions and `"What is the online application deadline?"`
  remain on RAG. Re-run this check after changing extraction or routing:
  load `vector_store.load_chunks()`, sync to a temporary
  `JOBRAG_JOBS_DB`, and compare `query_jobs`/`db_stats` output.
- Known pre-existing failure unrelated to this layer:
  `tests/test_web_ui.py::test_empty_state_and_chat_input_render` expects a
  “Background job” expander that is commented out in `app.py` at HEAD. The
  rest of the suite is green.
- Answer layer (Stage 3): the Streamlit web UI (AppTest smoke run plus the
  `tests/test_web_ui.py` glue tests) verified with structured filters
  (`--source`/`--post`/`--max-age` returning the right subsets, including
  the empty case), the extractive fallback, and the mock-server LM Studio
  path.  Retrieval itself still never touches the network — only answer
  generation can, and only when `OPENAI_API_KEY` is set.

## Environment notes

- `.venv` (Python 3.12, uv); package installed editable; entry point `jobrag`.
- System deps: `brew install tesseract tesseract-lang poppler` (tesseract is
  optional — only for the fallback engine).
- Surya weights are cached in `~/.cache/huggingface` (~2 GB, downloaded on
  first run); the `llama-server` it spawns is force-killed on exit.
- Background watcher: `jobrag watch documents/` (state in
  `~/.cache/jobrag/watch-state.json`). On macOS
  `scripts/install-watch-agent.sh` installs the `com.jobrag.watch`
  LaunchAgent running `jobrag watch documents --crawl teletalk` (starts at
  login, restarts on crash); logs go to `~/Library/Logs/jobrag/watch.log`.
  `--split` installs two parallel LaunchAgents instead: `com.jobrag.watch`
  runs `jobrag watch documents` (no crawl; log in `watch.log`) and
  `com.jobrag.crawl` runs `jobrag crawl --loop --interval N` (default 900;
  `RunAtLoad`, `KeepAlive`; log in `crawl.log`), so downloading never blocks
  OCR/indexing. Installing either mode removes the other mode's crawler. The
  script's flags are `--start`, `--stop`, `--restart`, `--status`, `--logs
  [watch|crawl]`, `--uninstall` (all handle both jobs in split mode).
- Crawler: `jobrag crawl` (Alljobs by Teletalk public API; state in
  `~/.cache/jobrag/crawl-state.json`, override with `JOBRAG_CRAWL_STATE`).
  The API caps `limit` at 20 per page; a full listing currently takes ~21
  list requests and one detail request per unseen job, with a 0.5 s pause
  between requests. Downloads keep the site's `advertisement-<timestamp>.pdf`
  names, matching the pre-existing files in `documents/`.
- Chat backends read `.env` in the working directory (copy `.env.example`);
  shell variables override it. LM Studio's server listens on
  `http://localhost:1234/v1` and needs `LM_API_TOKEN` (≥ 0.3.29). Chat
  history lives in the web app's `st.session_state` (per browser session).
  For LM Studio the local model's context window is auto-detected from
  `/api/v0/models`; set `JOBRAG_CONTEXT_TOKENS` to pin it elsewhere.
- Structured DB: `~/.cache/jobrag/jobs.sqlite` (override with
  `JOBRAG_JOBS_DB`). It is backfilled automatically by the next
  `jobrag retriever build-index` or watcher pass; `jobrag jobs sync` rebuilds
  it from ChromaDB without re-embedding. `jobrag jobs stats` is the quickest
  health check (`records` vs `complete`).
- Git repository: leave changes uncommitted unless the user asks for a
  commit.
