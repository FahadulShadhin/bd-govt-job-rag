# job-circular-rag

Ask questions over Bangladesh government job circulars (Bangla + English),
fully on-device. Most circulars are image-only scans, so the pipeline starts
with OCR, keeps the table structure (one row = one job post), chunks each
posting, indexes it, and answers with citations back to the source PDF and page.

Indexing also maintains a small **structured SQLite job database**. Exhaustive
questions — “list all posts”, “how many vacancies”, “salary above 50,000” —
are answered deterministically from that database; open-ended fact questions
(“কম্পিউটার অপারেটর পদের বয়সসীমা কত?”) still use hybrid retrieval and the LLM.

## Architecture

![High-level architecture: crawler and OCR/RAG indexing run as two separate background jobs, then online question → hybrid retrieval → LLM → chat](docs/jobrag-diagram.jpg)

### Overview

The diagram shows two independent background jobs feeding the index, followed
by request-driven online answering.

1. **Background job 1 — Crawler (async).** `jobrag crawl` automates collecting
   circular PDFs from Alljobs by Teletalk's public JSON API:
   - reads listing pages newest-first (20 jobs per page);
   - skips jobs already recorded in `~/.cache/jobrag/crawl-state.json` without a
     detail request;
   - resolves each new job's PDF via the detail endpoint;
   - verifies the response starts with `%PDF-`, writes it atomically via
     `.part` + rename into `documents/`, and stores identical PDFs only once
     using SHA-256 dedupe;
   - pauses 0.5 s between requests, retries transient HTTP errors, and
     remembers PDF-less listings for 7 days before rechecking.

   `jobrag crawl --loop --interval 900` runs this pass immediately and then
   every 15 minutes as a separate process.

2. **Background job 2 — OCR + RAG indexing (async, runs in parallel with the
   crawler).** A watcher polls for new PDFs, OCRs them with **Surya**
   (Tesseract fallback), reconstructs the job-post tables, chunks one complete
   posting per retrieval unit, embeds chunks with **multilingual-e5-small**
   (384-dim), and stores vectors plus metadata in **ChromaDB**. The handoff
   from crawler to watcher is asynchronous through downloaded PDFs; within the
   job, OCR → chunking → embedding → indexing runs sequentially.

3. **Online — question answering (request-driven, not a background job).** A
   deterministic router first checks for exhaustive list/count/filter shapes.
   Those are answered from the **SQLite job database** with exact totals and
   citations. Everything else is embedded with the same E5 model, fused with
   **BM25** rankings via reciprocal rank fusion, and the top evidence is
   passed to **gpt-oss-20b** via LM Studio (or a cloud model such as
   `gpt-4o-mini`, with an extractive fallback). Answers stream with numbered
   source citations.

In combined mode (`jobrag watch documents/ --crawl teletalk`), crawling runs
synchronously inside the watcher tick, so downloads can block OCR/indexing; the
split setup above avoids that.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[web]"        # package + Streamlit UI

# optional OCR fallback engine
brew install tesseract tesseract-lang poppler
```

The first Surya run downloads ~2 GB of model weights into the HuggingFace
cache; later runs reuse them.

## Usage

### 1. Fetch circulars (automated crawl)

```bash
jobrag crawl                             # newest-first from alljobs.teletalk.com.bd
jobrag crawl --dry-run                   # show what would be downloaded
jobrag crawl --max-pages 1               # only the newest 20 listings
jobrag crawl --max-jobs 5                # only the 5 newest listings
jobrag crawl --refresh                   # re-resolve every listing
jobrag crawl --loop --interval 900       # background worker: repeat every 15 min
```

`jobrag crawl` discovers government-job listings on Alljobs by Teletalk's
public API, resolves each listing's circular PDF, verifies it really is a PDF,
and writes it atomically into `documents/` under the site's
`advertisement-<id>.pdf` filename. Identical PDFs attached to many listings
under different names are saved once and linked by content hash (so OCR and
the index never see duplicate copies). Already-downloaded listings are skipped
without a detail request (`~/.cache/jobrag/crawl-state.json`); a listing with
no PDF is re-checked after 7 days. Requests pause 0.5 s by default
(`--delay`). Crawled PDFs then flow through the normal OCR / indexing steps
below. `--loop --interval N` keeps the crawler running as its own background
worker (crawl immediately, then every N seconds until interrupted; a lock
prevents two crawl workers from sharing the same state file) and pairs with
`jobrag watch documents/` in a second process.

### 2. Extract text

```bash
jobrag inspect documents/foo.pdf          # what will happen (text layer vs scan)
jobrag ocr documents/foo.pdf             # one file
jobrag ocr documents/ -r                 # whole directory, recursive

jobrag ocr documents/ -r --engine tesseract   # faster fallback, no table structure
jobrag ocr documents/ -r --force              # ignore the output cache
jobrag render output/foo                     # rebuild .md/.txt from pages.json (no OCR)
```

Each PDF produces `output/<stem>/`:

| File | Contents |
| --- | --- |
| `document.md` | Reading-order markdown: headings, paragraphs, job records |
| `document.txt` | Same content as plain text |
| `pages.json` | Per-page blocks with labels, bboxes, confidence |
| `meta.json` | Provenance: source path, SHA-256, engine, DPI, warnings |
| `chunks.md` | Human-readable chunk export: each job record as a field/value table, paragraphs as quotes, with page, metadata and ChromaDB chunk id |

`chunks.md` is written automatically by the indexer — the watcher refreshes it
for every new output, and `jobrag retriever build-index` also backfills outputs
that predate it without re-embedding unchanged documents.

Re-running an unchanged PDF is a no-op (fingerprint cache); `--force` redoes it.
Table rows are rendered as labelled records (`**পদ সংখ্যা:** ০১ (এক)টি`) by
default, so a retrieved chunk is one complete job posting;
`--table-style markdown` keeps GFM tables instead.

### 3. Build the index and retrieve

```bash
jobrag retriever build-index             # idempotent: unchanged docs are skipped
jobrag rag "সহকারী শিক্ষক"               # hybrid search (default)
jobrag rag "Assistant Teacher" -k 10     # cross-lingual query, more results
jobrag rag "প্রশিক্ষক" --source NDR20261127 --max-age 35 --post কম্পিউটার
jobrag rag "www.taxeszonesylhet.gov.bd" --mode bm25   # keyword-only debug
jobrag rag "Assistant Teacher" --mode semantic        # embeddings-only debug
jobrag rag "সব পদ তালিকা দাও"            # exhaustive list from SQLite
jobrag rag "how many vacancies are there?"  # exact total, not top-K
```

- Embeddings: `intfloat/multilingual-e5-small` (384-dim), with mandatory
  `query:` / `passage:` role prefixes.
- Hybrid mode fuses E5 and Okapi BM25 rankings with Reciprocal Rank Fusion.
- Filters: `--source` (PDF stem), `--post` (post name substring),
  `--max-age` (age limit ≤ N). The same filters narrow structured queries.
- Retrieval quality is measured on a hand-labelled set:
  `python eval_retrieval.py` (currently semantic MRR 1.000, bm25 0.817,
  hybrid 0.885).

Indexing derives `~/.cache/jobrag/jobs.sqlite` from the same ChromaDB chunks
(`JOBRAG_JOBS_DB` overrides the path). `jobrag watch` and
`jobrag retriever build-index` keep it in sync automatically; an existing
index is backfilled on the next run without re-embedding or re-OCR. To inspect
or rebuild it directly:

```bash
jobrag jobs stats                         # records / complete rows / circulars
jobrag jobs sync                          # rebuild from ChromaDB
jobrag jobs list --post কম্পিউটার --min-salary 24000
jobrag jobs query "how many vacancies are there?"
jobrag jobs list --qualification স্নাতক --limit 20 --json
```

Exhaustive questions use deterministic formatting (no model), so a count or a
list cannot be shortened by a context window. Fact questions such as
“কম্পিউটার অপারেটর পদের বয়সসীমা কত?” stay on hybrid RAG.

### 4. Chat UI

```bash
uv pip install -e ".[web]"
streamlit run app.py
```

The sidebar picks the backend, retrieval mode, chunk count and filters. Slash
commands work in the input: `/help`, `/k N`, `/mode hybrid|semantic|bm25`,
`/source STEM`, `/post TEXT`, `/max-age N`, `/filter off`, `/sources`, `/model`,
`/clear`. Exhaustive list/count/filter questions use the structured database
(and honour the same source/post/max-age filters); suggested fact questions
keep using hybrid RAG.

Answer backends (`.env` in the working directory; see `.env.example`):

| Backend | When | Notes |
| --- | --- | --- |
| `api` | `OPENAI_API_KEY` set | any OpenAI-compatible endpoint |
| `local` | LM Studio running | needs `LM_API_TOKEN` |
| `extractive` | neither | quotes the index verbatim — no model, cannot invent numbers |

`auto` (default) tries them in that order and falls back to extractive with a
warning, so the UI always answers something.

### 5. Keep everything current (background jobs)

`jobrag watch` polls a folder, OCRs new/changed PDFs, prunes deleted ones and
refreshes the index. Add `--crawl teletalk` to also download new circulars from
the job site before each scan (every `--crawl-interval` seconds in the daemon,
default 900; `--once` always crawls). Unchanged files cost one `stat()` per
scan. State lives in `~/.cache/jobrag/watch-state.json` (crawl state in
`~/.cache/jobrag/crawl-state.json`); a lock stops two watchers from overlapping.

**Split crawling and OCR/indexing** so a slow crawl never blocks OCR (each
launchd job is independent; use only one crawler at a time):

```bash
# terminal 1 — crawler worker: download new PDFs every 15 min
jobrag crawl --loop --interval 900

# terminal 2 — watcher worker: OCR + render + index new PDFs continuously
jobrag watch documents/
```

**As a command** (foreground, `Ctrl-C` to stop):

```bash
jobrag watch documents/                  # poll forever
jobrag watch documents/ --crawl teletalk  # poll + crawl the job site every 15 min
jobrag watch documents/ --once           # single pass, for cron / launchd / CI
jobrag watch documents/ --once --crawl teletalk  # crawl + OCR + reindex once
jobrag watch documents/ -r --interval 60  # nested folders, slower polling
jobrag watch documents/ --delete-grace 0  # prune deletions immediately
```

**As a script** (macOS LaunchAgents — run in the background, start at login,
no terminal needed):

```bash
scripts/install-watch-agent.sh            # combined: watch --crawl teletalk
scripts/install-watch-agent.sh --split    # split: crawler + watcher in parallel
scripts/install-watch-agent.sh --split --crawl-interval 900  # crawl every 15 min
scripts/install-watch-agent.sh --status   # running or stopped (both jobs)
scripts/install-watch-agent.sh --logs [watch|crawl]  # follow log(s) (tail -f)
scripts/install-watch-agent.sh --stop     # stop now (returns at login)
scripts/install-watch-agent.sh --start    # start again
scripts/install-watch-agent.sh --restart  # stop + start
scripts/install-watch-agent.sh --uninstall  # stop + remove for good
```

In `--split` mode `com.jobrag.crawl` runs
`.venv/bin/jobrag crawl --loop --interval N` (900 by default, restarting on
crash and logging to `~/Library/Logs/jobrag/crawl.log`) and
`com.jobrag.watch` runs `.venv/bin/jobrag watch documents` continuously
without crawling (logging to `~/Library/Logs/jobrag/watch.log`, which the
chat UI's "Background job" expander tails too). Both run from the repo root
and write into `documents/`; installing one mode replaces the other. Install
the package first (`uv pip install -e .`) so the scripts can find the
`jobrag` entry point.

## Layout

`app.py` (Streamlit UI) is at the repository root; the package lives in
`src/jobrag/`:

- `cli.py` — `jobrag ocr / render / inspect / crawl / rag / retriever / jobs / watch`
- `crawler.py` — download new circular PDFs from job sites into `documents/`
- `pipeline.py`, `pdf.py`, `ocr/` — extraction (Surya default, Tesseract fallback)
- `htmlfrag.py`, `render.py` — HTML fragments → tables/paragraphs → markdown
- `chunking.py`, `chunks_md.py`, `embedding.py`, `bm25.py`, `vector_store.py`, `retriever.py` — retrieval
- `jobs_db.py`, `router.py` — structured job records + deterministic query routing
- `answer.py`, `llm.py`, `chat.py` — the answer layer
- `watch.py`, `progress.py` — background processing, periodic crawl + progress output

Contributor notes and invariants live in `AGENTS.md`.

## Tests

```bash
uv pip install pytest
python -m pytest tests/ -q
```
