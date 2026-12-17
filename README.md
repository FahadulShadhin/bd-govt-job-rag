# job-circular-rag

Ask questions over Bangladesh government job circulars (Bangla + English),
fully on-device. Most circulars are image-only scans, so the pipeline starts
with OCR, keeps the table structure (one row = one job post), chunks each
posting, indexes it, and answers with citations back to the source PDF and page.

```
PDF ──► OCR / text layer ──► document.md ──► chunks ──► ChromaDB (E5 + BM25)
                                                            │
                    Streamlit chat UI ◄── hybrid retrieval ◄┘
```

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
below.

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
```

- Embeddings: `intfloat/multilingual-e5-small` (384-dim), with mandatory
  `query:` / `passage:` role prefixes.
- Hybrid mode fuses E5 and Okapi BM25 rankings with Reciprocal Rank Fusion.
- Filters: `--source` (PDF stem), `--post` (post name substring),
  `--max-age` (age limit ≤ N).
- Retrieval quality is measured on a hand-labelled set:
  `python eval_retrieval.py` (currently semantic MRR 1.000, bm25 0.817,
  hybrid 0.885).

### 4. Chat UI

```bash
uv pip install -e ".[web]"
streamlit run app.py
```

The sidebar picks the backend, retrieval mode, chunk count and filters. Slash
commands work in the input: `/help`, `/k N`, `/mode hybrid|semantic|bm25`,
`/source STEM`, `/post TEXT`, `/max-age N`, `/filter off`, `/sources`, `/model`,
`/clear`.

Answer backends (`.env` in the working directory; see `.env.example`):

| Backend | When | Notes |
| --- | --- | --- |
| `api` | `OPENAI_API_KEY` set | any OpenAI-compatible endpoint |
| `local` | LM Studio running | needs `LM_API_TOKEN` |
| `extractive` | neither | quotes the index verbatim — no model, cannot invent numbers |

`auto` (default) tries them in that order and falls back to extractive with a
warning, so the UI always answers something.

### 5. Keep everything current (background job)

`jobrag watch` polls a folder, OCRs new/changed PDFs, prunes deleted ones and
refreshes the index. Add `--crawl teletalk` to also download new circulars from
the job site before each scan (every `--crawl-interval` seconds in the daemon,
default 900; `--once` always crawls). Unchanged files cost one `stat()` per
scan. State lives in `~/.cache/jobrag/watch-state.json` (crawl state in
`~/.cache/jobrag/crawl-state.json`); a lock stops two watchers from overlapping.

**As a command** (foreground, `Ctrl-C` to stop):

```bash
jobrag watch documents/                  # poll forever
jobrag watch documents/ --crawl teletalk  # poll + crawl the job site every 15 min
jobrag watch documents/ --once           # single pass, for cron / launchd / CI
jobrag watch documents/ --once --crawl teletalk  # crawl + OCR + reindex once
jobrag watch documents/ -r --interval 60  # nested folders, slower polling
jobrag watch documents/ --delete-grace 0  # prune deletions immediately
```

**As a script** (macOS LaunchAgent — runs in the background, starts at login,
restarts on crash, no terminal needed):

```bash
scripts/install-watch-agent.sh            # install + start now
scripts/install-watch-agent.sh --status   # running or stopped
scripts/install-watch-agent.sh --logs     # follow the log (tail -f)
scripts/install-watch-agent.sh --stop     # stop for now (returns at login)
scripts/install-watch-agent.sh --start    # start again
scripts/install-watch-agent.sh --restart  # stop + start
scripts/install-watch-agent.sh --uninstall  # stop + remove for good
```

The agent runs `.venv/bin/jobrag watch documents --crawl teletalk` from the repo root and logs
to `~/Library/Logs/jobrag/watch.log` (also `tail -f`-able directly; the chat
UI's "Background job" expander tails it too). Install the package first
(`uv pip install -e .`) so the script can find the `jobrag` entry point.

## Layout

`app.py` (Streamlit UI) is at the repository root; the package lives in
`src/jobrag/`:

- `cli.py` — `jobrag ocr / render / inspect / crawl / rag / retriever / watch`
- `crawler.py` — download new circular PDFs from job sites into `documents/`
- `pipeline.py`, `pdf.py`, `ocr/` — extraction (Surya default, Tesseract fallback)
- `htmlfrag.py`, `render.py` — HTML fragments → tables/paragraphs → markdown
- `chunking.py`, `embedding.py`, `bm25.py`, `vector_store.py`, `retriever.py` — retrieval
- `answer.py`, `llm.py`, `chat.py` — the answer layer
- `watch.py`, `progress.py` — background processing, periodic crawl + progress output

Contributor notes and invariants live in `AGENTS.md`.

## Tests

```bash
uv pip install pytest
python -m pytest tests/ -q
```
