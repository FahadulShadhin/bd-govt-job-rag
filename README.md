# job-circular-rag

Extract Bangla + English text from Bangladesh government job circular PDFs, as
the first stage of a RAG pipeline over government job advertisements.

Most circulars are **scanned images** with no text layer, so this is an OCR
problem before it is a retrieval problem.

## Status

Stage 1 — OCR / text extraction (done):

- [x] PDF → text (OCR for scanned pages, embedded text layer when present)
- [x] Mixed Bangla + English recognition
- [x] Table structure preserved (not flattened into scrambled lines)
- [x] Markdown + plain text + structured JSON output

Stage 2 — RAG (done):

- [x] Chunking (one chunk per job posting, built on the same renderer as `document.md`)
- [x] On-device embeddings (multilingual E5, 384-dim)
- [x] On-device vector store (ChromaDB)
- [x] Hybrid retrieval — E5 embeddings + BM25 exact-term search, fused with RRF
- [x] Retrieval CLI + idempotent index build
- [x] Retrieval quality evaluated on a hand-labelled query set
- [x] Structured filters (`--source`, `--post`, `--max-age`)

Stage 3 — answers (done):

- [x] Web chat UI (Streamlit) with slash commands and history
- [x] Backends: LM Studio (local) / any OpenAI-compatible API / extractive fallback
- [x] Citations back to `source_pdf` + page on every answer
- [x] Answers grounded by construction (context-only prompt; the fallback quotes bytes that are already in the index)

## Setup

```bash
# system OCR fallback (optional, Surya is the default engine)
brew install tesseract tesseract-lang

# python env + package
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e .
# optional: the Streamlit web UI (chat)
uv pip install -e ".[web]"
```

The first Surya run downloads its model weights (~2 GB) into the HuggingFace
cache and starts a local `llama-server`; later runs reuse the cached weights.

## Usage

```bash
# what will happen to a file (text layer vs scanned)
jobrag inspect documents/advertisement-1796182110115.pdf

# OCR one file, or a whole directory
jobrag ocr documents/advertisement-1796182110115.pdf
jobrag ocr documents/ --recursive

# useful flags
jobrag ocr documents/ -r --engine surya --pages 1-3 --table-style records
jobrag ocr documents/ -r --engine tesseract        # fallback engine
jobrag ocr documents/ -r --force                   # ignore the output cache
jobrag ocr documents/ -r --no-progress             # no progress bar (or JOBRAG_NO_PROGRESS=1)

# re-render markdown from stored pages.json, without paying for OCR again
jobrag render output/advertisement-1796182110115
jobrag render output/* --table-style markdown
```

### Output

Each PDF produces `output/<pdf-stem>/`:

| File          | Contents                                                          |
| ------------- | ----------------------------------------------------------------- |
| `document.md` | Reading-order markdown — headings, paragraphs, job records. Main RAG input. |
| `document.txt`| Same content as plain text, no markup.                            |
| `pages.json`  | Per-page blocks with labels, bounding boxes and confidence.        |
| `meta.json`   | Provenance: source path, SHA-256, engine, DPI, page counts.        |

Re-running against an unchanged source file is a no-op (fingerprint cache);
use `--force` to redo it.

### If extraction fails

`no text extracted …` means the engine came back with empty pages — rare,
seen once on a 3×A4 scan where Surya's output was truncated. Re-run with
`--force`, or fall back to `--engine tesseract`. Partial failures don't stop
the run: they surface as `! page(s) N: no content extracted` warnings and in
`meta.json` → `warnings`. Surya's KV-cache and token budgets are tuned
automatically so oversized pages fit; the `SURYA_INFERENCE_*` /
`SURYA_MAX_TOKENS_*` env vars override those defaults if ever needed.

## Engines

| Engine      | Bangla quality | Tables            | Speed (192–300 dpi) | Needs                       |
| ----------- | -------------- | ----------------- | ------------------- | --------------------------- |
| `surya`     | High           | Yes, as HTML with `rowspan` | ~25 s/page, batched | model download on first run |
| `tesseract` | Good           | No (paragraphs)   | ~1.5 s/page         | `brew install tesseract tesseract-lang` |

Surya is the default: on the sample circulars it reproduced salary scales and
qualification clauses exactly where Tesseract misread digits, and it returns
real table structure instead of interleaving the columns.

Tesseract's `--lang` is configurable (`ben+eng` by default):
`script/Bengali` recognises Bangla glyphs slightly better but drops some Latin
words, which matters because these circulars mix in URLs and English terms
(`Standard Aptitude Test`, `Online`).

### Why `records` instead of markdown tables

A job circular is a wide table — serial number, institution, post, vacancies,
age, qualifications, pay scale — where one cell holds a 400-character
qualification paragraph. Rendered as a GFM table, a row becomes one enormous
line that chunks badly and separates a post's name from its pay scale.

`--table-style records` renders each row as a labelled record:

```markdown
**ক্রঃ নং:** (১)
**পদের নাম, গ্রেড ও বেতনস্কেল:** কম্পিউটার অপারেটর গ্রেড-১৩ বেতনস্কেল: টা: ২৪,০০০-৫৮,০০০/-
**পদ সংখ্যা:** ০১ (এক)টি
**শিক্ষাগত যোগ্যতা ও অভিজ্ঞতা:** (ক) কোনো স্বীকৃত বিশ্ববিদ্যালয় হইতে বিজ্ঞান বিভাগে স্নাতক (সম্মান)...
```

Every field keeps its label, so a retrieved chunk is a complete job posting.
`--table-style markdown` is available when a faithful table is preferred.

Long tables break across page boundaries, leaving a row with a single
surviving cell. Those fragments are stitched back onto the record they belong
to rather than emitted as a bogus blank record.

Page-number and margin-mark blocks (`PageFooter`, `PageHeader`) are dropped by
default; `--keep-page-numbers` disables that.

## RAG Pipeline (Stage 2)

After OCR extraction, the pipeline chunks, embeds and indexes the documents for
on-device retrieval, then answers questions over them. **Retrieval never
leaves the machine**; answers stay local too unless you put an API key in
`.env` (see [Answer backends](#answer-backends)).

```bash
# 1. Extract OCR (if not already done)
jobrag ocr documents/ --force

# 2. Build the vector store index (idempotent — unchanged docs are skipped)
jobrag retriever build-index

# 3. Retrieve job postings matching a query
jobrag rag "সহকারী শিক্ষক"           # Bangla
jobrag rag "Assistant Teacher"        # English (cross-lingual works)
jobrag rag "কম্পিউটার অপারেটর" -k 10  # more results
jobrag rag "সহকারী পরিচালক" --source NDR20261127   # restrict to one PDF
jobrag rag "প্রশিক্ষক" --max-age 35 --post কম্পিউটার  # combine filters
jobrag rag "ফি" --index output       # refresh the index, then query
jobrag rag "www.taxeszonesylhet.gov.bd" --mode bm25  # keyword-only debug
jobrag rag "Assistant Teacher" --mode semantic      # embeddings-only debug

# 4. Chat — Streamlit web UI (see "Chat" below)
streamlit run app.py

# 5. Or let a watcher keep the index current while you work
jobrag watch documents/
```

### Hybrid retrieval (BM25 + embeddings)

Defaults to **`--mode hybrid`**: the query is embedded with E5 and also matched
lexically with Okapi BM25, then the two rankings are merged with **Reciprocal
Rank Fusion** (`k=60`, equal weights). RRF only compares ranks, never a BM25
score against a cosine distance.

- **Exact terms**: BM25 rewards a rare token (a post name, `www.taxeszonesylhet.gov.bd`,
  a Bengali number) that a dense model can smooth away.
- **Paraphrases**: E5 still finds postings whose wording differs from the query.
- **One source of truth**: the BM25 index is built in memory from the chunk
  texts already stored in ChromaDB (`vector_store.load_chunks`), so deleting or
  re-indexing a document changes both sides together. There is no second index
  file to persist or invalidate.
- **Matching-only tokenisation**: Bengali letters/marks/digits and Latin words
  are tokenised, Latin is case-folded, ZWJ/ZWNJ are dropped for matching and
  URLs are split into labels. The same tokenizer runs on query and document,
  and the stored text is never modified (mixed Bangla/English stays intact).
- Both sides apply `--source`/`--max-age`; `--post` filters both candidate
  lists before truncating, so a hybrid hit never escapes a filter.
- `--mode semantic` and `--mode bm25` expose either half alone. Hybrid results
  show `match: semantic+bm25`, `semantic`, or `bm25` plus the contributing
  `rrf` / `distance` / `bm25` scores.

### Structured filtering

Some questions are filters, not similarity searches — "posts with an age
limit under 30" has nothing to do with which chunks *sound* alike. Age and
vacancy counts are extracted from each record into metadata
(`age_max`, `vacancies`, Bangla digits converted to ints — the chunk text
itself keeps `৩৫` untouched), so ChromaDB can filter before ranking:

| Flag | Meaning |
|---|---|
| `--source STEM` | only this PDF |
| `--post TEXT` | post name contains `TEXT` (post-filtered: ChromaDB has no substring operator) |
| `--max-age N` | age limit **≤** N years |

Records that lack the field are excluded rather than treated as 0 — a
circular with no age column is not "age 0".

### Chat

The chat interface is a Streamlit web UI (`app.py` at the repository root):

```bash
uv pip install -e .[web]
streamlit run app.py
```

The sidebar (collapsed by default) picks the answer backend (auto / local /
api / extractive), the number of chunks per answer, the retrieval mode
(hybrid / semantic / bm25), and the structured filters (source / post / max
age). The main area is a minimal chat: the
input is pinned at the bottom (`Enter` sends), answers stream token by token
into their bubble, and each answer's citations collapse into a "Sources"
list underneath. A "Background job" expander in the sidebar tails the
watcher log (`~/Library/Logs/jobrag/watch.log`) so you can see what the
watcher is doing — new/changed/missing PDFs, OCR progress, index refreshes
and removals.

The conversation is kept across turns. Each follow-up replays the previous
turns **with the context they were answered from**, so an older `[2]` still
points at the chunk it referred to. "New chat" in the sidebar and `/clear`
empty the conversation without touching the filters or the backend.

Slash commands work the same as in the CLI: `/help`, `/k [N]`,
`/mode [hybrid|semantic|bm25]`, `/source [STEM]`, `/post [TEXT]`,
`/max-age [N]`, `/filter off`, `/sources`, `/model`, `/clear`. Settings
changed by a command are reflected back into the sidebar immediately.

The look is deliberately minimal: a neutral light theme and
`toolbarMode = "minimal"` live in `.streamlit/config.toml`, while `app.py`
adds a small amount of CSS for the narrow column and quiet message styling.
The sidebar starts collapsed — open it for the backend, retrieval count and
filters.

### Background processing

`jobrag watch` keeps `output/` and the vector index current without running
the two prep commands by hand. It polls for new or changed PDFs, runs the
normal extraction pipeline on them, then refreshes the index. Unchanged files
cost one `stat()` per scan — no OCR, no embedding. Bookkeeping lives in
`~/.cache/jobrag/watch-state.json`; a PDF that fails is retried with
exponential backoff, and a settings change (engine / DPI / table style)
forces one reprocessing pass.

When a watched PDF is deleted, its `output/<stem>/` directory, its chunks and
vector-store entries, and its state record are removed after a short grace
period (`--delete-grace`, default 30s, so a mid-copy rename or a briefly
unmounted folder doesn't wipe data). If the watched folder itself is missing,
nothing is pruned. `--once` prunes immediately.

```bash
jobrag watch documents/                    # foreground daemon (Ctrl-C stops)
jobrag watch documents/ --once             # one pass, for cron / launchd
jobrag watch documents/ -r --interval 60   # nested folders, slower polling
jobrag watch documents/ --delete-grace 0   # prune deletions immediately
```

On macOS, install it as a LaunchAgent so it starts at login and restarts if
it dies:

```bash
scripts/install-watch-agent.sh              # install + start (starts at login)
scripts/install-watch-agent.sh --status     # running or stopped
scripts/install-watch-agent.sh --logs       # follow ~/Library/Logs/jobrag/watch.log
scripts/install-watch-agent.sh --stop       # stop for now (starts again at login)
scripts/install-watch-agent.sh --start      # start it again
scripts/install-watch-agent.sh --uninstall  # stop + remove (off after reboot too)
```

The log is a plain file at `~/Library/Logs/jobrag/watch.log`; `--logs`
follows it, or use `tail -f` directly.

Chat reads the store on every question, so new chunks show up without
restarting the app — only the sidebar's chunk count refreshes on the next
page load. Note that when two watched PDFs share the same filename stem they
also share one output directory and index document; deleting one leaves the
shared output and chunks in place for the other.

### Answer backends

The web UI's backend selector (`auto` is the default) picks in this order:

| Backend | Selected when | Notes |
|---|---|---|
| `api` | `OPENAI_API_KEY` is set | any OpenAI-compatible endpoint |
| `local` | LM Studio (or another OpenAI-compatible server) is running | stays on-device |
| `extractive` | neither | quotes the matching fields from the index — no model, no network, cannot invent a salary |

Configure through a `.env` file in the working directory (shell variables
override it):

```bash
cp .env.example .env
# LM Studio: Developer tab → Start Server → copy the token it shows
echo 'LM_API_TOKEN=lmst-...' >> .env

# in the web UI sidebar: pick "local", "api" or "extractive"
```

With no configuration at all, `auto` logs one warning naming the missing
setting and falls back to `extractive`, so the UI always works.

Every answer cites `[n]` markers that map to the sources printed underneath,
and the prompt forbids facts not present in the context — but a local model
can still phrase things loosely. For recruitment numbers, the extractive
backend is the strict one: it only repeats bytes already in the index.

### What gets indexed

`render.iter_segments()` is the single source of truth for both `document.md`
and the chunks, so a chunk boundary is a boundary you see in the rendered
document and the header-carry / page-break-stitching invariants hold for both.

| Segment | Indexed? | Why |
|---|---|---|
| `record` (one table row) | yes | one chunk = one complete job posting |
| `paragraph` ≥ 40 chars | yes | deadlines, eligibility prose, instructions |
| `heading` | no | structural, not queryable |
| `PageHeader` / `PageFooter` | no | page numbers are retrieval noise |

### Choosing an embedding model

Retrieval here is **asymmetric** — a 2-word query must match a 400-character
posting. Symmetric paraphrase models dilute the query against long passages.
The hand-labelled set in `eval_retrieval.py` (8 queries over the real corpus,
relevance = chunk contains the query's key term) measured:

| Model | mode | MRR | hit@1 |
|---|---|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | semantic | 0.374 | 2/8 |
| `paraphrase-multilingual-MiniLM-L12-v2` | bm25 | 0.817 | 6/8 |
| `paraphrase-multilingual-MiniLM-L12-v2` | hybrid | 0.784 | 6/8 |
| **`intfloat/multilingual-e5-small` (used)** | **semantic** | **1.000** | **8/8** |
| **`intfloat/multilingual-e5-small` (used)** | **bm25** | 0.817 | 6/8 |
| **`intfloat/multilingual-e5-small` (used)** | **hybrid** | **0.885** | **7/8** |

E5 requires role prefixes: `passage: ` for indexed documents, `query: ` for
searches. `embed()` takes `role=` for this; **swapping them silently wrecks
ranking**, so index with `passage` and query with `query`.

### Choosing a small model context window (LM Studio)

LM Studio can load a model with a small context (e.g. 4562 tokens). A
multi-turn chat replays older turns, so the second prompt can otherwise
overflow the window (`Prompt is too long: 8971 tokens > 4562 maximum
context length`). jobrag reads the loaded model's window from
LM Studio's `/api/v0/models` and then:

1. keeps the current turn's context first (dropping tail hits if needed),
2. clips the most recent history turns' own contexts to the remaining
   budget (old citation numbering is never renumbered),
3. if the prompt still overflows, retries with a 0.6× budget, then falls
   back to the extractive answerer.

For any other endpoint, set `JOBRAG_CONTEXT_TOKENS` in `.env` (see
`.env.example`). When the window is unknown, no clipping happens and the
backend's own error triggers the retry/fallback.

Re-run the comparison after any model change:

```bash
python eval_retrieval.py
```

### Indexing is idempotent

Each chunk stores the source PDF's SHA-256 (`meta.json` → `fingerprint`).
`build-index` skips a document whose fingerprint and chunk count match what is
already stored, and wipes stale rows before re-indexing a changed one. Use
`--force` to re-embed anyway. Nothing here can trigger a re-OCR.

### RAG flags

| Command / flag | Meaning |
|------|---------|
| `jobrag retriever build-index [-o DIR]` | Index all `output/*/pages.json` |
| `jobrag retriever build-index --force` | Re-embed even if unchanged |
| `jobrag rag "q" [-k N]` | Retrieve top-k chunks |
| `jobrag rag "q" --source STEM` | Restrict to one PDF |
| `jobrag rag "q" --post TEXT` | Keep only postings whose name contains TEXT |
| `jobrag rag "q" --max-age N` | Keep only postings with an age limit ≤ N |
| `jobrag rag "q" --mode hybrid\|semantic\|bm25` | Retrieval mode (default: hybrid) |
| `jobrag rag "q" --index DIR` | Refresh index before querying |
| `--table-style records\|markdown` | Chunking style (`records` for retrieval) |
| `--force` | Bypass fingerprint cache, redo OCR |
| `--engine tesseract` | Use Tesseract instead of Surya (no table structure) |
| `--no-progress` / `JOBRAG_NO_PROGRESS=1` | Disable progress bar |
| `--keep-page-numbers` | Preserve page numbers in output |

## Layout

The Streamlit chat UI is the root-level `app.py` (not part of the package).

```
src/jobrag/
├── cli.py             jobrag ocr / render / inspect / rag / retriever
├── config.py          OcrConfig, DPI defaults, page-range parsing
├── pipeline.py        PDF -> blocks -> markdown/text/JSON, with caching
├── pages_io.py        pages.json schema (shared by render + chunking)
├── pdf.py             text-layer detection, page rendering, PyMuPDF tables
├── render.py          blocks -> segments -> markdown / plain text
├── htmlfrag.py        Surya's HTML fragments -> paragraphs and tables
├── chunking.py        segments -> embeddable chunks (one per job posting)
├── embedding.py       multilingual E5 encoder, role prefixes
├── bm25.py            Bangla+English tokenizer, BM25 index, rank fusion
├── vector_store.py    ChromaDB store, provenance, idempotent upsert, load_chunks
├── retriever.py       build_index / index_document / hybrid retrieve / build_where
├── answer.py          context + prompt building, extractive answerer
├── llm.py             .env loading, backend resolution, OpenAI-compatible client
├── chat.py            chat turn logic: retrieve → answer → sources, slash commands
├── progress.py        one tqdm bar per run, logs routed above it
└── ocr/
    ├── base.py        Block / PageOCR / OCREngine contract
    ├── surya_engine.py
    └── tesseract_engine.py
```

Both engines implement `OCREngine.run(images, page_indices) -> list[PageOCR]`,
so adding another (PaddleOCR, EasyOCR, a cloud API) means writing one class and
registering it in `ocr/__init__.py`.  
