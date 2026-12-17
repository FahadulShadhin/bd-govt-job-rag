"""Command line interface: ``jobrag ocr`` / ``render`` / ``inspect`` /
``crawl`` / ``rag`` / ``retriever`` / ``watch``.

RAG imports stay lazy inside their ``_cmd_*`` functions (except
``llm.BACKENDS``, which is a plain tuple from a dependency-free module) so
``jobrag ocr`` never pays for the embedding or LLM stack.  The chat UI is
the Streamlit app in ``app.py`` at the repository root.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pymupdf

from . import __version__
from .config import DROP_LABELS, OcrConfig, TABLE_STYLES, parse_page_range
from .crawler import SITE_NAMES
from .ocr import available_engines
from .pdf import PdfSource
from .pipeline import process_pdf, rerender

PDF_SUFFIXES = {".pdf"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jobrag",
        description="Extract Bangla + English text from job circular PDFs.",
    )
    parser.add_argument("--version", action="version", version=f"jobrag {__version__}")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show debug logging"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ocr = sub.add_parser("ocr", help="OCR PDFs and write markdown/text/JSON output")
    ocr.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="PDF files or directories containing PDFs",
    )
    ocr.add_argument(
        "-o", "--out", type=Path, default=Path("output"),
        help="output root directory (default: ./output)",
    )
    ocr.add_argument(
        "--engine", choices=available_engines(), default="surya",
        help="OCR engine (default: surya)",
    )
    ocr.add_argument("--dpi", type=int, default=None, help="override render DPI")
    ocr.add_argument(
        "--pages", default=None, metavar="RANGE",
        help='1-based pages to process, e.g. "1,3-5" (default: all)',
    )
    ocr.add_argument(
        "--table-style", choices=TABLE_STYLES, default="records",
        help="how tables are written to markdown (default: records)",
    )
    ocr.add_argument(
        "--lang", default="ben+eng",
        help="tesseract languages (default: ben+eng)",
    )
    ocr.add_argument(
        "--force", action="store_true", help="re-process even if output is up to date"
    )
    ocr.add_argument(
        "--no-progress", action="store_true",
        help="don't draw a progress bar (also: JOBRAG_NO_PROGRESS=1)",
    )
    ocr.add_argument(
        "--keep-page-numbers", action="store_true",
        help="keep page-number/footer blocks instead of dropping them",
    )
    ocr.add_argument(
        "-r", "--recursive", action="store_true",
        help="recurse into directories when looking for PDFs",
    )

    rnd = sub.add_parser(
        "render",
        help="rebuild document.md/.txt from stored pages.json, without re-OCR",
    )
    rnd.add_argument(
        "dirs", nargs="+", type=Path,
        help="output directories previously produced by `jobrag ocr`",
    )
    rnd.add_argument(
        "--table-style", choices=TABLE_STYLES, default="records",
        help="how tables are written to markdown (default: records)",
    )
    rnd.add_argument(
        "--keep-page-numbers", action="store_true",
        help="keep page-number/footer blocks instead of dropping them",
    )

    inspect = sub.add_parser("inspect", help="report what the engine will do, without OCR")
    inspect.add_argument("path", type=Path, help="PDF file to inspect")
    inspect.add_argument(
        "--engine", choices=available_engines(), default="surya",
        help="engine that would be used",
    )

    crawl = sub.add_parser(
        "crawl",
        help="download new job circular PDFs from job sites into documents/",
    )
    crawl.add_argument(
        "--site", choices=SITE_NAMES, default="teletalk",
        help="job site to crawl (default: teletalk)",
    )
    crawl.add_argument(
        "-o", "--out", type=Path, default=Path("documents"),
        help="directory for downloaded PDFs (default: ./documents)",
    )
    crawl.add_argument(
        "--max-pages", type=int, default=None, metavar="N",
        help="only read the first N listing pages (newest first)",
    )
    crawl.add_argument(
        "--max-jobs", type=int, default=None, metavar="N",
        help="only process the first N listings (newest first)",
    )
    crawl.add_argument(
        "--delay", type=float, default=0.5, metavar="SECONDS",
        help="pause between HTTP requests (default: 0.5)",
    )
    crawl.add_argument(
        "--timeout", type=float, default=30.0, metavar="SECONDS",
        help="per-request timeout (default: 30)",
    )
    crawl.add_argument(
        "--retries", type=int, default=3,
        help="retries for transient HTTP errors (default: 3)",
    )
    crawl.add_argument(
        "--dry-run", action="store_true",
        help="list what would be downloaded without writing files or state",
    )
    crawl.add_argument(
        "--refresh", action="store_true",
        help="re-resolve every listing even if it was seen before",
    )
    crawl.add_argument(
        "--state", type=Path, default=None,
        help="crawler bookkeeping file (default: ~/.cache/jobrag/crawl-state.json)",
    )
    crawl.add_argument(
        "--loop", action="store_true",
        help="keep crawling forever; run alongside `jobrag watch documents/`",
    )
    crawl.add_argument(
        "--interval", type=float, default=900.0, metavar="SECONDS",
        help="seconds between crawl passes with --loop (default: 900)",
    )

    rag = sub.add_parser("rag", help="retrieve job postings matching a query")
    rag.add_argument("query", help="query in Bangla, English, or mixed")
    rag.add_argument(
        "-k", "--top-k", type=int, default=5, help="number of results (default: 5)"
    )
    rag.add_argument(
        "--source", default=None, metavar="STEM",
        help="restrict results to one PDF, e.g. NDR20261127",
    )
    rag.add_argument(
        "--index", type=Path, default=None, metavar="DIR",
        help="build/refresh the index from DIR before querying",
    )
    rag.add_argument(
        "--post", default=None, metavar="TEXT",
        help="only postings whose name contains TEXT (e.g. কম্পিউটার)",
    )
    rag.add_argument(
        "--max-age", type=int, default=None, metavar="N",
        help="only postings whose age limit is ≤ N years",
    )
    rag.add_argument(
        "--mode", choices=("hybrid", "semantic", "bm25"), default="hybrid",
        help="hybrid = embeddings + BM25 (default), or either alone",
    )
    rag.add_argument("--force", action="store_true",
                     help="with --index: re-embed even if unchanged")
    rag.add_argument("--table-style", choices=TABLE_STYLES, default="records",
                     help="table style used when indexing (default: records)")

    retriever = sub.add_parser("retriever", help="build and inspect the vector index")
    ret_sub = retriever.add_subparsers(dest="retriever_command", required=True)
    build = ret_sub.add_parser(
        "build-index", help="chunk + embed every output/*/pages.json"
    )
    build.add_argument(
        "-o", "--out", type=Path, default=Path("output"),
        help="output root produced by `jobrag ocr` (default: ./output)",
    )
    build.add_argument("--table-style", choices=TABLE_STYLES, default="records",
                       help="table style to chunk with (default: records)")
    build.add_argument("--force", action="store_true",
                       help="re-embed documents whose fingerprint is unchanged")

    watch = sub.add_parser(
        "watch",
        help="poll for new/changed PDFs and keep OCR output + index up to date",
    )
    watch.add_argument(
        "paths", nargs="*", type=Path, default=None,
        help="PDF files or directories (default: documents)",
    )
    watch.add_argument(
        "-o", "--out", type=Path, default=Path("output"),
        help="output root for OCR artefacts (default: ./output)",
    )
    watch.add_argument(
        "--engine", choices=available_engines(), default="surya",
        help="OCR engine (default: surya)",
    )
    watch.add_argument("--dpi", type=int, default=None, help="override render DPI")
    watch.add_argument(
        "--table-style", choices=TABLE_STYLES, default="records",
        help="table style used when OCR'ing (default: records)",
    )
    watch.add_argument(
        "--interval", type=float, default=30.0,
        help="seconds between scans (default: 30)",
    )
    watch.add_argument(
        "--settle", type=float, default=5.0,
        help="seconds a new file must stay unchanged before it is processed "
             "(default: 5)",
    )
    watch.add_argument(
        "-r", "--recursive", action="store_true",
        help="recurse into watched directories",
    )
    watch.add_argument(
        "--once", action="store_true",
        help="run one pass and exit (for cron / launchd StartInterval)",
    )
    watch.add_argument(
        "--force", action="store_true",
        help="reprocess every PDF on the first pass",
    )
    watch.add_argument(
        "--delete-grace", type=float, default=30.0, metavar="SECONDS",
        help="seconds a deleted PDF must stay missing before its output and "
             "index entries are removed (default: 30; 0 = immediately)",
    )
    watch.add_argument(
        "--state", type=Path, default=None,
        help="bookkeeping file (default: ~/.cache/jobrag/watch-state.json)",
    )
    watch.add_argument(
        "--crawl", choices=SITE_NAMES, default=None, metavar="SITE",
        help="also crawl a job site for new circular PDFs into the watched "
             "folder (choices: " + ", ".join(SITE_NAMES) + ")",
    )
    watch.add_argument(
        "--crawl-interval", type=float, default=900.0, metavar="SECONDS",
        help="seconds between crawl passes in the daemon (default: 900; "
             "--once always crawls)",
    )
    watch.add_argument(
        "--crawl-delay", type=float, default=0.5, metavar="SECONDS",
        help="pause between crawler HTTP requests (default: 0.5)",
    )
    watch.add_argument(
        "--crawl-max-pages", type=int, default=None, metavar="N",
        help="only read the first N listing pages per crawl",
    )
    watch.add_argument(
        "--crawl-max-jobs", type=int, default=None, metavar="N",
        help="only process the first N listings per crawl",
    )
    watch.add_argument(
        "--crawl-state", type=Path, default=None,
        help="crawler bookkeeping file (default: ~/.cache/jobrag/crawl-state.json)",
    )
    return parser


def _collect_pdfs(paths: list[Path], recursive: bool) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            found.extend(
                sorted(
                    p for p in path.glob(pattern)
                    if p.is_file() and p.suffix.lower() in PDF_SUFFIXES
                )
            )
        elif path.suffix.lower() in PDF_SUFFIXES:
            found.append(path)
        else:
            raise FileNotFoundError(f"not a PDF or directory: {path}")
    # de-duplicate while preserving order
    return list(dict.fromkeys(found))


def _drop_labels(args: argparse.Namespace) -> tuple[str, ...]:
    return () if getattr(args, "keep_page_numbers", False) else DROP_LABELS


def _cmd_ocr(args: argparse.Namespace) -> int:
    pdfs = _collect_pdfs(args.paths, args.recursive)
    if not pdfs:
        print("no PDF files found", file=sys.stderr)
        return 1

    config = OcrConfig(
        engine=args.engine,
        dpi=args.dpi,
        table_style=args.table_style,
        force=args.force,
        progress=not args.no_progress,
        drop_labels=_drop_labels(args),
    )

    results = []
    for pdf in pdfs:
        page_config = config
        if args.pages:
            # Page range depends on each document's length, so resolve it here.
            with pymupdf.open(pdf) as doc:
                selected = parse_page_range(args.pages, len(doc))
            page_config = config.with_(pages=selected)
        results.append(process_pdf(pdf, out_root=args.out, config=page_config))

    print()
    for result in results:
        print(result.summary())
        for warning in result.warnings:
            print(f"  ! {warning}", file=sys.stderr)
        if not result.cached:
            print(f"    {result.markdown_path}")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    for directory in args.dirs:
        if not (directory / "pages.json").exists():
            raise FileNotFoundError(f"no pages.json in {directory}")
        rerender(
            directory,
            table_style=args.table_style,
            drop_labels=_drop_labels(args),
        )
        print(f"rendered {directory / 'document.md'}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    with PdfSource(args.path) as source:
        print(f"file      : {source.path}")
        print(f"pages     : {source.page_count}")
        print(f"engine    : {args.engine}")
        for page_no in range(source.page_count):
            text = source.embedded_text(page_no)
            has_layer = source.has_text_layer(page_no)
            kind = "text-layer (no OCR needed)" if has_layer else "scanned (OCR)"
            print(
                f"  page {page_no + 1:>3}: {kind:<28} embedded chars={len(text)}"
            )
    return 0


def _cmd_retriever_build_index(args: argparse.Namespace) -> int:
    # Imported lazily so `jobrag ocr` never pays for the RAG stack.
    from .retriever import build_index

    stats = build_index(
        args.out, table_style=args.table_style, force=args.force
    )
    if not stats["documents"]:
        print(f"no pages.json found under {args.out}", file=sys.stderr)
        return 2

    print(
        f"indexed {stats['documents']} document(s): "
        f"{stats['embedded']} chunk(s) embedded, "
        f"{stats['unchanged']} unchanged, "
        f"{stats['chunks']} total"
    )
    for name in stats["skipped"]:
        print(f"  ! skipped {name}", file=sys.stderr)
    return 0


def _cmd_rag(args: argparse.Namespace) -> int:
    from .retriever import build_index, build_where, format_results, retrieve
    from .vector_store import count

    if args.index is not None:
        stats = build_index(
            args.index, table_style=args.table_style, force=args.force
        )
        print(
            f"indexed {stats['documents']} document(s): "
            f"{stats['embedded']} embedded, {stats['unchanged']} unchanged\n"
        )

    if count() == 0:
        print(
            "index is empty — run `jobrag retriever build-index` first "
            "(or pass --index DIR)",
            file=sys.stderr,
        )
        return 2

    where = build_where(source=args.source, max_age=args.max_age)
    results = retrieve(
        args.query,
        top_k=args.top_k,
        where=where,
        post=args.post,
        mode=args.mode,
    )
    print(format_results(results, args.query))
    return 0


def _print_crawl(summary: dict, dry_run: bool = False) -> None:
    site = summary.get("site", "?")
    if summary.get("error"):
        print(f"  ! crawl ({site}) failed: {summary['error']}", file=sys.stderr)
        return
    mode = " [dry run]" if dry_run else ""
    print(
        f"crawl ({site}){mode}: {summary['listings']} listing(s), "
        f"{len(summary['downloaded'])} new PDF(s), "
        f"{len(summary.get('duplicates', []))} duplicate(s) linked, "
        f"{summary['existing']} already present, "
        f"{summary['skipped']} skipped, "
        f"{len(summary['failed'])} failed"
    )
    for path in summary["downloaded"]:
        print(f"  downloaded: {path}")
    for filename, kept in summary.get("duplicates", []):
        print(f"  linked: {filename} (identical to {kept})")
    for label, filename, url in summary.get("planned", []):
        print(f"  would download: {filename} — {label} ({url})")
    for key, error in summary["failed"]:
        print(f"  ! {key}: {error}", file=sys.stderr)


def _cmd_crawl(args: argparse.Namespace) -> int:
    from .crawler import Crawler, CrawlWorker

    if args.loop:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"
        )
        for handler in logging.getLogger().handlers:
            handler.setFormatter(formatter)
        for noisy in ("httpx", "httpcore", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        worker = CrawlWorker(
            site=args.site,
            out_dir=args.out,
            interval=args.interval,
            delay=args.delay,
            timeout=args.timeout,
            retries=args.retries,
            max_pages=args.max_pages,
            max_jobs=args.max_jobs,
            refresh=args.refresh,
            dry_run=args.dry_run,
            state_path=args.state,
        )
        worker.run_forever()
        return 0

    crawler = Crawler(
        site=args.site,
        out_dir=args.out,
        delay=args.delay,
        timeout=args.timeout,
        retries=args.retries,
        state_path=args.state,
    )
    summary = crawler.run(
        max_pages=args.max_pages,
        max_jobs=args.max_jobs,
        dry_run=args.dry_run,
        refresh=args.refresh,
    )
    _print_crawl(summary, dry_run=args.dry_run)
    return 1 if summary["failed"] else 0


def _cmd_watch(args: argparse.Namespace) -> int:
    # Imported lazily: `jobrag ocr` should not pay for the watcher's imports.
    from .watch import Watcher

    # Daemon logs live in a file; timestamps make them readable later.
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)
    # Keep the per-request chatter out of the watcher's log.
    for noisy in (
        "httpx", "httpcore", "urllib3", "huggingface_hub",
        "sentence_transformers", "chromadb",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    config = OcrConfig(engine=args.engine, dpi=args.dpi, table_style=args.table_style)
    watcher = Watcher(
        args.paths or [Path("documents")],
        out_root=args.out,
        config=config,
        interval=args.interval,
        settle=args.settle,
        recursive=args.recursive,
        state_path=args.state,
        force=args.force,
        delete_grace=args.delete_grace,
        crawl_site=args.crawl,
        crawl_interval=args.crawl_interval,
        crawl_delay=args.crawl_delay,
        crawl_max_pages=args.crawl_max_pages,
        crawl_max_jobs=args.crawl_max_jobs,
        crawl_state_path=args.crawl_state,
    )

    if not args.once:
        watcher.run_forever()
        return 0

    summary = watcher.run_once()
    crawled = summary.get("crawled")
    if crawled is not None:
        _print_crawl(crawled)
    removed = summary.get("removed", [])
    if not summary["processed"] and not summary["failed"] and not removed:
        print(f"watcher: {summary['scanned']} PDF(s) up to date")
    for result in summary["processed"]:
        print(result.summary())
    for path, chunks in removed:
        print(f"removed: {path.name} ({chunks} index chunk(s) deleted)")
    for path, error in summary["failed"]:
        print(f"  ! {path}: {error}", file=sys.stderr)
    indexed = summary["indexed"]
    if indexed is not None:
        print(
            f"index: {indexed['documents']} document(s), "
            f"{indexed['embedded']} chunk(s) embedded, "
            f"{indexed['unchanged']} unchanged"
        )
    if summary["index_error"]:
        print(f"  ! index refresh failed: {summary['index_error']}", file=sys.stderr)
    crawl_failed = bool(
        crawled and (crawled.get("error") or crawled.get("failed"))
    )
    return 1 if summary["failed"] or summary["index_error"] or crawl_failed else 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.command == "ocr":
            return _cmd_ocr(args)
        if args.command == "render":
            return _cmd_render(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "crawl":
            return _cmd_crawl(args)
        if args.command == "retriever":
            return _cmd_retriever_build_index(args)
        if args.command == "watch":
            return _cmd_watch(args)
        if args.command == "rag":
            return _cmd_rag(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
