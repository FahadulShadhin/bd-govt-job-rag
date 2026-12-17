"""Background watcher: keep OCR output and the vector index current.

``jobrag watch`` polls the given PDF locations.  New or changed files are
run through the normal extraction pipeline -- so all the Stage-1 rendering,
table repair and fingerprint caching still apply -- and the ChromaDB index
is refreshed once per pass.  An unchanged PDF costs one ``stat()`` per scan:
no OCR, no hashing, no embedding.

Bookkeeping lives in ``~/.cache/jobrag/watch-state.json`` (override with
``JOBRAG_WATCH_STATE``), so restarting the watcher does not re-process
unchanged files.  A PDF that fails is retried with exponential backoff
rather than spinning on every scan.  A PDF that disappears from a watched
folder has its output directory and ChromaDB chunks removed after a short
grace period (``--delete-grace``, default 30s).

Run it as a daemon::

    jobrag watch documents/

or one pass at a time (cron / launchd ``StartInterval``)::

    jobrag watch documents/ --once

Extraction itself is still idempotent: even if the state file is deleted,
``process_pdf`` and ``build_index`` skip documents whose fingerprints match.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import OcrConfig
from .crawler import SITE_NAMES, Crawler
from .pipeline import DocumentResult, process_pdf
from .retriever import build_index
from .vector_store import delete_document

_logger = logging.getLogger(__name__)

#: Where the watcher remembers the last seen size/mtime of each PDF.
DEFAULT_STATE_PATH = Path(
    os.environ.get(
        "JOBRAG_WATCH_STATE",
        str(Path.home() / ".cache" / "jobrag" / "watch-state.json"),
    )
)

#: Exponential backoff after a failed extraction (``--once`` included).
RETRY_BASE_SECONDS = 60
RETRY_MAX_SECONDS = 1800


def _key(pdf: Path) -> str:
    """Stable state key: the resolved absolute path."""
    return str(pdf.resolve())


def _config_signature(config: OcrConfig) -> Dict[str, Any]:
    """The parts of the config that change what OCR writes.

    A change means the existing ``pages.json`` was produced by different
    settings, so the watcher forces one reprocessing pass.
    """
    return {
        "engine": config.engine,
        "dpi": config.effective_dpi,
        "table_style": config.table_style,
        "min_text_chars": config.min_text_chars,
        "drop_labels": list(config.drop_labels),
    }


class Watcher:
    """Poll *paths* and keep ``out_root`` + the vector index in sync."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        out_root: str | Path = "output",
        config: Optional[OcrConfig] = None,
        interval: float = 30.0,
        settle: float = 5.0,
        recursive: bool = False,
        state_path: str | Path | None = None,
        force: bool = False,
        delete_grace: float = 30.0,
        crawl_site: Optional[str] = None,
        crawl_interval: float = 900.0,
        crawl_delay: float = 0.5,
        crawl_max_pages: Optional[int] = None,
        crawl_max_jobs: Optional[int] = None,
        crawl_state_path: str | Path | None = None,
    ) -> None:
        if crawl_site is not None and crawl_site not in SITE_NAMES:
            raise ValueError(
                f"unknown crawl site {crawl_site!r} "
                f"(choose from: {', '.join(SITE_NAMES)})"
            )
        self.paths = [Path(p) for p in paths] or [Path("documents")]
        self.out_root = Path(out_root)
        self.config = config or OcrConfig()
        self.interval = max(1.0, float(interval))
        self.settle = max(0.0, float(settle))
        self.delete_grace = max(0.0, float(delete_grace))
        self.recursive = recursive
        self.state_path = Path(state_path) if state_path else DEFAULT_STATE_PATH
        self.crawl_site = crawl_site
        self.crawl_interval = max(1.0, float(crawl_interval))
        self.crawl_delay = max(0.0, float(crawl_delay))
        self.crawl_max_pages = crawl_max_pages
        self.crawl_max_jobs = crawl_max_jobs
        self.crawl_state_path = (
            Path(crawl_state_path) if crawl_state_path else None
        )
        self._last_crawl: Optional[float] = None
        self._force_pass = bool(force)
        self._state = self._load_state()
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._missing_warned: set[str] = set()
        self._stop = threading.Event()
        self._lock_handle = None
        self._index_dirty = False

        signature = _config_signature(self.config)
        stored = self._state.get("config")
        if stored is not None and stored != signature:
            _logger.info("extraction settings changed — reprocessing all PDFs")
            self._force_pass = True
        self._state["config"] = signature

    # -----------------------------------------------------------------
    # State
    # -----------------------------------------------------------------

    def _load_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {}
        if self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                _logger.warning("ignoring unreadable state file %s: %s", self.state_path, exc)
                state = {}
        if not isinstance(state, dict):
            state = {}

        out_root = str(self.out_root.resolve())
        if state.get("out_root") not in (None, out_root):
            _logger.info(
                "output root changed (%s -> %s) — forgetting old bookkeeping",
                state.get("out_root"),
                out_root,
            )
            state = {"documents": {}}
        documents = state.get("documents")
        state = {
            "version": 1,
            "out_root": out_root,
            "config": state.get("config"),
            "documents": documents if isinstance(documents, dict) else {},
        }
        return state

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        payload = json.dumps(self._state, ensure_ascii=False, indent=2)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _record_success(self, key: str, signature: Tuple[int, int]) -> None:
        self._state["documents"][key] = {
            "size": signature[0],
            "mtime_ns": signature[1],
            "processed_at": time.time(),
        }

    def _record_failure(self, key: str, signature: Tuple[int, int], exc: Exception) -> None:
        entry = self._state["documents"].get(key) or {}
        attempts = int(entry.get("attempts", 0)) + 1
        entry.update(
            size=signature[0],
            mtime_ns=signature[1],
            attempts=attempts,
            last_error=str(exc)[:500],
            retry_at=time.time() + min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * 2 ** (attempts - 1)),
        )
        entry.pop("processed_at", None)
        self._state["documents"][key] = entry
        self._save_state()

    # -----------------------------------------------------------------
    # Scanning
    # -----------------------------------------------------------------

    def scan(self) -> List[Path]:
        """Every PDF under ``self.paths``, de-duplicated."""
        found: List[Path] = []
        for path in self.paths:
            if path.is_dir():
                pattern = "**/*" if self.recursive else "*"
                found.extend(
                    sorted(
                        p
                        for p in path.glob(pattern)
                        if p.is_file() and p.suffix.lower() == ".pdf"
                    )
                )
            elif path.is_file() and path.suffix.lower() == ".pdf":
                found.append(path)
            elif not path.exists():
                # Missing folders are only worth one warning, not one per scan.
                key = str(path)
                if key not in self._missing_warned:
                    self._missing_warned.add(key)
                    _logger.warning("watch path does not exist: %s", path)

        seen = set()
        unique: List[Path] = []
        for pdf in found:
            resolved = pdf.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            unique.append(pdf)
        return unique

    def _change_kind(
        self,
        pdf: Path,
        entry: Optional[Dict[str, Any]],
        signature: Tuple[int, int],
        now: float,
    ) -> Optional[str]:
        """``forced`` / ``new`` / ``changed`` / ``missing`` / ``retry``, or None."""
        if self._force_pass:
            return "forced"
        if entry is None:
            return "new"
        if (entry.get("size"), entry.get("mtime_ns")) != signature:
            return "changed"

        retry_at = entry.get("retry_at")
        if retry_at is not None:
            return "retry" if float(retry_at) <= now else None

        out_dir = self.out_root / pdf.stem
        if not (out_dir / "pages.json").is_file() or not (out_dir / "meta.json").is_file():
            return "missing"
        return None

    def _warn_duplicate_stems(self, pdfs: Sequence[Path]) -> None:
        by_stem: Dict[str, List[Path]] = {}
        for pdf in pdfs:
            by_stem.setdefault(pdf.stem, []).append(pdf)
        for stem, group in by_stem.items():
            if len(group) > 1:
                _logger.warning(
                    "PDFs share the output directory %r: %s",
                    stem,
                    ", ".join(str(p) for p in group),
                )

    # -----------------------------------------------------------------
    # Deleted files
    # -----------------------------------------------------------------

    def _active_roots(self) -> Tuple[List[Path], List[Path]]:
        """Watched directories / files that currently exist on disk."""
        dirs: List[Path] = []
        files: List[Path] = []
        for path in self.paths:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved.is_dir():
                dirs.append(resolved)
            elif resolved.is_file() and resolved.suffix.lower() == ".pdf":
                files.append(resolved)
        return dirs, files

    def _prune_missing(
        self,
        seen_keys: set[str],
        live_stems: set[str],
        now: float,
        immediate: bool,
    ) -> Tuple[List[Tuple[Path, int]], bool]:
        """Remove output + index rows for PDFs that disappeared.

        A missing watched root (unmounted drive, wrong working directory) is
        never treated as a mass deletion: entries are only pruned when their
        path is still covered by a watched directory/file that exists.
        """
        documents = self._state["documents"]
        missing = [key for key in list(documents) if key not in seen_keys]
        if not missing:
            return [], False

        dirs, files = self._active_roots()
        pruned: List[Tuple[Path, int]] = []
        touched = False
        for key in missing:
            key_path = Path(key)
            covered = key_path in files or any(
                key_path.is_relative_to(directory) for directory in dirs
            )
            if not covered:
                # Watched folder is gone, or the entry predates the current
                # watch paths.  Leave it alone rather than wiping data.
                continue

            entry = documents.get(key)
            if entry is None:
                continue
            stem = key_path.stem
            if stem in live_stems:
                # Another watched PDF still owns this stem's output + index
                # rows; only forget the vanished duplicate's bookkeeping.
                documents.pop(key, None)
                touched = True
                _logger.info(
                    "%s disappeared, but another watched PDF shares its output "
                    "directory %r — keeping output and index entries",
                    key_path.name,
                    stem,
                )
                continue

            missing_since = entry.get("missing_since")
            if missing_since is None:
                missing_since = now
                entry["missing_since"] = now
                touched = True
                delay = 0.0 if (immediate or self.delete_grace <= 0) else self.delete_grace
                if delay > 0:
                    _logger.info(
                        "%s: disappeared — removing its output and index entries "
                        "in %.0fs unless it returns",
                        key_path.name,
                        delay,
                    )
                else:
                    _logger.info("%s: disappeared — removing its output and index entries", key_path.name)

            if (
                not immediate
                and self.delete_grace > 0
                and now - float(missing_since) < self.delete_grace
            ):
                continue

            # Remove the output directory first: `build_index` reads
            # output/*/pages.json, so leftovers would resurrect the chunks on
            # the next scan.
            out_dir = self.out_root / stem
            try:
                if out_dir.exists():
                    shutil.rmtree(out_dir)
            except OSError as exc:
                _logger.warning(
                    "could not remove %s: %s (will retry on the next scan)",
                    out_dir,
                    exc,
                )
                continue

            try:
                removed_chunks = delete_document(stem)
            except Exception as exc:  # ChromaDB hiccup
                _logger.warning(
                    "%s: could not delete index entries: %s "
                    "(will retry on the next scan)",
                    key_path.name,
                    exc,
                )
                continue

            documents.pop(key, None)
            touched = True
            pruned.append((key_path, int(removed_chunks)))
            _logger.info(
                "%s: removed output and %d index chunk(s)",
                key_path.name,
                removed_chunks,
            )

        return pruned, touched

    # -----------------------------------------------------------------
    # Crawling
    # -----------------------------------------------------------------

    def _crawl_target_dir(self) -> Optional[Path]:
        """The watched folder new downloads should land in."""
        for path in self.paths:
            if path.is_dir():
                return path
            if not path.exists() and path.suffix.lower() != ".pdf":
                try:
                    path.mkdir(parents=True, exist_ok=True)
                    return path
                except OSError:
                    return None
        return None

    def _maybe_crawl(self, now: float, immediate: bool) -> Optional[Dict[str, Any]]:
        """Run a crawl pass when due; failures never abort the scan."""
        if not self.crawl_site:
            return None
        if (
            not immediate
            and self._last_crawl is not None
            and now - self._last_crawl < self.crawl_interval
        ):
            return None
        self._last_crawl = now
        directory = self._crawl_target_dir()
        if directory is None:
            _logger.warning("crawl skipped: no watched directory to download into")
            return None
        try:
            crawler = Crawler(
                site=self.crawl_site,
                out_dir=directory,
                delay=self.crawl_delay,
                state_path=self.crawl_state_path,
            )
            summary = crawler.run(
                max_pages=self.crawl_max_pages,
                max_jobs=self.crawl_max_jobs,
            )
        except Exception as exc:
            _logger.warning("crawl (%s) failed: %s", self.crawl_site, exc)
            return {
                "site": self.crawl_site,
                "error": str(exc),
                "listings": 0,
                "downloaded": [],
                "duplicates": [],
                "existing": 0,
                "skipped": 0,
                "planned": [],
                "failed": [],
            }
        _logger.info(
            "crawl (%s): %d listing(s), %d new PDF(s), %d duplicate(s) linked, "
            "%d already present, %d skipped, %d failed",
            self.crawl_site,
            summary["listings"],
            len(summary["downloaded"]),
            len(summary.get("duplicates", [])),
            summary["existing"],
            summary["skipped"],
            len(summary["failed"]),
        )
        for path in summary["downloaded"]:
            _logger.info("crawl: downloaded %s", path.name)
        for filename, kept in summary.get("duplicates", []):
            _logger.info("crawl: %s is identical to %s", filename, kept)
        for key, error in summary["failed"]:
            _logger.warning("crawl: %s failed: %s", key, error)
        return summary

    # -----------------------------------------------------------------
    # One pass
    # -----------------------------------------------------------------

    def _tick(self, immediate: bool, reconcile: bool) -> Dict[str, Any]:
        now = time.time()
        crawled = self._maybe_crawl(now, immediate)
        pdfs = self.scan()
        self._warn_duplicate_stems(pdfs)

        work: List[Tuple[Path, str, Tuple[int, int]]] = []
        seen_keys: set[str] = set()
        live_stems: set[str] = {pdf.stem for pdf in pdfs}
        state_touched = False
        for pdf in pdfs:
            key = _key(pdf)
            seen_keys.add(key)
            try:
                stat = pdf.stat()
            except OSError as exc:
                _logger.warning("cannot stat %s: %s", pdf, exc)
                continue
            signature = (stat.st_size, stat.st_mtime_ns)
            entry = self._state["documents"].get(key)
            kind = self._change_kind(pdf, entry, signature, now)
            if kind is None:
                self._pending.pop(key, None)
                if entry is not None and entry.pop("missing_since", None) is not None:
                    state_touched = True
                continue

            if not immediate and self.settle > 0:
                pending = self._pending.get(key)
                if pending is None or pending["signature"] != signature:
                    # First sighting (or the file is still being written):
                    # wait one interval + settle before touching it.
                    self._pending[key] = {"signature": signature, "first_seen": now}
                    _logger.debug(
                        "%s: waiting up to %.0fs for the file to settle",
                        pdf.name,
                        self.settle,
                    )
                    continue
                if now - pending["first_seen"] < self.settle:
                    continue

            work.append((pdf, kind, signature))

        # Prune vanished PDFs before any (possibly slow) OCR work so deleted
        # documents leave the index promptly.
        removed, deleted_state_touched = self._prune_missing(
            seen_keys, live_stems, now, immediate
        )
        state_touched = state_touched or deleted_state_touched
        if state_touched:
            self._save_state()

        processed: List[DocumentResult] = []
        failed: List[Tuple[Path, str]] = []
        for pdf, kind, signature in work:
            key = _key(pdf)
            self._pending.pop(key, None)
            labels = {
                "forced": "reprocessing (settings changed or --force)",
                "new": "new file",
                "changed": "changed",
                "missing": "output missing — rebuilding",
                "retry": "retrying after failure",
            }
            _logger.info("%s: %s", pdf.name, labels.get(kind, kind))

            config = self.config.with_(force=True) if self._force_pass else self.config
            try:
                result = process_pdf(str(pdf), out_root=self.out_root, config=config)
            except Exception as exc:  # one bad PDF must not kill the watcher
                failed.append((pdf, str(exc)))
                self._record_failure(key, signature, exc)
                _logger.warning("%s: failed: %s", pdf.name, exc)
                continue

            self._record_success(key, signature)
            processed.append(result)
            if result.cached:
                _logger.debug("%s: %s", pdf.name, result.summary())
            else:
                _logger.info("%s", result.summary())
            for warning in result.warnings:
                _logger.warning("%s: %s", pdf.name, warning)
            self._save_state()

        indexed = None
        index_error: Optional[str] = None
        if reconcile or work or self._index_dirty:
            try:
                self.out_root.mkdir(parents=True, exist_ok=True)
                indexed = build_index(
                    self.out_root,
                    table_style=self.config.table_style,
                    force=self._force_pass,
                )
                self._index_dirty = False
                _logger.info(
                    "index: %d document(s), %d chunk(s) embedded, %d unchanged",
                    indexed["documents"],
                    indexed["embedded"],
                    indexed["unchanged"],
                )
            except Exception as exc:  # embedding model / ChromaDB hiccup
                self._index_dirty = True
                index_error = str(exc)
                _logger.warning(
                    "index refresh failed: %s (will retry on the next scan)", exc
                )

        self._force_pass = False
        if work or reconcile or state_touched:
            self._save_state()
        return {
            "scanned": len(pdfs),
            "processed": processed,
            "failed": failed,
            "removed": removed,
            "indexed": indexed,
            "index_error": index_error,
            "crawled": crawled,
        }

    def run_once(self) -> Dict[str, Any]:
        """One full pass, processing new/changed files immediately."""
        self._acquire_lock()
        try:
            return self._tick(immediate=True, reconcile=True)
        finally:
            self._release_lock()

    def run_forever(self) -> None:
        """Poll until SIGINT/SIGTERM."""
        self._acquire_lock()
        self._install_signal_handlers()
        _logger.info(
            "watching %s -> %s every %.0fs (state: %s)",
            ", ".join(str(p) for p in self.paths),
            self.out_root,
            self.interval,
            self.state_path,
        )
        try:
            try:
                self._tick(immediate=True, reconcile=True)
            except Exception:
                _logger.exception("initial pass failed; will keep polling")
            while not self._stop.wait(self.interval):
                try:
                    self._tick(immediate=False, reconcile=False)
                except Exception:
                    _logger.exception("scan failed; will keep polling")
        finally:
            self._release_lock()
            _logger.info("watcher stopped")

    # -----------------------------------------------------------------
    # Process housekeeping
    # -----------------------------------------------------------------

    def _acquire_lock(self) -> None:
        """Refuse to run two watchers against the same state file."""
        try:
            import fcntl
        except ImportError:  # pragma: no cover — non-POSIX
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_path.with_name(self.state_path.name + ".lock")
        handle = open(lock_path, "w", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise RuntimeError(
                f"another watcher is already running (lock file: {lock_path})"
            )
        self._lock_handle = handle

    def _release_lock(self) -> None:
        handle, self._lock_handle = self._lock_handle, None
        if handle is None:
            return
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def _install_signal_handlers(self) -> None:
        def request_stop(signum, _frame) -> None:
            _logger.info("stopping (signal %s)", signum)
            self._stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, request_stop)
            except (ValueError, OSError):  # not the main thread
                pass
