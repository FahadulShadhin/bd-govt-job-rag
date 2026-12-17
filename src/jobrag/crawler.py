"""Crawl job circular PDFs from job sites into ``documents/``.

The crawler is the front door to the pipeline: it discovers listings, resolves
each listing's advertisement PDF, and downloads new ones into the folder that
``jobrag watch`` already polls.  Once a PDF lands on disk the rest of the flow
is unchanged (fingerprint cache, OCR, rendering, indexing).

First supported site: Alljobs by Teletalk (https://alljobs.teletalk.com.bd).
Its public API exposes paginated government-job listings (20 per page) and a
per-job detail record with ``advertisement_file``; PDFs are served under
``/media/<advertisement_file>``.  Some records carry an external
``download_url`` instead, which is used as a fallback.

Bookkeeping lives in ``~/.cache/jobrag/crawl-state.json`` (override with
``JOBRAG_CRAWL_STATE``): an already-downloaded job costs one listing request
per page and **no** detail or download request, as long as its local PDF is
still a valid PDF.  A job with no PDF is not re-checked for a week (override
with ``refresh=True``).  Downloads are atomic (``.part`` then
``os.replace``) and verified to start with a PDF header before being accepted.

Run once::

    jobrag crawl --site teletalk

Run as its own background worker (parallel to ``jobrag watch documents/``)::

    jobrag crawl --loop --interval 900

Or let the watcher poll the site periodically in a single process::

    jobrag watch documents/ --crawl teletalk
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import signal
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse

_logger = logging.getLogger(__name__)

#: Where the crawler remembers which listings already produced a local PDF.
DEFAULT_STATE_PATH = Path(
    os.environ.get(
        "JOBRAG_CRAWL_STATE",
        str(Path.home() / ".cache" / "jobrag" / "crawl-state.json"),
    )
)

#: Re-check a listing that had no PDF after this long (unless ``--refresh``).
NO_PDF_RECHECK_SECONDS = 7 * 24 * 3600

#: Retry HTTP failures with exponential backoff (seconds).
HTTP_BACKOFF_SECONDS = 1.0
RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}

USER_AGENT = "jobrag-crawler/0.1"

TELETALK_BASE = "https://alljobs.teletalk.com.bd"
TELETALK_API = f"{TELETALK_BASE}/api/v1/govt-jobs"
TELETALK_MEDIA_PREFIX = f"{TELETALK_BASE}/media/"
TELETALK_PAGE_SIZE = 20


# --------------------------------------------------------------------- HTTP
@dataclass
class FetchResult:
    """A raw HTTP response: body bytes plus the lower-case MIME type."""

    data: bytes
    content_type: str = ""


class HttpFetcher:
    """Tiny stdlib GET client with timeouts and bounded retries."""

    def __init__(
        self,
        timeout: float = 30.0,
        retries: int = 3,
        backoff: float = HTTP_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.timeout = max(1.0, float(timeout))
        self.retries = max(0, int(retries))
        self.backoff = max(0.0, float(backoff))
        self._sleep = sleep

    def get(self, url: str) -> FetchResult:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Accept": "*/*",
                    },
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = response.read()
                    content_type = ""
                    headers = getattr(response, "headers", None)
                    if headers is not None and hasattr(headers, "get_content_type"):
                        content_type = headers.get_content_type()
                return FetchResult(data=data, content_type=content_type)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in RETRYABLE_HTTP_STATUS or attempt >= self.retries:
                    raise
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
            ) as exc:
                last_exc = exc
                if attempt >= self.retries:
                    raise
            if self.backoff:
                self._sleep(self.backoff * (2 ** attempt))
        raise RuntimeError(f"request failed: {url}") from last_exc


def _decode_json(result: FetchResult, url: str) -> Any:
    try:
        return json.loads(result.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON from {url}: {exc}") from exc


# -------------------------------------------------------------------- sites
class JobSite:
    """What the crawler needs to know about one job site."""

    name = ""
    page_size = 20

    def listing(self, fetch: Callable[[str], FetchResult], page: int) -> Tuple[List[Dict[str, Any]], int]:
        raise NotImplementedError

    def detail(self, fetch: Callable[[str], FetchResult], job: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def pdf_url(self, detail: Dict[str, Any]) -> Optional[str]:
        raise NotImplementedError

    def filename(self, job: Dict[str, Any], detail: Dict[str, Any], url: str) -> str:
        raw = unquote(urlparse(url).path.rsplit("/", 1)[-1])
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip(".-")
        if not safe or safe.lower() in ("pdf",):
            safe = f"{self.name}-{job.get('id', 'job')}"
        if not safe.lower().endswith(".pdf"):
            safe = f"{safe}.pdf"
        return safe


class TeletalkSite(JobSite):
    """Alljobs by Teletalk — public government-job API."""

    name = "teletalk"
    page_size = TELETALK_PAGE_SIZE

    def listing(self, fetch, page):
        url = f"{TELETALK_API}/list?page={page}&limit={self.page_size}"
        payload = _decode_json(fetch(url), url)
        if not isinstance(payload, dict):
            return [], 0
        jobs = payload.get("govtJobs")
        if not isinstance(jobs, list):
            jobs = []
        try:
            total = int(payload.get("count") or 0)
        except (TypeError, ValueError):
            total = 0
        return jobs, total

    def detail(self, fetch, job):
        url = f"{TELETALK_API}/public-details?id={job['id']}"
        payload = _decode_json(fetch(url), url)
        details = payload.get("details") if isinstance(payload, dict) else None
        return details if isinstance(details, dict) else {}

    def pdf_url(self, detail):
        advert = detail.get("advertisement_file")
        if isinstance(advert, str) and advert.strip():
            advert = advert.strip()
            if advert.startswith(("http://", "https://")):
                return advert
            return TELETALK_MEDIA_PREFIX + advert.lstrip("/")
        download = detail.get("download_url")
        if isinstance(download, str):
            download = download.strip()
            if download.startswith(("http://", "https://")):
                return download
        return None


SITES: Dict[str, JobSite] = {
    "teletalk": TeletalkSite(),
}
SITE_NAMES: Tuple[str, ...] = tuple(SITES)


# ------------------------------------------------------------------ helpers
def _looks_like_pdf(data: bytes) -> bool:
    return b"%PDF-" in data[:1024]


def _is_valid_pdf_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as handle:
            return _looks_like_pdf(handle.read(1024))
    except OSError:
        return False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _job_label(job: Dict[str, Any], detail: Optional[Dict[str, Any]] = None) -> str:
    source = detail or job
    for key in ("job_title_bn", "job_title"):
        value = source.get(key) or job.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return str(job.get("id", "?"))


# ------------------------------------------------------------------ crawler
class Crawler:
    """Discover a site's circulars and download unseen PDFs into ``out_dir``."""

    def __init__(
        self,
        site: str = "teletalk",
        out_dir: str | Path = "documents",
        *,
        delay: float = 0.5,
        timeout: float = 30.0,
        retries: int = 3,
        state_path: str | Path | None = None,
        fetcher: Optional[Any] = None,
        sleep: Callable[[float], None] = time.sleep,
        no_pdf_recheck: float = NO_PDF_RECHECK_SECONDS,
    ) -> None:
        if site not in SITES:
            raise ValueError(f"unknown crawl site {site!r} (choose from: {', '.join(SITE_NAMES)})")
        self.site = SITES[site]
        self.out_dir = Path(out_dir)
        self.delay = max(0.0, float(delay))
        self.no_pdf_recheck = max(0.0, float(no_pdf_recheck))
        self.state_path = Path(state_path) if state_path else DEFAULT_STATE_PATH
        self.fetcher = fetcher or HttpFetcher(
            timeout=timeout, retries=retries, sleep=sleep
        )
        self._sleep = sleep
        self._requests = 0
        self._state = self._load_state()

    # ----------------------------------------------------------------- state
    def _load_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {}
        if self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                _logger.warning(
                    "ignoring unreadable crawl state %s: %s", self.state_path, exc
                )
                state = {}
        if not isinstance(state, dict):
            state = {}
        sites = state.get("sites")
        if not isinstance(sites, dict):
            sites = {}
        return {"version": 1, "sites": sites}

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        payload = json.dumps(self._state, ensure_ascii=False, indent=2)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _jobs_state(self) -> Dict[str, Any]:
        site_state = self._state["sites"].get(self.site.name)
        if not isinstance(site_state, dict):
            site_state = {}
            self._state["sites"][self.site.name] = site_state
        jobs = site_state.get("jobs")
        if not isinstance(jobs, dict):
            jobs = {}
            site_state["jobs"] = jobs
        return jobs

    # ------------------------------------------------------------- fetching
    def _get(self, url: str) -> FetchResult:
        """Polite GET: pause between requests (never before the first one)."""
        if self._requests and self.delay:
            self._sleep(self.delay)
        self._requests += 1
        return self.fetcher.get(url)

    # --------------------------------------------------------------- crawling
    def _known_hashes(self, entries: Dict[str, Any]) -> Dict[str, str]:
        """Map SHA-256 -> local filename for every PDF already in ``out_dir``.

        State entries cover everything the crawler downloaded; untracked files
        (the hand-maintained ``documents/`` folder) and legacy entries without
        a recorded hash are hashed once so new downloads can be deduplicated
        against them as well.
        """
        hashes: Dict[str, str] = {}
        tracked: set[str] = set()
        if not self.out_dir.is_dir():
            return hashes
        for entry in entries.values():
            if not isinstance(entry, dict):
                continue
            name = entry.get("pdf")
            if not isinstance(name, str):
                continue
            tracked.add(name)
            target = self.out_dir / name
            if not _is_valid_pdf_file(target):
                continue
            digest = entry.get("sha256")
            if not isinstance(digest, str):
                try:
                    digest = _sha256_file(target)
                except OSError:
                    continue
            hashes.setdefault(digest, name)
        for path in sorted(self.out_dir.glob("*.pdf")):
            if path.name in tracked or not _is_valid_pdf_file(path):
                continue
            try:
                digest = _sha256_file(path)
            except OSError:
                continue
            hashes.setdefault(digest, path.name)
        return hashes

    def run(
        self,
        *,
        max_pages: Optional[int] = None,
        max_jobs: Optional[int] = None,
        dry_run: bool = False,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        """Crawl listings newest-first and download any new circular PDFs.

        Returns a summary dict with ``site``, ``listings``, ``downloaded``
        (paths), ``duplicates`` (``(job_filename, kept_filename)`` pairs),
        ``existing``, ``skipped``, ``planned`` (dry-run tuples of
        ``(label, filename, url)``) and ``failed`` (tuples of ``(key, error)``).
        """
        now = time.time()
        entries = self._jobs_state()
        known_hashes = self._known_hashes(entries)
        summary: Dict[str, Any] = {
            "site": self.site.name,
            "listings": 0,
            "downloaded": [],
            "duplicates": [],
            "existing": 0,
            "skipped": 0,
            "planned": [],
            "failed": [],
        }
        seen_ids: set[str] = set()
        page = 1
        while max_pages is None or page <= max_pages:
            if max_jobs is not None and summary["listings"] >= max_jobs:
                break
            try:
                jobs, total = self.site.listing(self._get, page)
            except Exception as exc:
                summary["failed"].append((f"listing page {page}", str(exc)))
                _logger.warning(
                    "%s: listing page %d failed: %s", self.site.name, page, exc
                )
                break
            if not jobs:
                break

            new_on_page = 0
            for job in jobs:
                if max_jobs is not None and summary["listings"] >= max_jobs:
                    break
                if not isinstance(job, dict) or job.get("id") is None:
                    continue
                job_id = str(job["id"])
                if job_id in seen_ids:
                    continue
                seen_ids.add(job_id)
                new_on_page += 1
                summary["listings"] += 1
                self._process_job(
                    job,
                    job_id,
                    entries,
                    summary,
                    now=now,
                    dry_run=dry_run,
                    refresh=refresh,
                    known_hashes=known_hashes,
                )

            if max_jobs is not None and summary["listings"] >= max_jobs:
                break
            if len(jobs) < self.site.page_size:
                break
            if total and page * self.site.page_size >= total:
                break
            if new_on_page == 0:
                # The API ignored the page parameter; stop rather than loop.
                break
            page += 1

        site_state = self._state["sites"].setdefault(self.site.name, {})
        site_state["last_run"] = time.time()
        site_state["jobs"] = entries
        if not dry_run:
            self._save_state()
        return summary

    def _process_job(
        self,
        job: Dict[str, Any],
        job_id: str,
        entries: Dict[str, Any],
        summary: Dict[str, Any],
        *,
        now: float,
        dry_run: bool,
        refresh: bool,
        known_hashes: Dict[str, str],
    ) -> None:
        entry = entries.get(job_id)

        # Fast path: already downloaded and the local PDF is still intact.
        if entry and not refresh and entry.get("status") == "downloaded":
            name = entry.get("pdf")
            if name and _is_valid_pdf_file(self.out_dir / name):
                summary["existing"] += 1
                return

        # Re-checking a permanently PDF-less listing is throttled.
        if entry and not refresh and entry.get("status") == "no_pdf":
            checked_at = entry.get("checked_at")
            if isinstance(checked_at, (int, float)) and now - checked_at < self.no_pdf_recheck:
                summary["skipped"] += 1
                return

        try:
            detail = self.site.detail(self._get, job)
        except Exception as exc:
            summary["failed"].append((f"job {job_id}", str(exc)))
            _logger.warning("%s: detail for job %s failed: %s", self.site.name, job_id, exc)
            return

        url = self.site.pdf_url(detail)
        label = _job_label(job, detail)
        if not url:
            entries[job_id] = {
                "job_id": job_id,
                "title": label,
                "status": "no_pdf",
                "checked_at": now,
            }
            summary["skipped"] += 1
            _logger.debug("%s: job %s (%s) has no PDF link", self.site.name, job_id, label)
            return

        filename = self.site.filename(job, detail, url)
        target = self.out_dir / filename

        if _is_valid_pdf_file(target):
            try:
                digest = _sha256_file(target)
            except OSError:
                digest = ""
            entry = {
                "job_id": job_id,
                "title": label,
                "pdf": filename,
                "url": url,
                "status": "downloaded",
                "checked_at": now,
            }
            if digest:
                entry["sha256"] = digest
                known_hashes.setdefault(digest, filename)
            entries[job_id] = entry
            summary["existing"] += 1
            return

        if dry_run:
            summary["planned"].append((label, filename, url))
            return

        try:
            result = self._get(url)
            if not _looks_like_pdf(result.data):
                raise ValueError(
                    f"response is not a PDF (content-type={result.content_type or '?'}, "
                    f"{len(result.data)} bytes)"
                )
        except Exception as exc:
            summary["failed"].append((f"job {job_id}", str(exc)))
            _logger.warning(
                "%s: download for job %s (%s) failed: %s",
                self.site.name, job_id, label, exc,
            )
            return

        digest = _sha256_bytes(result.data)
        duplicate_of = known_hashes.get(digest)
        if duplicate_of is not None:
            # The site often attaches the same circular to many job listings
            # under different filenames; keep one copy so OCR/index run once.
            entries[job_id] = {
                "job_id": job_id,
                "title": label,
                "pdf": duplicate_of,
                "url": url,
                "status": "downloaded",
                "duplicate": True,
                "sha256": digest,
                "checked_at": now,
            }
            summary["duplicates"].append((filename, duplicate_of))
            _logger.info(
                "%s: %s is identical to %s — linking instead of saving a copy",
                self.site.name, filename, duplicate_of,
            )
            self._save_state()
            return

        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        try:
            tmp.write_bytes(result.data)
            os.replace(tmp, target)
        except OSError as exc:
            summary["failed"].append((f"job {job_id}", str(exc)))
            _logger.warning("%s: could not write %s: %s", self.site.name, target, exc)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return

        entries[job_id] = {
            "job_id": job_id,
            "title": label,
            "pdf": filename,
            "url": url,
            "status": "downloaded",
            "sha256": digest,
            "checked_at": now,
            "downloaded_at": now,
        }
        known_hashes[digest] = filename
        summary["downloaded"].append(target)
        _logger.info("%s: downloaded %s (%s)", self.site.name, filename, label)
        # Persist per download so an interrupted run does not redownload.
        self._save_state()


# ------------------------------------------------------------------ worker
class CrawlWorker:
    """Standalone background crawl worker (``jobrag crawl --loop``).

    Runs crawl passes immediately and then every ``interval`` seconds.  In the
    two-worker setup this runs alongside ``jobrag watch documents/``: the
    crawler writes PDFs atomically into the shared watched folder while the
    watcher runs OCR + indexing on files already on disk.  A lock prevents two
    crawl workers from sharing the same state file.
    """

    def __init__(
        self,
        site: str = "teletalk",
        out_dir: str | Path = "documents",
        *,
        interval: float = 900.0,
        delay: float = 0.5,
        timeout: float = 30.0,
        retries: int = 3,
        max_pages: Optional[int] = None,
        max_jobs: Optional[int] = None,
        refresh: bool = False,
        dry_run: bool = False,
        state_path: str | Path | None = None,
    ) -> None:
        if site not in SITES:
            raise ValueError(
                f"unknown crawl site {site!r} (choose from: {', '.join(SITE_NAMES)})"
            )
        self.site = site
        self.out_dir = Path(out_dir)
        self.interval = max(1.0, float(interval))
        self.delay = max(0.0, float(delay))
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.max_pages = max_pages
        self.max_jobs = max_jobs
        self.refresh = bool(refresh)
        self.dry_run = bool(dry_run)
        self.state_path = Path(state_path) if state_path else DEFAULT_STATE_PATH
        self._stop = threading.Event()
        self._lock_handle = None

    def _run_pass(self) -> Dict[str, Any]:
        try:
            crawler = Crawler(
                site=self.site,
                out_dir=self.out_dir,
                delay=self.delay,
                timeout=self.timeout,
                retries=self.retries,
                state_path=self.state_path,
            )
            summary = crawler.run(
                max_pages=self.max_pages,
                max_jobs=self.max_jobs,
                dry_run=self.dry_run,
                refresh=self.refresh,
            )
        except Exception as exc:
            _logger.warning("crawl (%s) failed: %s", self.site, exc)
            return {
                "site": self.site,
                "error": str(exc),
                "listings": 0,
                "downloaded": [],
                "duplicates": [],
                "existing": 0,
                "skipped": 0,
                "planned": [],
                "failed": [],
            }
        self._log_summary(summary)
        return summary

    def _log_summary(self, summary: Dict[str, Any]) -> None:
        _logger.info(
            "crawl (%s): %d listing(s), %d new PDF(s), %d duplicate(s) linked, "
            "%d already present, %d skipped, %d failed",
            self.site,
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

    def run_once(self) -> Dict[str, Any]:
        """One crawl pass, for cron/launchd or tests."""
        self._acquire_lock()
        try:
            return self._run_pass()
        finally:
            self._release_lock()

    def run_forever(self) -> None:
        """Crawl immediately, then every ``interval`` seconds until signalled."""
        self._acquire_lock()
        self._install_signal_handlers()
        _logger.info(
            "crawl worker: %s -> %s every %.0fs (state: %s)",
            self.site,
            self.out_dir,
            self.interval,
            self.state_path,
        )
        try:
            while True:
                self._run_pass()
                if self._stop.wait(self.interval):
                    return
        finally:
            self._release_lock()
            _logger.info("crawl worker stopped")

    # -----------------------------------------------------------------
    # Process housekeeping
    # -----------------------------------------------------------------

    def _acquire_lock(self) -> None:
        """Refuse to run two crawl workers against the same state file."""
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
                f"another crawl worker is already running (lock file: {lock_path})"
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
            _logger.info("stopping crawl worker (signal %s)", signum)
            self._stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, request_stop)
            except (ValueError, OSError):  # not the main thread
                pass
