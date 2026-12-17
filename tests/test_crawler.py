"""Tests for the job-site crawler (``jobrag crawl``).

The HTTP layer is faked: no network, no PDFs on disk beyond tiny synthetic
headers.  These tests exercise pagination, detail resolution, dedup/state
bookkeeping, PDF validation and retry behaviour.
"""

from __future__ import annotations

import json
import urllib.error

import pytest

from jobrag import cli
from jobrag import crawler as crawler_mod
from jobrag.crawler import (
    SITE_NAMES,
    TELETALK_API,
    TELETALK_MEDIA_PREFIX,
    Crawler,
    CrawlWorker,
    FetchResult,
    HttpFetcher,
)

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"
HTML_BYTES = b"<!doctype html><html><body>not found</body></html>"


# --------------------------------------------------------------------- fakes
def _json(payload) -> FetchResult:
    return FetchResult(json.dumps(payload).encode("utf-8"), "application/json")


def _pdf_response(url=None) -> FetchResult:
    # Distinct PDF bytes per filename so unrelated jobs don't look duplicate.
    name = url.rsplit("/", 1)[-1] if url else "x.pdf"
    return FetchResult(PDF_BYTES + b"% " + name.encode("utf-8"), "application/pdf")


class FakeFetcher:
    """URL -> FetchResult / exception / callable route table."""

    def __init__(self, routes):
        self.routes = dict(routes)
        self.calls = []

    def get(self, url):
        self.calls.append(url)
        if url not in self.routes:
            raise AssertionError(f"unexpected request: {url}")
        value = self.routes[url]
        if isinstance(value, Exception):
            raise value
        if callable(value):
            return value(url)
        return value

    def count(self, substring):
        return sum(1 for url in self.calls if substring in url)


def _listing_url(page: int) -> str:
    return f"{TELETALK_API}/list?page={page}&limit=20"


def _detail_url(job_id) -> str:
    return f"{TELETALK_API}/public-details?id={job_id}"


def _media_url(name: str) -> str:
    return f"{TELETALK_MEDIA_PREFIX}public/uploads/governments/jobs/{name}"


def _job(job_id: int, title: str = "পরীক্ষক") -> dict:
    return {"id": job_id, "job_title": "Examiner", "job_title_bn": title}


def _detail(job_id: int, filename: str | None, download_url: str | None = None) -> dict:
    return {
        "id": job_id,
        "job_title_bn": f"পদ {job_id}",
        "advertisement_file": filename,
        "download_url": download_url,
    }


def _single_job_routes(job_id=1, filename="advertisement-101.pdf"):
    return {
        _listing_url(1): _json({"count": 1, "govtJobs": [_job(job_id)]}),
        _detail_url(job_id): _json(
            {"details": _detail(job_id, f"public/uploads/governments/jobs/{filename}")}
        ),
        _media_url(filename): _pdf_response,
    }


def _crawler(tmp_path, routes, **kwargs):
    fetcher = FakeFetcher(routes)
    params = dict(
        site="teletalk",
        out_dir=tmp_path / "documents",
        state_path=tmp_path / "crawl-state.json",
        fetcher=fetcher,
        delay=0,
        sleep=lambda _s: None,
    )
    params.update(kwargs)
    return Crawler(**params), fetcher


# ------------------------------------------------------------------- basics
def test_site_registry_and_unknown_site(tmp_path):
    assert "teletalk" in SITE_NAMES
    with pytest.raises(ValueError):
        Crawler(site="nope", out_dir=tmp_path, state_path=tmp_path / "s.json")


def test_crawl_downloads_pdfs_and_second_run_skips_details(tmp_path):
    routes = _single_job_routes()
    crawler, fetcher = _crawler(tmp_path, routes)

    first = crawler.run()

    target = tmp_path / "documents" / "advertisement-101.pdf"
    assert first["listings"] == 1
    assert first["downloaded"] == [target]
    assert first["existing"] == 0
    assert first["failed"] == []
    assert target.read_bytes() == _pdf_response(_media_url("advertisement-101.pdf")).data
    state = json.loads((tmp_path / "crawl-state.json").read_text(encoding="utf-8"))
    entry = state["sites"]["teletalk"]["jobs"]["1"]
    assert entry["status"] == "downloaded"
    assert entry["pdf"] == "advertisement-101.pdf"
    assert fetcher.count("public-details") == 1
    assert fetcher.count(TELETALK_MEDIA_PREFIX) == 1

    second_crawler, second_fetcher = _crawler(tmp_path, routes)
    second = second_crawler.run()

    assert second["downloaded"] == []
    assert second["existing"] == 1
    assert second["failed"] == []
    # Only the listing was fetched; no detail or PDF request.
    assert second_fetcher.calls == [_listing_url(1)]


def test_pagination_stops_at_count_and_max_pages_caps(tmp_path):
    page1 = [_job(i) for i in range(1, 21)]
    page2 = [_job(i) for i in range(21, 26)]
    routes = {
        _listing_url(1): _json({"count": 25, "govtJobs": page1}),
        _listing_url(2): _json({"count": 25, "govtJobs": page2}),
    }
    for job in page1 + page2:
        jid = job["id"]
        name = f"adv-{jid}.pdf"
        routes[_detail_url(jid)] = _json(
            {"details": _detail(jid, f"public/uploads/governments/jobs/{name}")}
        )
        routes[_media_url(name)] = _pdf_response

    crawler, fetcher = _crawler(tmp_path, routes)
    summary = crawler.run()

    assert summary["listings"] == 25
    assert len(summary["downloaded"]) == 25
    assert fetcher.count("/list?") == 2
    assert not fetcher.count("page=3")
    assert (tmp_path / "documents" / "adv-25.pdf").is_file()

    # Newest N pages only, and known jobs need no further detail requests.
    capped, capped_fetcher = _crawler(tmp_path, routes)
    capped_summary = capped.run(max_pages=1)
    assert capped_summary["listings"] == 20
    assert capped_summary["existing"] == 20
    assert capped_summary["downloaded"] == []
    assert capped_fetcher.calls == [_listing_url(1)]


def test_download_url_fallback_and_no_pdf_is_throttled(tmp_path):
    external = "https://example.gov.bd/circulars/apply.pdf"
    routes = {
        _listing_url(1): _json(
            {"count": 2, "govtJobs": [_job(1), _job(2)]}
        ),
        _detail_url(1): _json({"details": _detail(1, None, download_url=external)}),
        _detail_url(2): _json({"details": _detail(2, None)}),
        external: _pdf_response,
    }
    crawler, fetcher = _crawler(tmp_path, routes)

    first = crawler.run()

    assert first["downloaded"] == [tmp_path / "documents" / "apply.pdf"]
    assert first["skipped"] == 1
    state = json.loads((tmp_path / "crawl-state.json").read_text(encoding="utf-8"))
    assert state["sites"]["teletalk"]["jobs"]["2"]["status"] == "no_pdf"

    second_crawler, second_fetcher = _crawler(tmp_path, routes)
    second = second_crawler.run()
    assert second["existing"] == 1
    assert second["skipped"] == 1
    # Neither the downloaded job nor the PDF-less job triggers a detail call.
    assert second_fetcher.calls == [_listing_url(1)]

    # --refresh re-checks the PDF-less job as well.
    third_crawler, third_fetcher = _crawler(tmp_path, routes)
    third = third_crawler.run(refresh=True)
    assert third["existing"] == 1
    assert third["skipped"] == 1
    assert third_fetcher.count("public-details") == 2


def test_deleted_local_file_is_redownloaded(tmp_path):
    routes = _single_job_routes()
    crawler, _ = _crawler(tmp_path, routes)
    crawler.run()
    target = tmp_path / "documents" / "advertisement-101.pdf"
    target.unlink()

    again, fetcher = _crawler(tmp_path, routes)
    summary = again.run()

    assert summary["downloaded"] == [target]
    assert summary["existing"] == 0
    assert target.is_file()
    assert fetcher.count("public-details") == 1


def test_invalid_local_pdf_is_replaced(tmp_path):
    routes = _single_job_routes()
    out = tmp_path / "documents"
    out.mkdir(parents=True)
    target = out / "advertisement-101.pdf"
    target.write_bytes(HTML_BYTES)

    crawler, _ = _crawler(tmp_path, routes)
    summary = crawler.run()

    assert summary["downloaded"] == [target]
    assert summary["existing"] == 0
    assert target.read_bytes().startswith(b"%PDF-")
    assert target.read_bytes() != HTML_BYTES


def test_non_pdf_response_is_rejected_and_retried_next_run(tmp_path):
    filename = "advertisement-101.pdf"
    responses = iter(
        [
            FetchResult(HTML_BYTES, "text/html"),
            _pdf_response(),
        ]
    )
    routes = _single_job_routes(filename=filename)
    routes[_media_url(filename)] = lambda _url: next(responses)
    crawler, fetcher = _crawler(tmp_path, routes)

    first = crawler.run()

    target = tmp_path / "documents" / filename
    assert first["downloaded"] == []
    assert first["failed"] and "not a PDF" in first["failed"][0][1]
    assert not target.exists()
    state = json.loads((tmp_path / "crawl-state.json").read_text(encoding="utf-8"))
    assert "1" not in state["sites"]["teletalk"]["jobs"]

    second_crawler, second_fetcher = _crawler(tmp_path, routes)
    second = second_crawler.run()
    assert second["downloaded"] == [target]
    assert second["failed"] == []
    assert fetcher.count("public-details") == 1
    assert second_fetcher.count("public-details") == 1


def test_failed_detail_does_not_abort_other_jobs(tmp_path):
    routes = {
        _listing_url(1): _json({"count": 2, "govtJobs": [_job(1), _job(2)]}),
        _detail_url(1): _json(
            {"details": _detail(1, "public/uploads/governments/jobs/adv-1.pdf")}
        ),
        _detail_url(2): FetchResult(b"<html>boom</html>", "text/html"),
        _media_url("adv-1.pdf"): _pdf_response,
    }
    crawler, _ = _crawler(tmp_path, routes)

    summary = crawler.run()

    assert len(summary["downloaded"]) == 1
    assert len(summary["failed"]) == 1
    assert summary["failed"][0][0] == "job 2"


def test_listing_failure_is_reported(tmp_path):
    routes = {_listing_url(1): FetchResult(b"oops", "text/plain")}
    crawler, _ = _crawler(tmp_path, routes)

    summary = crawler.run()

    assert summary["listings"] == 0
    assert summary["failed"] and summary["failed"][0][0] == "listing page 1"


def test_dry_run_plans_without_writing_or_state(tmp_path):
    routes = _single_job_routes()
    crawler, _ = _crawler(tmp_path, routes)

    summary = crawler.run(dry_run=True)

    assert summary["downloaded"] == []
    assert len(summary["planned"]) == 1
    label, filename, url = summary["planned"][0]
    assert label == "পদ 1"
    assert filename == "advertisement-101.pdf"
    assert url == _media_url("advertisement-101.pdf")
    assert not (tmp_path / "documents").exists()
    assert not (tmp_path / "crawl-state.json").exists()


def test_identical_pdfs_under_different_names_are_saved_once(tmp_path):
    shared = FetchResult(PDF_BYTES, "application/pdf")
    routes = {
        _listing_url(1): _json({"count": 2, "govtJobs": [_job(1), _job(2)]}),
        _detail_url(1): _json(
            {"details": _detail(1, "public/uploads/governments/jobs/adv-1.pdf")}
        ),
        _detail_url(2): _json(
            {"details": _detail(2, "public/uploads/governments/jobs/adv-2.pdf")}
        ),
        _media_url("adv-1.pdf"): shared,
        _media_url("adv-2.pdf"): shared,
    }
    crawler, fetcher = _crawler(tmp_path, routes)

    summary = crawler.run()

    out = tmp_path / "documents"
    assert summary["downloaded"] == [out / "adv-1.pdf"]
    assert summary["duplicates"] == [("adv-2.pdf", "adv-1.pdf")]
    assert sorted(p.name for p in out.glob("*.pdf")) == ["adv-1.pdf"]
    state = json.loads((tmp_path / "crawl-state.json").read_text(encoding="utf-8"))
    duplicate_entry = state["sites"]["teletalk"]["jobs"]["2"]
    assert duplicate_entry["pdf"] == "adv-1.pdf"
    assert duplicate_entry["duplicate"] is True
    assert duplicate_entry["sha256"] == state["sites"]["teletalk"]["jobs"]["1"]["sha256"]

    again, again_fetcher = _crawler(tmp_path, routes)
    second = again.run()
    assert second["existing"] == 2
    assert second["downloaded"] == []
    assert second["duplicates"] == []
    assert again_fetcher.calls == [_listing_url(1)]


def test_dedupes_against_a_preexisting_manual_pdf(tmp_path):
    out = tmp_path / "documents"
    out.mkdir(parents=True)
    routes = _single_job_routes()
    shared = _pdf_response(_media_url("advertisement-101.pdf")).data
    (out / "manual.pdf").write_bytes(shared)

    crawler, _ = _crawler(tmp_path, routes)
    summary = crawler.run()

    assert summary["downloaded"] == []
    assert summary["duplicates"] == [("advertisement-101.pdf", "manual.pdf")]
    assert sorted(p.name for p in out.glob("*.pdf")) == ["manual.pdf"]
    state = json.loads((tmp_path / "crawl-state.json").read_text(encoding="utf-8"))
    assert state["sites"]["teletalk"]["jobs"]["1"]["pdf"] == "manual.pdf"

    again, again_fetcher = _crawler(tmp_path, routes)
    second = again.run()
    assert second["existing"] == 1
    assert again_fetcher.calls == [_listing_url(1)]


def test_max_jobs_limits_processed_listings(tmp_path):
    page1 = [_job(i) for i in range(1, 21)]
    routes = {_listing_url(1): _json({"count": 40, "govtJobs": page1})}
    for job in page1:
        jid = job["id"]
        name = f"adv-{jid}.pdf"
        routes[_detail_url(jid)] = _json(
            {"details": _detail(jid, f"public/uploads/governments/jobs/{name}")}
        )
        routes[_media_url(name)] = _pdf_response

    crawler, fetcher = _crawler(tmp_path, routes)
    summary = crawler.run(max_jobs=2)

    assert summary["listings"] == 2
    assert len(summary["downloaded"]) == 2
    assert fetcher.count("public-details") == 2
    assert fetcher.count("/list?") == 1


def test_absolute_advertisement_url_and_filename_sanitising(tmp_path):
    url = "https://cdn.example.com/files/Circular 2026.pdf"
    routes = {
        _listing_url(1): _json({"count": 1, "govtJobs": [_job(7)]}),
        _detail_url(7): _json({"details": _detail(7, url)}),
        url: _pdf_response,
    }
    crawler, _ = _crawler(tmp_path, routes)
    summary = crawler.run()
    assert summary["downloaded"] == [tmp_path / "documents" / "Circular-2026.pdf"]


def test_politeness_delay_is_between_requests(tmp_path):
    sleeps = []
    routes = _single_job_routes()
    crawler, _ = _crawler(
        tmp_path, routes, delay=0.25, sleep=sleeps.append
    )
    crawler.run()
    # list -> detail -> PDF: two pauses, never before the first request.
    assert sleeps == [0.25, 0.25]


def test_corrupt_state_file_is_ignored(tmp_path):
    (tmp_path / "crawl-state.json").write_text("{not json", encoding="utf-8")
    crawler, _ = _crawler(tmp_path, _single_job_routes())
    summary = crawler.run()
    assert len(summary["downloaded"]) == 1


# ------------------------------------------------------------- HttpFetcher
class _FakeHeaders:
    def __init__(self, content_type):
        self._content_type = content_type

    def get_content_type(self):
        return self._content_type


class _FakeResponse:
    def __init__(self, data, content_type="application/pdf"):
        self._data = data
        self.headers = _FakeHeaders(content_type)

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_http_fetcher_retries_transient_errors(monkeypatch):
    responses = iter(
        [
            urllib.error.URLError("temporary"),
            urllib.error.HTTPError("https://x.test/a.pdf", 503, "busy", {}, None),
            _FakeResponse(PDF_BYTES),
        ]
    )
    attempts = []

    def fake_urlopen(request, timeout=None):
        attempts.append(request.full_url)
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    sleeps = []
    monkeypatch.setattr(crawler_mod.urllib.request, "urlopen", fake_urlopen)
    fetcher = HttpFetcher(timeout=5, retries=3, backoff=0.5, sleep=sleeps.append)

    result = fetcher.get("https://x.test/a.pdf")

    assert result.data == PDF_BYTES
    assert result.content_type == "application/pdf"
    assert len(attempts) == 3
    assert sleeps == [0.5, 1.0]


def test_http_fetcher_does_not_retry_404(monkeypatch):
    attempts = []

    def fake_urlopen(request, timeout=None):
        attempts.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 404, "missing", {}, None)

    sleeps = []
    monkeypatch.setattr(crawler_mod.urllib.request, "urlopen", fake_urlopen)
    fetcher = HttpFetcher(retries=3, backoff=1.0, sleep=sleeps.append)

    with pytest.raises(urllib.error.HTTPError):
        fetcher.get("https://x.test/missing.pdf")
    assert len(attempts) == 1
    assert sleeps == []


def test_http_fetcher_gives_up_after_retries(monkeypatch):
    attempts = []

    def fake_urlopen(request, timeout=None):
        attempts.append(request.full_url)
        raise urllib.error.URLError("offline")

    sleeps = []
    monkeypatch.setattr(crawler_mod.urllib.request, "urlopen", fake_urlopen)
    fetcher = HttpFetcher(retries=2, backoff=0.5, sleep=sleeps.append)

    with pytest.raises(urllib.error.URLError):
        fetcher.get("https://x.test/a.pdf")
    assert len(attempts) == 3
    assert sleeps == [0.5, 1.0]


# ------------------------------------------------------------- crawl worker
def _empty_summary():
    return {
        "site": "teletalk",
        "listings": 0,
        "downloaded": [],
        "duplicates": [],
        "existing": 0,
        "skipped": 0,
        "planned": [],
        "failed": [],
    }


def test_crawl_worker_run_once_uses_crawler_and_releases_lock(tmp_path, monkeypatch):
    calls = []

    class FakeCrawler:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def run(self, **kwargs):
            calls.append(("run", kwargs))
            return _empty_summary()

    monkeypatch.setattr(crawler_mod, "Crawler", FakeCrawler)
    state = tmp_path / "crawl-state.json"
    worker = CrawlWorker(
        site="teletalk",
        out_dir=tmp_path / "documents",
        interval=5,
        max_jobs=3,
        state_path=state,
    )

    summary = worker.run_once()

    assert summary["listings"] == 0
    assert calls[0][1]["state_path"] == state
    assert calls[1][1]["max_jobs"] == 3
    assert calls[1][1]["dry_run"] is False
    # The lock is released when the pass ends.
    other = CrawlWorker(site="teletalk", out_dir=tmp_path, state_path=state)
    other._acquire_lock()
    other._release_lock()


def test_crawl_worker_refuses_second_worker_on_same_state(tmp_path):
    state = tmp_path / "crawl-state.json"
    first = CrawlWorker(site="teletalk", out_dir=tmp_path, state_path=state)
    first._acquire_lock()
    try:
        second = CrawlWorker(site="teletalk", out_dir=tmp_path, state_path=state)
        with pytest.raises(RuntimeError, match="another crawl worker"):
            second.run_once()
    finally:
        first._release_lock()


def test_crawl_worker_run_forever_waits_interval_and_stops(tmp_path):
    worker = CrawlWorker(
        site="teletalk", out_dir=tmp_path, state_path=tmp_path / "state.json", interval=42
    )
    passes = []
    waits = []
    worker._run_pass = lambda: passes.append(1) or _empty_summary()
    worker._install_signal_handlers = lambda: None

    class StopEvent:
        def wait(self, timeout):
            waits.append(timeout)
            return True

    worker._stop = StopEvent()
    worker.run_forever()

    assert passes == [1]
    assert waits == [42.0]
    # Lock is released on exit.
    other = CrawlWorker(
        site="teletalk", out_dir=tmp_path, state_path=tmp_path / "state.json"
    )
    other._acquire_lock()
    other._release_lock()


def test_crawl_cli_loop_wires_crawl_worker(tmp_path, monkeypatch):
    seen = {}

    class FakeWorker:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def run_forever(self):
            seen["forever"] = True

    monkeypatch.setattr(crawler_mod, "CrawlWorker", FakeWorker)
    rc = cli.main(
        [
            "crawl",
            "--loop",
            "--interval",
            "15",
            "--max-jobs",
            "2",
            "--dry-run",
            "-o",
            str(tmp_path / "documents"),
        ]
    )

    assert rc == 0
    assert seen["forever"] is True
    assert seen["interval"] == 15.0
    assert seen["max_jobs"] == 2
    assert seen["dry_run"] is True
    assert seen["out_dir"] == tmp_path / "documents"
