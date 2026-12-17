"""Tests for the background watcher (``jobrag watch``).

The OCR pipeline and the indexer are faked: these tests exercise change
detection, the state file, retry backoff and locking.  Extracting real PDFs
and loading embedding weights would make the suite slow and flaky.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from jobrag import watch as watch_mod
from jobrag.config import OcrConfig
from jobrag.pipeline import DocumentResult


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _pdf(path: Path, content: bytes = b"%PDF-1.4 test") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _fake_process(pdf, out_root="output", config=None) -> DocumentResult:
    """Write the minimum artefacts the watcher checks for."""
    out_dir = Path(out_root) / Path(pdf).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pages.json").write_text("{}", encoding="utf-8")
    (out_dir / "meta.json").write_text("{}", encoding="utf-8")
    return DocumentResult(
        source=Path(pdf),
        out_dir=out_dir,
        pages=1,
        ocr_pages=0,
        text_pages=1,
        seconds=0.01,
        engine=config.engine if config is not None else "surya",
    )


@pytest.fixture
def pipeline(monkeypatch):
    calls = {"process": [], "index": [], "delete": []}

    def process(pdf, out_root="output", config=None):
        calls["process"].append(Path(pdf))
        return _fake_process(pdf, out_root, config)

    def index(out_root="output", table_style="records", force=False):
        calls["index"].append(Path(out_root))
        return {
            "documents": 1,
            "chunks": 1,
            "embedded": 1,
            "unchanged": 0,
            "skipped": [],
        }

    def delete(stem):
        calls["delete"].append(stem)
        return 3

    monkeypatch.setattr(watch_mod, "process_pdf", process)
    monkeypatch.setattr(watch_mod, "build_index", index)
    monkeypatch.setattr(watch_mod, "delete_document", delete)
    return calls


def _watcher(tmp_path: Path, **kwargs) -> watch_mod.Watcher:
    params = dict(
        paths=[tmp_path / "documents"],
        out_root=tmp_path / "output",
        state_path=tmp_path / "state.json",
        interval=1,
        settle=0,
        config=OcrConfig(),
    )
    params.setdefault("delete_grace", 0)
    params.update(kwargs)
    return watch_mod.Watcher(**params)


def _state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------

def test_new_pdf_is_processed_and_indexed(tmp_path, pipeline):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")

    summary = _watcher(tmp_path).run_once()

    assert summary["scanned"] == 1
    assert [r.source.name for r in summary["processed"]] == ["a.pdf"]
    assert summary["failed"] == []
    assert pipeline["process"] == [pdf]
    assert pipeline["index"], "the index is refreshed after OCR"

    entry = _state(tmp_path)["documents"][str(pdf.resolve())]
    assert entry["size"] == pdf.stat().st_size
    assert "retry_at" not in entry


def test_unchanged_pdf_is_not_reprocessed(tmp_path, pipeline):
    _pdf(tmp_path / "documents" / "a.pdf")
    _watcher(tmp_path).run_once()
    before = len(pipeline["process"])

    summary = _watcher(tmp_path).run_once()

    assert len(pipeline["process"]) == before
    assert summary["processed"] == []


def test_changed_file_is_reprocessed(tmp_path, pipeline):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    _watcher(tmp_path).run_once()

    pdf.write_bytes(b"%PDF-1.4 different content, different size")
    summary = _watcher(tmp_path).run_once()

    assert [r.source.name for r in summary["processed"]] == ["a.pdf"]
    assert len(pipeline["process"]) == 2


def test_missing_output_is_rebuilt_without_a_file_change(tmp_path, pipeline):
    _pdf(tmp_path / "documents" / "a.pdf")
    _watcher(tmp_path).run_once()
    (tmp_path / "output" / "a" / "pages.json").unlink()

    summary = _watcher(tmp_path).run_once()

    assert len(summary["processed"]) == 1
    assert len(pipeline["process"]) == 2


def test_new_file_waits_for_settle_before_processing(tmp_path, pipeline):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    watcher = _watcher(tmp_path, settle=60)

    watcher._tick(immediate=False, reconcile=False)
    assert pipeline["process"] == [], "a just-appeared file is left to settle"

    # Pretend it has been seen long enough; the next scan processes it.
    watcher._pending[str(pdf.resolve())]["first_seen"] -= 120
    watcher._tick(immediate=False, reconcile=False)
    assert len(pipeline["process"]) == 1


# ---------------------------------------------------------------------
# Deleted files
# ---------------------------------------------------------------------

def test_deleted_pdf_is_pruned_after_grace(tmp_path, pipeline):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    key = str(pdf.resolve())
    _watcher(tmp_path).run_once()
    out_dir = tmp_path / "output" / "a"
    assert out_dir.is_dir()

    pdf.unlink()
    watcher = _watcher(tmp_path, delete_grace=60)

    first = watcher._tick(immediate=False, reconcile=False)
    assert first["removed"] == []
    assert out_dir.is_dir(), "still inside the grace period"
    assert watcher._state["documents"][key]["missing_since"] > 0
    assert pipeline["delete"] == []

    # Pretend it has been missing long enough; the next scan prunes it.
    watcher._state["documents"][key]["missing_since"] -= 120
    second = watcher._tick(immediate=False, reconcile=False)

    assert [(p.name, n) for p, n in second["removed"]] == [("a.pdf", 3)]
    assert not out_dir.exists(), "output must go, or build_index would re-add it"
    assert key not in _state(tmp_path)["documents"]
    assert pipeline["delete"] == ["a"]


def test_deleted_pdf_is_pruned_immediately_by_once(tmp_path, pipeline):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    _watcher(tmp_path).run_once()
    pdf.unlink()

    summary = _watcher(tmp_path).run_once()

    assert [(p.name, n) for p, n in summary["removed"]] == [("a.pdf", 3)]
    assert not (tmp_path / "output" / "a").exists()
    assert pipeline["delete"] == ["a"]
    assert _state(tmp_path)["documents"] == {}


def test_missing_watched_directory_does_not_prune_state(tmp_path, pipeline):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    key = str(pdf.resolve())
    out_dir = tmp_path / "output" / "a"
    _watcher(tmp_path).run_once()

    import shutil

    shutil.rmtree(tmp_path / "documents")
    summary = _watcher(tmp_path).run_once()

    assert summary["removed"] == []
    assert pipeline["delete"] == []
    assert out_dir.is_dir()
    assert key in _state(tmp_path)["documents"]


def test_returning_file_clears_the_deletion_grace(tmp_path, pipeline):
    import os

    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    _watcher(tmp_path).run_once()
    key = str(pdf.resolve())
    original_ns = pdf.stat().st_mtime_ns
    content = pdf.read_bytes()

    pdf.unlink()
    watcher = _watcher(tmp_path, delete_grace=60)
    watcher._tick(immediate=False, reconcile=False)
    assert "missing_since" in watcher._state["documents"][key]

    # The same bytes come back with the same mtime: nothing to reprocess,
    # and the pending deletion is cancelled.
    pdf.write_bytes(content)
    os.utime(pdf, ns=(original_ns, original_ns))
    summary = watcher._tick(immediate=False, reconcile=False)

    assert summary["removed"] == []
    assert "missing_since" not in _state(tmp_path)["documents"][key]
    assert (tmp_path / "output" / "a").is_dir()
    assert pipeline["delete"] == []


def test_failed_index_deletion_is_retried(tmp_path, pipeline, monkeypatch):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    key = str(pdf.resolve())
    _watcher(tmp_path).run_once()
    pdf.unlink()

    attempts = {"n": 0}

    def flaky_delete(stem):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("ChromaDB busy")
        return 3

    monkeypatch.setattr(watch_mod, "delete_document", flaky_delete)
    watcher = _watcher(tmp_path)

    first = watcher._tick(immediate=False, reconcile=False)
    assert first["removed"] == []
    assert key in watcher._state["documents"]

    second = watcher._tick(immediate=False, reconcile=False)
    assert [(p.name, n) for p, n in second["removed"]] == [("a.pdf", 3)]
    assert key not in watcher._state["documents"]
    assert attempts["n"] == 2


def test_duplicate_stem_keeps_shared_output_when_one_copy_vanishes(tmp_path, pipeline):
    first = _pdf(tmp_path / "documents" / "a" / "x.pdf")
    second = _pdf(tmp_path / "documents" / "b" / "x.pdf", b"%PDF-1.4 other")
    watcher = _watcher(tmp_path, recursive=True)
    watcher.run_once()
    out_dir = tmp_path / "output" / "x"
    assert out_dir.is_dir()

    first.unlink()
    summary = _watcher(tmp_path, recursive=True, delete_grace=0).run_once()

    assert summary["removed"] == []
    assert pipeline["delete"] == []
    assert out_dir.is_dir()
    assert str(first.resolve()) not in _state(tmp_path)["documents"]
    assert str(second.resolve()) in _state(tmp_path)["documents"]


# ---------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------

def test_failed_pdf_backs_off_then_retries(tmp_path, pipeline, monkeypatch):
    pdf = _pdf(tmp_path / "documents" / "a.pdf")
    key = str(pdf.resolve())

    def boom(*args, **kwargs):
        raise RuntimeError("nothing extracted")

    monkeypatch.setattr(watch_mod, "process_pdf", boom)

    summary = _watcher(tmp_path).run_once()
    assert summary["failed"]
    assert "nothing extracted" in summary["failed"][0][1]

    entry = _state(tmp_path)["documents"][key]
    assert entry["attempts"] == 1
    assert entry["retry_at"] > time.time()
    assert "nothing extracted" in entry["last_error"]

    # Still backing off: no new attempt yet.
    monkeypatch.setattr(watch_mod, "process_pdf", _fake_process)
    _watcher(tmp_path).run_once()
    assert _state(tmp_path)["documents"][key]["attempts"] == 1

    # Backoff elapsed; the retry succeeds and clears the failure bookkeeping.
    state = _state(tmp_path)
    state["documents"][key]["retry_at"] = 0
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")

    summary = _watcher(tmp_path).run_once()
    assert [r.source.name for r in summary["processed"]] == ["a.pdf"]
    entry = _state(tmp_path)["documents"][key]
    assert "retry_at" not in entry
    assert "attempts" not in entry


def test_index_failure_is_reported_and_retried(tmp_path, pipeline, monkeypatch):
    _pdf(tmp_path / "documents" / "a.pdf")
    attempts = {"n": 0}

    def flaky_index(out_root="output", table_style="records", force=False):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("embedding model unavailable")
        return {
            "documents": 1,
            "chunks": 1,
            "embedded": 1,
            "unchanged": 0,
            "skipped": [],
        }

    monkeypatch.setattr(watch_mod, "build_index", flaky_index)
    watcher = _watcher(tmp_path)

    first = watcher.run_once()
    assert first["indexed"] is None
    assert "embedding model unavailable" in first["index_error"]

    # No file changed, but the failed index refresh is retried on the next scan.
    second = watcher._tick(immediate=False, reconcile=False)
    assert second["indexed"] is not None
    assert second["index_error"] is None
    assert attempts["n"] == 2


# ---------------------------------------------------------------------
# Configuration and process housekeeping
# ---------------------------------------------------------------------

def test_changed_extraction_settings_force_a_reprocessing(tmp_path, pipeline, monkeypatch):
    _pdf(tmp_path / "documents" / "a.pdf")
    _watcher(tmp_path).run_once()

    forced = []

    def process(pdf, out_root="output", config=None):
        forced.append(config.force)
        return _fake_process(pdf, out_root, config)

    monkeypatch.setattr(watch_mod, "process_pdf", process)
    _watcher(tmp_path, config=OcrConfig(table_style="markdown")).run_once()

    assert forced == [True], "new engine/DPI/table style must invalidate old output"


def test_two_watchers_cannot_share_the_state_file(tmp_path, pipeline):
    _pdf(tmp_path / "documents" / "a.pdf")
    first = _watcher(tmp_path)
    first._acquire_lock()
    try:
        second = _watcher(tmp_path)
        with pytest.raises(RuntimeError, match="already running"):
            second.run_once()
    finally:
        first._release_lock()


def test_recursive_scan_finds_nested_pdfs(tmp_path):
    _pdf(tmp_path / "documents" / "nested" / "a.pdf")
    _pdf(tmp_path / "documents" / "b.pdf")

    flat = _watcher(tmp_path).scan()
    nested = _watcher(tmp_path, recursive=True).scan()

    assert [p.name for p in flat] == ["b.pdf"]
    assert sorted(p.name for p in nested) == ["a.pdf", "b.pdf"]


# ---------------------------------------------------------------------
# Crawling integration
# ---------------------------------------------------------------------

def test_watch_crawls_new_pdfs_into_the_watched_folder(tmp_path, pipeline, monkeypatch):
    calls = []

    class FakeCrawler:
        def __init__(self, site, out_dir, delay=0.0, state_path=None, **kwargs):
            calls.append({"site": site, "out_dir": Path(out_dir), "state_path": state_path})

        def run(self, max_pages=None, max_jobs=None, dry_run=False, refresh=False):
            pdf = _pdf(Path(calls[-1]["out_dir"]) / "advertisement-999.pdf")
            return {
                "site": "teletalk",
                "listings": 1,
                "downloaded": [pdf],
                "existing": 0,
                "skipped": 0,
                "planned": [],
                "failed": [],
            }

    monkeypatch.setattr(watch_mod, "Crawler", FakeCrawler)
    watcher = _watcher(tmp_path, crawl_site="teletalk", crawl_max_pages=2)

    summary = watcher.run_once()

    assert calls[0]["site"] == "teletalk"
    assert calls[0]["out_dir"] == tmp_path / "documents"
    assert summary["crawled"]["listings"] == 1
    assert [r.source.name for r in summary["processed"]] == ["advertisement-999.pdf"]
    assert pipeline["process"] == [tmp_path / "documents" / "advertisement-999.pdf"]


def test_watch_crawl_respects_interval_and_survives_failures(tmp_path, pipeline, monkeypatch):
    calls = []

    class CountingCrawler:
        def __init__(self, **kwargs):
            pass

        def run(self, max_pages=None, max_jobs=None, dry_run=False, refresh=False):
            calls.append("crawl")
            return {
                "site": "teletalk", "listings": 0, "downloaded": [],
                "existing": 0, "skipped": 0, "planned": [], "failed": [],
            }

    monkeypatch.setattr(watch_mod, "Crawler", CountingCrawler)
    watcher = _watcher(tmp_path, crawl_site="teletalk", crawl_interval=3600)
    watcher.run_once()
    watcher._tick(immediate=False, reconcile=False)
    assert calls == ["crawl"], "the daemon does not crawl on every scan"

    watcher._last_crawl = 0  # force the interval to elapse
    watcher._tick(immediate=False, reconcile=False)
    assert calls == ["crawl", "crawl"]

    class OfflineCrawler:
        def __init__(self, **kwargs):
            pass

        def run(self, *args, **kwargs):
            raise RuntimeError("site offline")

    _pdf(tmp_path / "documents" / "a.pdf")
    monkeypatch.setattr(watch_mod, "Crawler", OfflineCrawler)
    failing = _watcher(tmp_path, crawl_site="teletalk")
    summary = failing.run_once()
    assert summary["crawled"]["error"] == "site offline"
    assert [r.source.name for r in summary["processed"]] == ["a.pdf"]


def test_watch_rejects_unknown_crawl_site(tmp_path):
    with pytest.raises(ValueError):
        _watcher(tmp_path, crawl_site="nope")
