"""Progress bar behaviour -- no TTY, no OCR, no model weights."""

from __future__ import annotations

import io
from types import SimpleNamespace

from jobrag.progress import progress_bar, progress_enabled


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_enabled_on_an_interactive_stderr(monkeypatch):
    monkeypatch.delenv("JOBRAG_NO_PROGRESS", raising=False)
    monkeypatch.setattr("jobrag.progress.sys", SimpleNamespace(stderr=_Tty()))
    assert progress_enabled() is True


def test_disabled_off_tty(monkeypatch):
    monkeypatch.delenv("JOBRAG_NO_PROGRESS", raising=False)
    monkeypatch.setattr(
        "jobrag.progress.sys", SimpleNamespace(stderr=io.StringIO())
    )
    assert progress_enabled() is False


def test_disabled_by_flag_or_env(monkeypatch):
    monkeypatch.setenv("JOBRAG_NO_PROGRESS", "1")
    assert progress_enabled() is False
    monkeypatch.delenv("JOBRAG_NO_PROGRESS")
    assert progress_enabled(no_progress=True) is False


def test_bar_renders_progress_to_its_stream():
    buf = io.StringIO()
    with progress_bar(total=4, desc="doc.pdf", enabled=True, file=buf) as bar:
        bar.update(3)
        assert bar.n == 3
    out = buf.getvalue()
    assert "doc.pdf" in out
    assert "3/4" in out


def test_disabled_bar_is_silent_and_does_not_raise():
    buf = io.StringIO()
    with progress_bar(total=4, desc="doc.pdf", enabled=False, file=buf) as bar:
        bar.update(4)
        bar.update(-1)  # reconciliation may overshoot; must stay harmless
    assert buf.getvalue() == ""


def test_page_ticks_report_each_completed_page():
    """Surya's lazy ``from tqdm import tqdm`` must resolve to our ticker."""
    from jobrag.ocr.surya_engine import _page_ticks

    ticks: list[int] = []

    def fake_surya_batch() -> None:
        from tqdm import tqdm  # the same lazy import surya does

        for _ in tqdm(range(3), total=3):
            pass

    with _page_ticks(lambda: ticks.append(1)):
        fake_surya_batch()
    assert ticks == [1, 1, 1]


def test_page_ticks_silence_suryas_inner_bar():
    """The inner bar must not fight the outer one over the terminal."""
    from jobrag.ocr.surya_engine import _page_ticks

    buf = io.StringIO()

    def fake_surya_batch() -> None:
        from tqdm import tqdm

        for _ in tqdm(range(3), total=3, file=buf):
            pass

    with _page_ticks(lambda: None):
        fake_surya_batch()
    assert buf.getvalue() == ""


def test_page_ticks_absent_when_no_callback():
    """Without a callback the patch is skipped entirely (no tqdm swap)."""
    from jobrag.ocr.surya_engine import _page_ticks

    buf = io.StringIO()
    with _page_ticks(None):
        from tqdm import tqdm

        for _ in tqdm(range(2), total=2, file=buf):
            pass
    assert "2/2" in buf.getvalue()  # inner bar untouched
