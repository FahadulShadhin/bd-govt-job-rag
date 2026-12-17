"""Shared pytest fixtures.

Keep every test away from the user's real structured job DB
(``~/.cache/jobrag/jobs.sqlite``).  Tests that exercise structured indexing
or querying can still point ``JOBRAG_JOBS_DB`` at a file under ``tmp_path``
(or pass an explicit ``db_path=``); the autouse fixture guarantees no test
leaves rows behind in the real cache.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_jobs_db(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBRAG_JOBS_DB", str(tmp_path / "jobs.sqlite"))
