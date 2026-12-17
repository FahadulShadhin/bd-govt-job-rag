"""Integration tests for the structured job-records layer.

Covers the seams added on top of the pure SQLite/router tests:
``retriever.index_document`` sync/backfill, ``vector_store.delete_document``
pruning, ``chat`` structured-vs-RAG routing, history clipping, and the
``jobrag jobs`` / ``jobrag rag`` CLI commands.  No ChromaDB, model weights,
network, or OCR is touched.
"""

from __future__ import annotations

import io
import json
import logging

import pytest

import jobrag.chat as chat_mod
import jobrag.cli as cli
import jobrag.jobs_db as jobs_db
import jobrag.retriever as rv
import jobrag.vector_store as vs
from jobrag.chat import Filters, Session
from jobrag.jobs_db import JobQuery, query_jobs, source_status, sync_jobs_db
from jobrag.llm import LLMConfig


def _bn(number: int) -> str:
    return str(number).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


def _record_chunk(
    source: str,
    page: int,
    post: str,
    vacancies: int,
    age: str,
    qualification: str,
    pay: str = "",
    *,
    fingerprint: str = "fp",
) -> dict:
    lines = [
        f"**পদের নাম:** {post}",
        f"**পদের সংখ্যা:** {_bn(vacancies)} টি",
        f"**শিক্ষাগত যোগ্যতা:** {qualification}",
    ]
    if pay:
        lines.append(f"**বেতন স্কেল:** {pay}")
    lines.append(f"**বয়সসীমা:** {age}")
    return {
        "text": "\n".join(lines),
        "meta": {
            "source_pdf": source,
            "page": page,
            "kind": "record",
            "fingerprint": fingerprint,
        },
    }


def _paragraph_chunk(
    source: str, text: str, *, page: int = 9, fingerprint: str = "fp"
) -> dict:
    return {
        "text": text,
        "meta": {
            "source_pdf": source,
            "page": page,
            "kind": "paragraph",
            "fingerprint": fingerprint,
        },
    }


def _seed_chunks() -> list[dict]:
    return [
        _paragraph_chunk("A", "Online application deadline: 31 December 2026"),
        _record_chunk(
            "A", 0, "Computer Operator", 4, "৩০ বৎসর",
            "Diploma in IT", "গ্রেড-১৩ ২৪,০০০-৫৮,০০০/-", fingerprint="fpA",
        ),
        _record_chunk(
            "A", 1, "Assistant Teacher", 2, "৩৫ বৎসর",
            "Bachelor degree", "গ্রেড-১১ ১২,৫০০-৩০,২৩০/-", fingerprint="fpA",
        ),
        _paragraph_chunk("B", "আবেদনের শেষ তারিখ: ০৫/০১/২০২৭"),
        _record_chunk(
            "B", 0, "কম্পিউটার অপারেটর", 10, "৩২ বৎসর",
            "স্নাতক ডিগ্রি", "গ্রেড-১৪ ২২,০০০-৫৩,০০০/-", fingerprint="fpB",
        ),
        _record_chunk(
            "B", 1, "সহকারী শিক্ষক", 5, "৩৫ বৎসর",
            "স্নাতক ও বিএড", "গ্রেড-১০ ১৬,০০০-৩৮,৬৪০/-", fingerprint="fpB",
        ),
    ]


def _write_output_document(tmp_path, fingerprint: str = "fp1"):
    """Write a minimal pages.json + meta.json with two structured records."""
    rows = (
        "<tr><td>০১</td><td>সহকারী শিক্ষক</td><td>০২ টি</td>"
        "<td>৩২ বৎসর</td><td>স্নাতক ডিগ্রি</td></tr>"
        "<tr><td>০২</td><td>কম্পিউটার অপারেটর</td><td>০৫ টি</td>"
        "<td>৩০ বৎসর</td><td>ডিপ্লোমা</td></tr>"
    )
    html = (
        "<table><tr><th>ক্র. নং</th><th>পদের নাম</th>"
        "<th>পদের সংখ্যা</th><th>বয়সসীমা</th>"
        f"<th>শিক্ষাগত যোগ্যতা</th></tr>{rows}</table>"
    )
    (tmp_path / "pages.json").write_text(json.dumps({
        "pages": [{
            "page": 0, "source": "ocr", "engine": "surya", "size": [10, 10],
            "blocks": [{"label": "Table", "reading_order": 0,
                        "bbox": [0, 0, 1, 1], "html": html}],
        }],
    }), encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps({
        "source": "/docs/circular.pdf", "fingerprint": fingerprint,
    }), encoding="utf-8")
    return tmp_path


def _fake_embed(texts, **kw):
    import numpy as np

    return np.zeros((len(texts), 384), dtype=np.float32)


# ------------------------------------------------------- retriever integration


def test_index_document_syncs_structured_rows_on_first_index(
    monkeypatch, tmp_path
):
    out_dir = _write_output_document(tmp_path)
    monkeypatch.setattr(rv, "document_status", lambda s: (0, ""))
    monkeypatch.setattr(rv, "embed", _fake_embed)
    monkeypatch.setattr(rv, "add_chunks", lambda chunks, emb: ["id"] * len(chunks))

    result = rv.index_document(out_dir)

    assert result["status"] == "indexed"
    assert result["chunks"] == 2
    rows = query_jobs()
    assert rows.db_ready and rows.count == 2
    assert {row["post_name"] for row in rows.rows} == {
        "সহকারী শিক্ষক", "কম্পিউটার অপারেটর"
    }
    assert {row["vacancies"] for row in rows.rows} == {2, 5}
    assert {row["age_max"] for row in rows.rows} == {32, 30}
    assert rows.source_count == 1
    assert all(row["source_pdf"] == "circular" for row in rows.rows)
    assert all(row["fingerprint"] == "fp1" for row in rows.rows)
    assert source_status("circular") == (2, "fp1", True)


def test_index_document_unchanged_backfills_missing_structured_db(
    monkeypatch, tmp_path
):
    from jobrag.chunking import chunk_document

    out_dir = _write_output_document(tmp_path)
    expected_chunks = len(chunk_document(out_dir / "pages.json"))
    monkeypatch.setattr(
        rv, "document_status", lambda s: (expected_chunks, "fp1")
    )
    monkeypatch.setattr(
        rv, "embed", lambda *a, **k: pytest.fail("must not re-embed")
    )
    monkeypatch.setattr(
        rv, "add_chunks", lambda *a, **k: pytest.fail("must not re-add")
    )

    result = rv.index_document(out_dir)

    assert result["status"] == "unchanged"
    assert result["embedded"] == 0
    rows = query_jobs()
    assert rows.count == 2
    assert source_status("circular") == (2, "fp1", True)

    # Once populated, another unchanged pass touches neither embeddings nor
    # the structured DB.
    monkeypatch.setattr(
        jobs_db, "sync_document_jobs_db",
        lambda *a, **k: pytest.fail("structured DB already up to date"),
    )
    again = rv.index_document(out_dir)
    assert again["status"] == "unchanged"


def test_index_document_backfills_when_structured_fingerprint_is_stale(
    monkeypatch, tmp_path
):
    from jobrag.chunking import chunk_document

    out_dir = _write_output_document(tmp_path)
    expected_chunks = len(chunk_document(out_dir / "pages.json"))
    # Seed the DB with one stale row for this source.
    jobs_db.sync_document_jobs_db(
        "circular",
        [_record_chunk(
            "circular", 0, "পুরনো পদ", 1, "৩২ বৎসর", "স্নাতক",
            fingerprint="old-fp",
        )],
    )
    assert source_status("circular") == (1, "old-fp", True)

    monkeypatch.setattr(
        rv, "document_status", lambda s: (expected_chunks, "fp1")
    )
    monkeypatch.setattr(
        rv, "embed", lambda *a, **k: pytest.fail("must not re-embed")
    )

    result = rv.index_document(out_dir)

    assert result["status"] == "unchanged"
    rows = query_jobs()
    assert {row["post_name"] for row in rows.rows} == {
        "সহকারী শিক্ষক", "কম্পিউটার অপারেটর"
    }
    assert source_status("circular") == (2, "fp1", True)


def test_index_document_survives_structured_db_failure(monkeypatch, tmp_path, caplog):
    out_dir = _write_output_document(tmp_path)
    monkeypatch.setattr(rv, "document_status", lambda s: (0, ""))
    monkeypatch.setattr(rv, "embed", _fake_embed)
    monkeypatch.setattr(rv, "add_chunks", lambda chunks, emb: ["id"] * len(chunks))
    monkeypatch.setattr(
        jobs_db, "sync_document_jobs_db",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")),
    )

    with caplog.at_level(logging.WARNING, logger="jobrag.retriever"):
        result = rv.index_document(out_dir)

    assert result["status"] == "indexed"
    assert result["chunks"] == 2
    assert any("Structured DB sync failed" in rec.message for rec in caplog.records)


def test_vector_store_delete_document_prunes_structured_rows(monkeypatch):
    sync_jobs_db(_seed_chunks())

    class FakeCollection:
        def __init__(self):
            self.deleted = None

        def get(self, where=None, include=None):
            assert where == {"source_pdf": "A"}
            return {"ids": ["a1", "a2", "a3"]}

        def delete(self, ids=None):
            self.deleted = list(ids)

    collection = FakeCollection()
    monkeypatch.setattr(vs, "_ensure_client", lambda: (object(), collection))

    removed = vs.delete_document("A")

    assert removed == 3
    assert collection.deleted == ["a1", "a2", "a3"]
    assert source_status("A") == (0, "", False)
    assert query_jobs().count == 2
    assert query_jobs(JobQuery(source_pdf="B")).count == 2


def test_vector_store_delete_document_warns_if_structured_prune_fails(
    monkeypatch, caplog
):
    class FakeCollection:
        def get(self, where=None, include=None):
            return {"ids": ["a1"]}

        def delete(self, ids=None):
            pass

    monkeypatch.setattr(vs, "_ensure_client", lambda: (object(), FakeCollection()))
    monkeypatch.setattr(
        jobs_db, "delete_source",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db locked")),
    )

    with caplog.at_level(logging.WARNING, logger="jobrag.vector_store"):
        assert vs.delete_document("A") == 1
    assert any("Could not prune structured rows" in rec.message for rec in caplog.records)


# --------------------------------------------------------------- chat integration


def _session_extractive(**kwargs) -> Session:
    return Session(config=LLMConfig(backend="extractive"), **kwargs)


def test_chat_fact_question_stays_on_rag_even_with_structured_db(monkeypatch):
    sync_jobs_db(_seed_chunks())
    hits = [{
        "document": "**পদের নাম:** কম্পিউটার অপারেটর\n**বয়সসীমা:** ১৮-৩০",
        "metadata": {"source_pdf": "NDR", "page": 0, "kind": "record"},
        "distance": 0.1,
    }]
    calls = []

    def fake_retrieve(query, **kw):
        calls.append(query)
        return hits

    monkeypatch.setattr(chat_mod, "retrieve", fake_retrieve)
    session = _session_extractive()
    out = io.StringIO()

    assert chat_mod.structured_for(
        session, "কম্পিউটার অপারেটর পদের বয়সসীমা কত?"
    ) is None
    answer = chat_mod.run_turn(
        session, "কম্পিউটার অপারেটর পদের বয়সসীমা কত?", out=out
    )

    assert calls == ["কম্পিউটার অপারেটর পদের বয়সসীমা কত?"]
    assert "কম্পিউটার অপারেটর" in answer
    assert session.last_hits == hits
    assert len(session.history) == 1


def test_chat_structured_list_skips_retrieval_and_records_all_hits(monkeypatch):
    sync_jobs_db(_seed_chunks())
    monkeypatch.setattr(
        chat_mod, "retrieve",
        lambda *a, **k: pytest.fail("structured query must not retrieve chunks"),
    )
    session = _session_extractive()
    out = io.StringIO()

    answer = chat_mod.run_turn(session, "সব পদ তালিকা দাও", out=out)

    assert "**4**টি মিলে যাওয়া জব রেকর্ড" in answer
    assert "[4]" in answer
    assert len(session.last_hits) == 4
    assert session.last_hits[0]["structured"] is True
    assert session.last_hits[0]["document"] == (
        query_jobs().rows[0]["raw_text"]
    )
    text = out.getvalue()
    assert "sources:" in text
    assert len(session.history) == 1
    assert session.history[0]["answer"] == answer
    assert "[4]" in session.history[0]["context"]


def test_chat_structured_aggregate_respects_session_filters(monkeypatch):
    sync_jobs_db(_seed_chunks())
    session = _session_extractive(
        filters=Filters(source="B", post="কম্পিউটার", max_age=34)
    )
    out = io.StringIO()

    answer = chat_mod.run_turn(session, "how many vacancies are there?", out=out)

    # Source B has two records (10 + 5 vacancies, ages 32 and 35); the source,
    # post and max-age filters leave only the 32-year-old operator row.
    assert "Total vacancies: **10**" in answer
    assert len(session.last_hits) == 1
    assert session.last_hits[0]["metadata"]["post_name"] == "কম্পিউটার অপারেটর"


def test_merge_filters_combines_router_and_ui_constraints():
    spec = JobQuery(post_contains="কম্পিউটার", max_age=35)
    merged = chat_mod._merge_filters(
        spec,
        Filters(source="B", post="অপারেটর", max_age=30),
    )
    assert merged.post_contains == "কম্পিউটার"
    assert merged.extra_post_contains == ["অপারেটর"]
    assert merged.source_pdf == "B"
    assert merged.max_age == 30
    # The router's original query object is not mutated.
    assert spec.extra_post_contains is None and spec.source_pdf is None
    assert spec.max_age == 35


def test_chat_structured_db_not_ready_message_and_no_history(monkeypatch):
    monkeypatch.setattr(
        chat_mod, "retrieve",
        lambda *a, **k: pytest.fail("structured intent must not fall back"),
    )
    session = _session_extractive()
    out = io.StringIO()

    answer = chat_mod.run_turn(session, "how many vacancies are there?", out=out)

    assert "not built yet" in answer
    assert "jobrag jobs sync" in answer
    assert session.last_hits == []
    assert session.history == []
    assert session.last_answer == answer


def test_history_context_hits_clips_prefix_but_keeps_full_hit_list():
    long_text = "**পদের নাম:** পদ\n**শিক্ষাগত যোগ্যতা:** " + "স্নাতক " * 120
    hits = [
        {
            "document": f"{long_text}\nrow-{i}",
            "metadata": {"source_pdf": "A", "page": i, "kind": "record"},
            "match": "structured",
        }
        for i in range(1, 31)
    ]

    clipped = chat_mod.history_context_hits(hits, max_tokens=250)

    assert clipped
    assert len(clipped) < len(hits)
    assert clipped == hits[: len(clipped)]
    assert chat_mod.history_context_hits(hits, max_tokens=0) == []
    assert chat_mod.history_context_hits([], max_tokens=100) == []
    # Even a single oversized hit is preserved instead of returning nothing.
    assert chat_mod.history_context_hits(hits[:1], max_tokens=5) == hits[:1]


def test_run_turn_stores_clipped_history_context_for_large_structured_list(
    monkeypatch,
):
    chunks = [
        _record_chunk(
            "A", i, f"পদ-{i:03d}", 1, "৩২ বৎসর",
            "স্নাতক ডিগ্রি " + ("বিস্তারিত যোগ্যতা " * 15),
        )
        for i in range(1, 26)
    ]
    sync_jobs_db(chunks)
    monkeypatch.setattr(
        chat_mod, "retrieve",
        lambda *a, **k: pytest.fail("structured query must not retrieve chunks"),
    )
    session = _session_extractive()

    answer = chat_mod.run_turn(session, "সব পদ তালিকা দাও", out=io.StringIO())

    assert len(session.last_hits) == 25
    assert "[25]" in answer
    assert len(session.history) == 1
    context = session.history[0]["context"]
    assert "[1]" in context
    assert "পদ-001" in context
    assert "পদ-025" not in context, "tail must be clipped out of history context"
    assert session.history[0]["answer"] == answer


# ---------------------------------------------------------------- CLI integration


def test_cli_jobs_sync_stats_query_and_list(monkeypatch, capsys):
    chunks = _seed_chunks()
    monkeypatch.setattr(vs, "load_chunks", lambda: chunks)

    assert cli.main(["jobs", "sync"]) == 0
    out = capsys.readouterr().out
    assert "synced 4 record(s) (4 complete) from 2 circular(s)" in out

    assert cli.main(["jobs", "stats"]) == 0
    out = capsys.readouterr().out
    assert "records     : 4" in out
    assert "complete    : 4" in out
    assert "circulars   : 2" in out

    assert cli.main(["jobs", "query", "how many vacancies are there?"]) == 0
    out = capsys.readouterr().out
    assert "Total vacancies: **21**" in out

    assert cli.main([
        "jobs", "list", "--post", "কম্পিউটার", "--json"
    ]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert rows[0]["post_name"] == "কম্পিউটার অপারেটর"
    assert rows[0]["vacancies"] == 10

    assert cli.main([
        "jobs", "list", "--min-salary", "24000",
        "--order", "salary_desc", "--limit", "1", "--json",
    ]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert rows[0]["post_name"] == "Computer Operator"
    assert rows[0]["salary_min"] == 24000


def test_cli_rag_uses_structured_path_and_filters(monkeypatch, capsys):
    sync_jobs_db(_seed_chunks())
    monkeypatch.setattr(
        vs, "count", lambda: pytest.fail("structured query must not read Chroma")
    )
    monkeypatch.setattr(
        rv, "retrieve",
        lambda *a, **k: pytest.fail("structured query must not retrieve chunks"),
    )

    assert cli.main([
        "rag", "how many vacancies are there?", "--source", "B"
    ]) == 0
    out = capsys.readouterr().out
    assert "Total vacancies: **15**" in out
    assert "sources:" in out
    assert "[2] B p.2" in out

    assert cli.main(["rag", "সব পদ তালিকা দাও", "--max-age", "32"]) == 0
    out = capsys.readouterr().out
    assert "কম্পিউটার অপারেটর" in out
    assert "সহকারী শিক্ষক" not in out


def test_cli_rag_fact_question_still_uses_rag(monkeypatch, capsys):
    sync_jobs_db(_seed_chunks())
    monkeypatch.setattr(vs, "count", lambda: 0)

    assert cli.main(["rag", "কম্পিউটার অপারেটর পদের বয়সসীমা কত?"]) == 2
    captured = capsys.readouterr()
    assert "index is empty" in captured.err
