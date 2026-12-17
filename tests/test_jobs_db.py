"""Pure tests for the structured job-records SQLite projection."""

from __future__ import annotations

import sqlite3

import pytest

from jobrag.jobs_db import (
    JobQuery,
    db_stats,
    delete_source,
    extract_age_max,
    extract_circular_age_max,
    extract_circular_facts,
    extract_record,
    find_dates,
    format_structured_answer,
    query_jobs,
    result_to_hits,
    source_status,
    sync_document_jobs_db,
    sync_jobs_db,
)


def _bn(number: int) -> str:
    return str(number).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


def _record(
    source: str,
    page: int,
    post: str,
    vacancies: int,
    age: str,
    qualification: str,
    pay: str,
    *,
    fingerprint: str = "fp",
    include_age: bool = True,
) -> dict:
    lines = [
        f"**পদের নাম:** {post}",
        f"**পদের সংখ্যা:** {_bn(vacancies)} টি",
        f"**শিক্ষাগত যোগ্যতা:** {qualification}",
    ]
    if pay:
        lines.append(f"**বেতন স্কেল:** {pay}")
    if include_age:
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


def _paragraph(source: str, text: str, *, fingerprint: str = "fp") -> dict:
    return {
        "text": text,
        "meta": {
            "source_pdf": source,
            "page": 9,
            "kind": "paragraph",
            "fingerprint": fingerprint,
        },
    }


# --------------------------------------------------------------- extraction

def test_extract_age_max_handles_ranges_bounds_and_bare_numbers():
    assert extract_age_max("১৮-৩২ বছর") == 32
    assert extract_age_max("18 থেকে 35 বছর") == 35
    assert extract_age_max("সর্বোচ্চ ৩৫ বৎসর") == 35
    assert extract_age_max("অনূর্ধ্ব ৩২ বছর") == 32
    assert extract_age_max("৩৫ বৎসর") == 35
    assert extract_age_max("") is None
    assert extract_age_max("ডিগ্রি") is None


def test_extract_circular_age_max_ignores_experience_years():
    assert extract_circular_age_max(
        ["শিক্ষাগত যোগ্যতা: ৩ বছরের ডিপ্লোমা এবং ৫ বছরের অভিজ্ঞতা।"]
    ) is None
    assert extract_circular_age_max(
        ["আবেদনকারীর বয়স ১৮-৩২ বছর।"]
    ) == 32
    assert extract_circular_age_max(
        ["বয়স (০৯/১১/২০২৬ তারিখে): ১৮ থেকে সর্বোচ্চ ৩২ বছর"]
    ) == 32
    assert extract_circular_age_max(
        ["আবেদনকারীর বয়স সর্বনিম্ন ১৮ (আঠারো) এবং সর্বোচ্চ ৩২ (বত্রিশ) বছর হতে হবে।"]
    ) == 32
    # An explicit range wins over a relaxation sentence with a higher cap.
    assert extract_circular_age_max(
        [
            "প্রার্থীর বয়সসীমা ১৮-৩২ বছর; প্রতিবন্ধীদের ক্ষেত্রে সর্বোচ্চ ৪০ বছর।"
        ]
    ) == 32
    assert extract_circular_age_max(
        ["The age limit is 18 to 32 years as on 1 December 2026."]
    ) == 32


def test_find_dates_supports_bangla_english_and_numeric_forms():
    assert [d[2] for d in find_dates("৩১/১২/২০২৬")] == ["2026-12-31"]
    assert [d[2] for d in find_dates("06/0১/২০২৭")] == ["2027-01-06"]
    assert [d[2] for d in find_dates("31 December 2026")] == ["2026-12-31"]
    assert [d[2] for d in find_dates("December 31, 2026")] == ["2026-12-31"]
    assert [d[2] for d in find_dates("2026-12-31")] == ["2026-12-31"]
    assert [d[2] for d in find_dates("٦ ডিসেম্বর ২০২৬".replace("٦", "৬"))] == [
        "2026-12-06"
    ]
    assert find_dates("31/02/2026") == []


def test_extract_circular_facts_deadline_fee_and_age():
    texts = [
        "(খ) ০৬/১২/২০২৬ তারিখ বিকাল ৪.০০ ঘটিকার মধ্যে আবেদনপত্র জমাদান "
        "অবশ্যই শেষ করতে হবে।",
        "পরীক্ষার ফি বাবদ ২০০/- (দুইশত) টাকা অফেরতযোগ্য।",
        "আবেদনকারীর বয়স ১৮-৩২ বছর হতে হবে।",
    ]
    facts = extract_circular_facts(texts)
    assert facts["deadline"] == "2026-12-06"
    assert facts["fee"] == 200
    assert facts["age_max"] == 32
    assert "শেষ করতে হবে" in facts["deadline_raw"]
    assert [d[2] for d in find_dates(facts["deadline_raw"])] == ["2026-12-06"]


def test_extract_circular_facts_repairs_deadline_year_with_start_date():
    texts = [
        "পত্র গ্রহণ শুরু হবে ১৭/১২/২০২৬ তারিখ সকাল ১০:০০টা হতে এবং "
        "শেষ হবে ১৬/০১/২০২৬ তারিখ বিকাল ৫:০০টা পর্যন্ত।"
    ]
    facts = extract_circular_facts(texts)
    assert facts["application_start"] == "2026-12-17"
    assert facts["deadline"] == "2027-01-16"


def test_extract_circular_facts_recovers_ocr_corrupted_deadline_label():
    texts = [
        "আদবেদির সময়সীমা ত্বিম্নরূপ: (ii) online-এ আদবেিপত্র জমাোদির "
        "রশষ তাত্ত্বরখ ও সময়: 06/0১/২০২৭ ত্ববকাল-০৫:০০ ঘটিকা।"
    ]
    facts = extract_circular_facts(texts)
    assert facts["deadline"] == "2027-01-06"


def test_extract_record_captures_every_structured_field():
    chunk = _record(
        "A",
        1,
        "কম্পিউটার অপারেটর",
        4,
        "১৮-৩২ বছর",
        "স্নাতক ডিগ্রি",
        "গ্রেড-১৩ ২৪,০০০-৫৮,০০০/-",
        fingerprint="fp1",
    )
    circular = {"deadline": "2026-12-31", "deadline_raw": "শেষ তারিখ ৩১/১২/২০২৬"}
    row = extract_record("cid-1", chunk["text"], chunk["meta"], circular)
    assert row["id"] == "cid-1"
    assert row["source_pdf"] == "A"
    assert row["page"] == 1
    assert row["post_name"] == "কম্পিউটার অপারেটর"
    assert row["vacancies"] == 4
    assert row["age_max"] == 32
    assert row["qualification"] == "স্নাতক ডিগ্রি"
    assert row["salary_min"] == 24000
    assert row["salary_max"] == 58000
    assert row["grade"] == 13
    assert row["deadline"] == "2026-12-31"
    assert row["raw_text"] == chunk["text"]
    assert row["has_fields"] == 1
    assert row["fingerprint"] == "fp1"


def test_extract_record_cleans_salary_from_post_name_and_ignores_qualification_ranges():
    text = (
        "**পদের নাম:** অফিস সহকারী ২১৯০০-৫২৯০০/- (গ্রেড-১৬)\n"
        "**পদের সংখ্যা:** ০২ টি\n"
        "**শিক্ষাগত যোগ্যতা:** ২০১৯-২০২৩ সালে স্নাতক ডিগ্রি"
    )
    meta = {"source_pdf": "B", "page": 0, "kind": "record", "fingerprint": "fp"}
    row = extract_record("cid-2", text, meta, {"age_max": 32})
    assert row["post_name"] == "অফিস সহকারী"
    # A pay range packed into the post-name cell is real pay data...
    assert row["salary_min"] == 21900
    assert row["salary_max"] == 52900
    assert row["grade"] == 16
    assert row["age_max"] == 32, "circular-level age fallback applies"

    # ...while year ranges in other columns must never look like salary.
    no_pay = (
        "**পদের নাম:** অফিস সহকারী\n"
        "**পদের সংখ্যা:** ০২ টি\n"
        "**শিক্ষাগত যোগ্যতা:** ২০১৯-২০২৩ সালে স্নাতক ডিগ্রি"
    )
    row = extract_record("cid-3", no_pay, meta, {})
    assert row["salary_min"] is None
    assert row["salary_max"] is None


# --------------------------------------------------------------- sync/query

@pytest.fixture
def seeded_db(tmp_path):
    db_path = tmp_path / "jobs.sqlite"
    chunks = [
        _paragraph("A", "Online application deadline: 31 December 2026"),
        _record(
            "A", 0, "Computer Operator", 4, "৩০ বৎসর",
            "Diploma in IT", "গ্রেড-১৩ ২৪,০০০-৫৮,০০০/-",
            fingerprint="fpA",
        ),
        _record(
            "A", 1, "Assistant Teacher", 2, "৩৫ বৎসর",
            "Bachelor degree", "গ্রেড-১১ ১২,৫০০-৩০,২৩০/-",
            fingerprint="fpA",
        ),
        _paragraph("B", "আবেদনের শেষ তারিখ: ০৫/০১/২০২৭"),
        _record(
            "B", 0, "কম্পিউটার অপারেটর", 10, "৩২ বৎসর",
            "স্নাতক ডিগ্রি", "গ্রেড-১৪ ২২,০০০-৫৩,০০০/-",
            fingerprint="fpB",
        ),
        _record(
            "B", 1, "সহকারী শিক্ষক", 5, "৩৫ বৎসর",
            "স্নাতক ও বিএড", "গ্রেড-১০ ১৬,০০০-৩৮,৬৪০/-",
            fingerprint="fpB",
        ),
    ]
    stats = sync_jobs_db(chunks, db_path=db_path)
    assert stats == {
        "sources": 2, "circulars": 2, "records": 4, "with_fields": 4,
    }
    return db_path


def test_sync_jobs_db_records_circular_facts(seeded_db):
    conn = sqlite3.connect(seeded_db)
    conn.row_factory = sqlite3.Row
    rows = {
        row["source_pdf"]: dict(row)
        for row in conn.execute("SELECT * FROM circulars")
    }
    conn.close()
    assert rows["A"]["deadline"] == "2026-12-31"
    assert rows["A"]["record_count"] == 2
    assert rows["B"]["deadline"] == "2027-01-05"
    assert rows["B"]["record_count"] == 2


def test_query_jobs_returns_all_rows_and_filters(seeded_db):
    all_rows = query_jobs(db_path=seeded_db)
    assert all_rows.count == 4
    assert all_rows.total_vacancies == 21
    assert all_rows.source_count == 2
    assert all_rows.db_ready

    assert query_jobs(
        JobQuery(post_contains="কম্পিউটার"), db_path=seeded_db
    ).count == 1
    assert query_jobs(
        JobQuery(post_contains="operator"), db_path=seeded_db
    ).count == 1
    assert query_jobs(
        JobQuery(extra_post_contains=["কম্পিউটার", "শিক্ষক"]),
        db_path=seeded_db,
    ).count == 0
    assert query_jobs(
        JobQuery(post_contains="কম্পিউটার", extra_post_contains=["শিক্ষক"]),
        db_path=seeded_db,
    ).count == 0

    qualification = JobQuery(
        qualification_contains="স্নাতক",
        qualification_terms=["স্নাতক", "bachelor"],
    )
    assert query_jobs(qualification, db_path=seeded_db).count == 3

    assert query_jobs(
        JobQuery(min_salary=20000), db_path=seeded_db
    ).count == 2
    assert query_jobs(
        JobQuery(max_salary=40000), db_path=seeded_db
    ).count == 2
    assert query_jobs(JobQuery(min_age=32), db_path=seeded_db).count == 3
    assert query_jobs(JobQuery(max_age=30), db_path=seeded_db).count == 1
    assert query_jobs(JobQuery(min_vacancies=4), db_path=seeded_db).count == 3
    assert query_jobs(JobQuery(max_vacancies=4), db_path=seeded_db).count == 2
    assert query_jobs(
        JobQuery(deadline_before="2026-12-31"), db_path=seeded_db
    ).count == 2
    assert query_jobs(
        JobQuery(deadline_after="2027-01-01"), db_path=seeded_db
    ).count == 2
    assert query_jobs(
        JobQuery(source_pdf="B"), db_path=seeded_db
    ).count == 2


def test_query_jobs_aggregates_ordering_and_limit(seeded_db):
    total = query_jobs(aggregate="sum_vacancies", db_path=seeded_db)
    assert total.aggregate == "sum_vacancies"
    assert total.total_vacancies == 21
    assert total.count == 4

    filtered_total = query_jobs(
        JobQuery(post_contains="কম্পিউটার"), aggregate="sum_vacancies",
        db_path=seeded_db,
    )
    assert filtered_total.total_vacancies == 10
    assert filtered_total.count == 1

    counted = query_jobs(
        JobQuery(min_salary=20000), aggregate="count", db_path=seeded_db
    )
    assert counted.aggregate == "count"
    assert counted.count == 2

    # Aggregates ignore a rendering limit; lists honour it.
    limited_total = query_jobs(
        JobQuery(limit=1), aggregate="sum_vacancies", db_path=seeded_db
    )
    assert limited_total.total_vacancies == 21
    assert query_jobs(
        JobQuery(limit=2, order="salary_desc"), db_path=seeded_db
    ).count == 2
    assert query_jobs(
        JobQuery(order="salary_desc"), db_path=seeded_db
    ).rows[0]["post_name"] == "Computer Operator"
    assert query_jobs(
        JobQuery(order="vacancies_desc"), db_path=seeded_db
    ).rows[0]["vacancies"] == 10
    assert query_jobs(
        JobQuery(order="age_asc"), db_path=seeded_db
    ).rows[0]["age_max"] == 30


def test_query_jobs_missing_or_empty_db_is_not_ready(tmp_path):
    missing = query_jobs(db_path=tmp_path / "absent.sqlite")
    assert missing.db_ready is False
    assert missing.rows == []

    empty_path = tmp_path / "empty.sqlite"
    sync_jobs_db([], db_path=empty_path)
    assert query_jobs(db_path=empty_path).db_ready is False


def test_sync_document_jobs_db_replaces_one_source_and_delete_prunes(
    tmp_path, seeded_db
):
    # Add/replace only source B with a single record.
    replacement = [
        _paragraph("B", "আবেদনের শেষ তারিখ: ১০/০১/২০২৭", fingerprint="fpB2"),
        _record(
            "B", 0, "নতুন পদ", 3, "৩০ বৎসর",
            "স্নাতক", "গ্রেড-১৪ ২৫,০০০-৫৫,০০০/-",
            fingerprint="fpB2",
        ),
    ]
    stats = sync_document_jobs_db("B", replacement, db_path=seeded_db)
    assert stats == {"records": 1, "with_fields": 1}

    remaining = query_jobs(db_path=seeded_db)
    assert remaining.count == 3
    assert remaining.source_count == 2
    b_rows = query_jobs(JobQuery(source_pdf="B"), db_path=seeded_db)
    assert [row["post_name"] for row in b_rows.rows] == ["নতুন পদ"]

    count, fingerprint, populated = source_status("B", db_path=seeded_db)
    assert (count, fingerprint, populated) == (1, "fpB2", True)
    assert source_status("missing", db_path=seeded_db) == (0, "", False)

    assert delete_source("B", db_path=seeded_db) == 1
    assert query_jobs(JobQuery(source_pdf="B"), db_path=seeded_db).count == 0
    assert source_status("B", db_path=seeded_db) == (0, "", False)
    # Deleting a missing source is a no-op.
    assert delete_source("B", db_path=seeded_db) == 0


def test_db_stats_reports_counts(seeded_db, tmp_path):
    stats = db_stats(seeded_db)
    assert stats["records"] == 4
    assert stats["complete"] == 4
    assert stats["circulars"] == 2
    assert stats["with_deadline"] == 4
    assert db_stats(tmp_path / "missing.sqlite") == {
        "records": 0, "complete": 0, "circulars": 0, "with_deadline": 0,
    }


def test_incomplete_records_are_kept_but_excluded_from_queries(tmp_path):
    db_path = tmp_path / "jobs.sqlite"
    chunks = [
        _record("A", 0, "সহকারী শিক্ষক", 2, "৩২ বৎসর", "স্নাতক", ""),
        # Missing a post name -> not a complete posting.
        {
            "text": "**পদের সংখ্যা:** ০২ টি\n**শিক্ষাগত যোগ্যতা:** স্নাতক",
            "meta": {"source_pdf": "A", "page": 1, "kind": "record"},
        },
    ]
    stats = sync_jobs_db(chunks, db_path=db_path)
    assert stats["records"] == 2 and stats["with_fields"] == 1
    assert db_stats(db_path)["complete"] == 1
    result = query_jobs(db_path=db_path)
    assert result.count == 1
    assert result.rows[0]["post_name"] == "সহকারী শিক্ষক"


# ------------------------------------------------------- hits + formatting

def test_result_to_hits_and_structured_answer_formatting(seeded_db):
    result = query_jobs(db_path=seeded_db)
    hits = result_to_hits(result)
    assert len(hits) == 4
    assert hits[0]["document"] == result.rows[0]["raw_text"]
    assert hits[0]["metadata"]["source_pdf"] == result.rows[0]["source_pdf"]
    assert hits[0]["metadata"]["page"] == result.rows[0]["page"]
    assert hits[0]["metadata"]["post_name"] == result.rows[0]["post_name"]
    assert hits[0]["match"] == "structured"

    bangla_list = format_structured_answer("সব পদ তালিকা দাও", result)
    assert "**4**টি মিলে যাওয়া জব রেকর্ড" in bangla_list
    assert "[1]" in bangla_list and "[4]" in bangla_list
    assert "মোট শূন্যপদ (তালিকাভুক্ত): **21**" in bangla_list

    english_list = format_structured_answer("list all posts", result)
    assert "Found **4** matching job record(s)" in english_list
    assert "Total vacancies (listed): **21**" in english_list

    total = query_jobs(aggregate="sum_vacancies", db_path=seeded_db)
    assert "মোট শূন্যপদ: **21**" in format_structured_answer("মোট শূন্যপদ কত?", total)
    assert "Total vacancies: **21**" in format_structured_answer(
        "how many vacancies?", total
    )

    count = query_jobs(
        JobQuery(post_contains="কম্পিউটার"), aggregate="count", db_path=seeded_db
    )
    assert "মোট **1**টি" in format_structured_answer("কতটি পদ?", count)
    assert "Matched **1** job record(s)" in format_structured_answer(
        "how many records?", count
    )

    none = query_jobs(JobQuery(post_contains="নেই"), db_path=seeded_db)
    none_msg = format_structured_answer("সব পদ তালিকা দাও", none)
    assert "কোনো সম্পূর্ণ জব রেকর্ড পাওয়া যায়নি" in none_msg
    assert "post ~ নেই" in none_msg
    assert "No complete job records" in format_structured_answer(
        "list all posts", none
    )

    not_ready = query_jobs(db_path=seeded_db.parent / "missing.sqlite")
    assert "jobrag jobs sync" in format_structured_answer(
        "সব পদ তালিকা দাও", not_ready
    )
    assert "not built yet" in format_structured_answer("list all posts", not_ready)
