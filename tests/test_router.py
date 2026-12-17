"""Deterministic query-router tests (structured DB vs hybrid RAG)."""

from __future__ import annotations

import pytest

from jobrag.router import route_query


@pytest.mark.parametrize(
    "query",
    [
        "",
        "q",
        "কিছু",
        "নতুন প্রশ্ন",
        "প্রথম প্রশ্ন?",
        "প্রশ্ন",
        "কিছু নেই",
        "কম্পিউটার অপারেটর",
        "কম্পিউটার অপারেটর পদের বয়সসীমা কত?",
        "সহকারী শিক্ষক পদের শিক্ষাগত যোগ্যতা কী?",
        "কম্পিউটার অপারেটর পদের বেতন ৫০০০০ টাকা?",
        "What is the online application deadline?",
        "What is the salary of a computer operator?",
        "How many days for the exam?",
        "What is the application fee?",
    ],
)
def test_fact_and_conceptual_questions_stay_on_rag(query):
    decision = route_query(query)
    assert decision.structured is False
    assert decision.aggregate is None
    assert not decision.query.active_filters()


def test_list_intent_without_filters():
    for query in (
        "সব পদ তালিকা দাও",
        "list all posts",
        "list all jobs",
        "show all positions",
        "বাংলাদেশ সরকারি চাকরির সব পদ তালিকা",
    ):
        decision = route_query(query)
        assert decision.structured is True, query
        assert decision.aggregate is None, query
        assert not decision.query.active_filters(), query


def test_count_questions_distinguish_vacancies_from_records():
    assert route_query("how many vacancies are there?").aggregate == "sum_vacancies"
    assert route_query("মোট কতটি পদ আছে?").aggregate == "sum_vacancies"
    assert route_query("মোট শূন্যপদ কত?").aggregate == "sum_vacancies"
    assert route_query("শূন্য পদ কত?").aggregate == "sum_vacancies"
    assert route_query("কতটি জব রেকর্ড আছে?").aggregate == "count"
    assert route_query("how many jobs are there?").aggregate == "count"
    assert route_query("how many job records are there?").aggregate == "count"


def test_qualification_filter_and_no_spurious_post_filter():
    decision = route_query("list all posts requiring graduation")
    assert decision.structured
    assert decision.query.qualification_contains == "স্নাতক"
    assert "graduate" in decision.query.qualification_terms
    assert decision.query.post_contains is None

    bangla = route_query("স্নাতক পাশদের জন্য সব পদ তালিকা")
    assert bangla.structured
    assert bangla.query.qualification_contains == "স্নাতক"
    assert bangla.query.post_contains is None

    other = route_query("which posts require graduation?")
    assert other.structured
    assert other.query.qualification_contains == "স্নাতক"
    assert other.query.post_contains is None


def test_salary_filters_and_units():
    high = route_query("salary above 50,000")
    assert high.structured and high.query.min_salary == 50000
    assert high.query.max_salary is None

    bangla_high = route_query("৫০,০০০ টাকার বেশি বেতনের পদ তালিকা")
    assert bangla_high.query.min_salary == 50000

    k_high = route_query("list all jobs with salary at least 50k")
    assert k_high.query.min_salary == 50000

    lakh = route_query("salary above 1 lakh")
    assert lakh.query.min_salary == 100000

    low = route_query("salary below 30,000")
    assert low.structured and low.query.max_salary == 30000
    assert low.query.min_salary is None


def test_age_and_vacancy_filters():
    age_low = route_query("age limit below 30")
    assert age_low.structured and age_low.query.max_age == 30

    age_high = route_query("বয়স ৩২ এর বেশি পদ তালিকা")
    assert age_high.structured and age_high.query.min_age == 32

    vacancy_high = route_query("কমপক্ষে ৫টি শূন্যপদ")
    assert vacancy_high.structured and vacancy_high.query.min_vacancies == 5
    assert vacancy_high.query.max_vacancies is None

    vacancy_low = route_query("vacancies at most 2")
    assert vacancy_low.structured and vacancy_low.query.max_vacancies == 2


def test_deadline_filters_in_bangla_and_english():
    before = route_query("deadline before 2026-12-31")
    assert before.structured and before.query.deadline_before == "2026-12-31"
    assert before.query.deadline_after is None

    bangla = route_query("শেষ তারিখ ৩১ ডিসেম্বর ২০২৬ এর আগে পদ তালিকা")
    assert bangla.structured
    assert bangla.query.deadline_before == "2026-12-31"

    english = route_query("list posts with deadline before December 31, 2026")
    assert english.structured
    assert english.query.deadline_before == "2026-12-31"

    after = route_query("deadline after January 5, 2027")
    assert after.structured and after.query.deadline_after == "2027-01-05"


def test_post_filters_bangla_and_english():
    bangla = route_query("সহকারী শিক্ষক পদে কতটি শূন্যপদ আছে?")
    assert bangla.structured
    assert bangla.query.post_contains == "সহকারী শিক্ষক"
    assert bangla.aggregate == "sum_vacancies"

    operator = route_query("কম্পিউটার অপারেটর পদে কতটি পদ আছে?")
    assert operator.structured
    assert operator.query.post_contains == "কম্পিউটার অপারেটর"
    assert operator.aggregate == "sum_vacancies"

    which = route_query("কোন পদে কম্পিউটার অপারেটর আছে?")
    assert which.structured
    assert which.query.post_contains == "কম্পিউটার অপারেটর"
    assert which.aggregate is None

    english = route_query("How many posts for computer operator?")
    assert english.structured
    assert english.query.post_contains == "computer operator"
    assert english.aggregate == "sum_vacancies"

    english2 = route_query("how many jobs for computer operator are there?")
    assert english2.structured
    assert english2.query.post_contains == "computer operator"
    assert english2.aggregate == "count"


def test_combined_filters():
    decision = route_query("কম্পিউটার অপারেটর পদে ৫০ হাজার টাকার বেশি বেতনের পদ তালিকা")
    assert decision.structured
    assert decision.query.post_contains == "কম্পিউটার অপারেটর"
    assert decision.query.min_salary == 50000

    deadline = route_query(
        "স্নাতক পাশদের জন্য ২০২৬ সালের মধ্যে শেষ তারিখের সব পদ তালিকা"
    )
    assert deadline.structured
    assert deadline.query.qualification_contains == "স্নাতক"
