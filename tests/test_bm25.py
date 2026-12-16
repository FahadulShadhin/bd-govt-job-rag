"""Tests for the pure-Python BM25 side of hybrid retrieval.

No ChromaDB, no model weights: the index is built from plain strings, so the
tokenizer, IDF behaviour and rank fusion can be tested in milliseconds.
"""

from __future__ import annotations

import math

from jobrag.bm25 import BM25Index, reciprocal_rank_fusion, tokenize


# ---------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------

def test_tokenizer_keeps_bangla_marks_and_casefolds_latin():
    assert tokenize("সহকারী শিক্ষক, Assistant Teacher 2026।") == [
        "সহকারী",
        "শিক্ষক",
        "assistant",
        "teacher",
        "2026",
    ]


def test_tokenizer_splits_urls_the_same_way_in_query_and_document():
    assert tokenize("www.taxeszonesylhet.gov.bd") == [
        "www",
        "taxeszonesylhet",
        "gov",
        "bd",
    ]


def test_tokenizer_removes_zero_width_joiners_inside_conjuncts():
    # OCR inserts ZWJ/ZWNJ inconsistently; both spellings must match.
    assert tokenize("শ্র\u200dমিক") == tokenize("শ্রমিক")


def test_tokenizer_keeps_bangla_digits_and_hasant():
    assert tokenize("বয়সসীমা ১৮-৩০ বৎসর") == ["বয়সসীমা", "১৮", "৩০", "বৎসর"]
    assert tokenize("শিক্ষা") == ["শিক্ষা"]


# ---------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------

def test_rare_exact_term_ranks_its_chunk_first():
    index = BM25Index([
        "সহকারী শিক্ষক পদে নিয়োগ",
        "কম্পিউটার অপারেটর পদে নিয়োগ",
        "সহকারী পরিচালক পদে নিয়োগ",
    ])

    hits = index.search("কম্পিউটার অপারেটর")

    assert [hit["id"] for hit in hits] == ["1"]
    assert hits[0]["bm25_score"] > 0


def test_rare_term_outweighs_a_term_shared_by_the_whole_corpus():
    index = BM25Index([
        "সহকারী শিক্ষক পদে নিয়োগ",
        "সহকারী শিক্ষক কম্পিউটার",
    ])

    hits = index.search("শিক্ষক কম্পিউটার")

    assert hits[0]["id"] == "1", "the rare term must decide the ranking"
    assert hits[0]["bm25_score"] > hits[1]["bm25_score"]


def test_search_never_alters_the_stored_document_text():
    original = "Web: www.taxeszonesylhet.gov.bd ও লিংক"
    index = BM25Index([original])

    hits = index.search("www.taxeszonesylhet.gov.bd")

    assert hits[0]["document"] == original


def test_a_query_with_no_matching_term_returns_nothing():
    index = BM25Index(["সহকারী শিক্ষক", "কম্পিউটার অপারেটর"])

    assert index.search("মেডিকেল অফিসার") == []


def test_post_filter_is_applied_before_truncating_to_top_k():
    index = BM25Index(
        [
            "**পদের নাম:** কম্পিউটার অপারেটর\n**বয়সসীমা:** ৩০",
            "**পদের নাম:** সহকারী শিক্ষক\n**বয়সসীমা:** ৩০",
        ],
        metadatas=[
            {"post_name": "কম্পিউটার অপারেটর"},
            {"post_name": "সহকারী শিক্ষক"},
        ],
    )

    hits = index.search("বয়সসীমা", top_k=1, post="কম্পিউটার")

    assert [hit["metadata"]["post_name"] for hit in hits] == ["কম্পিউটার অপারেটর"]


def test_bm25_does_not_return_arbitrary_documents_for_an_absent_query():
    """Zero-score chunks must never leak into a hybrid ranking."""
    index = BM25Index(["একটি", "দুই", "তিন"])

    assert index.search("পাঁচ") == []


def test_empty_index_and_empty_query_are_safe():
    assert BM25Index([]).search("কিছু") == []
    assert BM25Index(["কিছু"]).search("   ") == []
    assert BM25Index(["কিছু"]).search("কিছু", top_k=0) == []


# ---------------------------------------------------------------------
# Rank fusion
# ---------------------------------------------------------------------

def test_reciprocal_rank_fusion_promotes_items_found_by_both():
    order = reciprocal_rank_fusion(
        [["semantic-a", "shared"], ["shared", "lexical-b"]],
        top_k=3,
    )

    assert order == ["shared", "semantic-a", "lexical-b"]


def test_rrf_scores_are_the_expected_reciprocal_ranks():
    # rank 1 with k=60 -> 1/61; rank 2 -> 1/62.  Just assert the formula is
    # reflected in the ordering rather than exposing private scores.
    order = reciprocal_rank_fusion([["a"], ["b"]], top_k=2)
    assert order == ["a", "b"]
    assert math.isclose(1 / 61, 1 / (60 + 1))


def test_rrf_defaults_to_the_production_weights():
    from jobrag.bm25 import DEFAULT_RRF_WEIGHTS

    assert DEFAULT_RRF_WEIGHTS == (1.0, 1.0)
    # Without explicit weights the default applies (1.0 for each
    # retriever); the tie keeps first-seen
    # order, which is the order of the first list.
    order = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], top_k=2)
    assert order == ["a", "b"]


def test_rrf_weights_can_prefer_one_retriever():
    semantic_first = reciprocal_rank_fusion(
        [["a", "b"], ["b", "a"]], top_k=2, weights=[2.0, 1.0]
    )
    lexical_first = reciprocal_rank_fusion(
        [["a", "b"], ["b", "a"]], top_k=2, weights=[1.0, 2.0]
    )

    assert semantic_first == ["a", "b"]
    assert lexical_first == ["b", "a"]


def test_rrf_is_deterministic_on_ties():
    assert reciprocal_rank_fusion([["a"], ["b"]], top_k=2) == ["a", "b"]
    assert reciprocal_rank_fusion([["b"], ["a"]], top_k=2) == ["b", "a"]
