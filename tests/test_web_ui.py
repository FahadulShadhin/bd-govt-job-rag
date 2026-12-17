"""Tests for the Streamlit web UI (``app.py``).

Streamlit is an optional dependency (``.[web]``); these tests skip when it
is not installed.  The pure helpers are called directly; the interactive
flow is exercised with Streamlit's ``AppTest`` harness, with retrieval and
the answer backend faked so no model, network or vector store is touched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

streamlit = pytest.importorskip("streamlit")

import app  # noqa: E402
import jobrag.chat as chat_mod  # noqa: E402
import jobrag.llm as llm  # noqa: E402
import jobrag.vector_store as vector_store  # noqa: E402
from jobrag.chat import Filters, Session, no_hits_message  # noqa: E402
from jobrag.llm import LLMConfig, LLMError  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _hit(text, page=0, source="NDR20261127", kind="record", post=None):
    meta = {"source_pdf": source, "page": page, "kind": kind}
    if post:
        meta["post_name"] = post
    return {"document": text, "metadata": meta, "distance": 0.1}


HITS = [
    _hit(
        "**পদের নাম:** কম্পিউটার অপারেটর\n**বয়সসীমা:** ১৮-৩০",
        post="কম্পিউটার অপারেটর",
    ),
    _hit(
        "**পদের নাম:** সহকারী শিক্ষক\n**বেতন স্কেল:** ২৩,৫০০-৫৬,৮০০",
        page=2,
        post="সহকারী শিক্ষক",
    ),
]


def _extractive_config(backend="auto"):
    return LLMConfig(backend="extractive")


@pytest.fixture
def app_test(monkeypatch) -> AppTest:
    """A running app with retrieval + backend faked (extractive answerer)."""
    monkeypatch.setattr(llm, "resolve_config", _extractive_config)
    monkeypatch.setattr(vector_store, "count", lambda: 4)
    monkeypatch.setattr(
        chat_mod,
        "retrieve",
        lambda query, top_k=5, where=None, post=None, mode="hybrid": list(HITS),
    )
    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()
    return at


# ---------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------

def test_sink_collects_prints():
    sink = app._Sink()
    sink.write("hello")
    sink.write("\n")
    sink.flush()
    assert sink.chunks == ["hello", "\n"]


def test_configure_session_swaps_the_backend():
    session = Session(config=LLMConfig(backend="extractive"))
    assert app.configure_session(session, "extractive") is None
    assert session.config.backend == "extractive"


def test_configure_session_reports_an_unusable_backend():
    session = Session(config=LLMConfig(backend="extractive"))
    warning = app.configure_session(session, "bogus")
    assert warning is not None
    assert "not usable" in warning
    # the previous backend is kept
    assert session.config.backend == "extractive"


def test_run_command_returns_notice_and_updates_the_session():
    session = Session(config=LLMConfig(backend="extractive"))
    result = app.run_command(session, "/k 7")
    assert result.text == "k = 7"
    assert result.clear is False
    assert result.quit is False
    assert session.top_k == 7


def test_run_command_marks_clear():
    session = Session(config=LLMConfig(backend="extractive"))
    session.history.append({"query": "q", "context": "c", "answer": "a"})
    result = app.run_command(session, "/clear")
    assert result.clear is True
    assert session.history == []
    assert session.last_answer == ""


def test_source_labels_are_numbered_like_the_context():
    labels = app._source_labels(HITS)
    assert labels[0].startswith("[1] NDR20261127 p.1")
    assert labels[1].startswith("[2] NDR20261127 p.3")
    assert "কম্পিউটার অপারেটর" in labels[0]


def test_source_texts_match_the_retrieved_chunks():
    texts = app._source_texts(HITS)
    assert len(texts) == len(HITS)
    assert "বয়সসীমা" in texts[0]
    assert "বেতন স্কেল" in texts[1]


def test_source_text_formatting_escapes_html_and_keeps_bold_fields():
    rendered = app._format_source_text("<script>x</script>\n**পদের নাম:** সহকারী")
    assert "&lt;script&gt;x&lt;/script&gt;" in rendered
    assert "<strong>পদের নাম:</strong> সহকারী" in rendered


def test_no_hits_message_names_the_filter():
    session = Session(
        config=LLMConfig(backend="extractive"),
        filters=Filters(source="NOWHERE"),
    )
    message = no_hits_message(session)
    assert "No matching chunks" in message
    assert "NOWHERE" in message


def test_index_chunk_count_returns_none_without_a_store(monkeypatch):
    def boom():
        raise ImportError("no chromadb")

    monkeypatch.setattr(app, "count", boom)
    assert app._index_chunk_count() is None


def test_watcher_log_tail_returns_the_last_lines(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "watch.log"
    path.write_text("first\nsecond\nthird\n", encoding="utf-8")
    monkeypatch.setattr(app, "WATCH_LOG_PATH", path)

    assert app.watcher_log_tail() == ["first", "second", "third"]
    assert app.watcher_log_tail(max_lines=2) == ["second", "third"]


def test_watcher_log_tail_returns_empty_when_no_log(tmp_path, monkeypatch):
    monkeypatch.setattr(
        app, "WATCH_LOG_PATH", tmp_path / "absent.log"
    )

    assert app.watcher_log_tail() == []


# ---------------------------------------------------------------------
# AppTest: the interactive flow
# ---------------------------------------------------------------------

def test_empty_state_and_chat_input_render(app_test):
    assert len(app_test.chat_input) == 1
    # The empty-state hint is static HTML.
    hints = [m.value for m in app_test.markdown if "Ask the circulars" in m.value]
    assert hints, "the empty state should invite the first question"
    # The sidebar also shows the background job log tail.
    assert any(e.label == "Background job" for e in app_test.expander)


def test_suggested_questions_are_shown_and_start_a_turn(app_test):
    labels = [button.label for button in app_test.button]
    suggestions = [
        question for question in app._SUGGESTED_QUESTIONS if question in labels
    ]
    assert len(app._SUGGESTED_QUESTIONS) == 5
    assert suggestions == list(app._SUGGESTED_QUESTIONS)

    target = app._SUGGESTED_QUESTIONS[0]
    next(b for b in app_test.button if b.label == target).click().run()

    assert not app_test.exception
    messages = app_test.session_state["jr_messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == target
    assert messages[1]["sources"]
    # Starter questions disappear once the conversation has begun.
    assert not any(
        b.label == target for b in app_test.button
    )


def test_structured_query_uses_jobs_db_and_shows_sources(app_test, monkeypatch):
    import jobrag.jobs_db as jobs_db

    chunks = [
        {
            "text": (
                "**পদের নাম:** কম্পিউটার অপারেটর\n"
                "**পদের সংখ্যা:** ০৪ টি\n"
                "**বয়সসীমা:** ৩২ বৎসর\n"
                "**শিক্ষাগত যোগ্যতা:** ডিপ্লোমা"
            ),
            "meta": {
                "source_pdf": "DOC", "page": 0, "kind": "record",
                "fingerprint": "fp",
            },
        },
        {
            "text": (
                "**পদের নাম:** সহকারী শিক্ষক\n"
                "**পদের সংখ্যা:** ০২ টি\n"
                "**বয়সসীমা:** ৩৫ বৎসর\n"
                "**শিক্ষাগত যোগ্যতা:** স্নাতক"
            ),
            "meta": {
                "source_pdf": "DOC", "page": 1, "kind": "record",
                "fingerprint": "fp",
            },
        },
    ]
    stats = jobs_db.sync_jobs_db(chunks)
    assert stats["with_fields"] == 2

    retrieval_calls = []
    monkeypatch.setattr(
        chat_mod, "retrieve",
        lambda *a, **k: retrieval_calls.append(a) or [],
    )

    app_test.chat_input[0].set_value("সব পদ তালিকা দাও").run()

    assert not app_test.exception
    messages = app_test.session_state["jr_messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assistant = messages[1]
    assert "মিলে যাওয়া জব রেকর্ড" in assistant["content"]
    assert len(assistant["sources"]) == 2
    assert assistant["sources"][0].startswith(
        "[1] DOC p.1 · কম্পিউটার অপারেটর"
    )
    assert "কম্পিউটার অপারেটর" in assistant["source_texts"][0]
    assert retrieval_calls == [], "structured path must skip vector retrieval"
    session = app_test.session_state["jobrag_session"]
    assert len(session.last_hits) == 2
    assert len(session.history) == 1
    assert "[2]" in session.history[0]["context"]


def test_turn_streams_answer_and_shows_sources(app_test):
    app_test.chat_input[0].set_value("কম্পিউটার অপারেটর পদের বয়সসীমা কত?").run()

    assert not app_test.exception
    messages = app_test.session_state["jr_messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assistant = messages[1]
    assert "কম্পিউটার অপারেটর" in assistant["content"]
    assert assistant["sources"][0].startswith("[1] NDR20261127")
    assert "বয়সসীমা" in assistant["source_texts"][0]
    assert "বেতন স্কেল" in assistant["source_texts"][1]
    # The answer bubble is rendered and the citations are collapsed under it,
    # each citation with the retrieved chunk text.
    assert len(app_test.chat_message) == 2
    assert any(e.label.startswith("Sources") for e in app_test.expander)
    source_blocks = [
        m.value
        for m in app_test.markdown
        if m.value.startswith('<div class="jr-source-text">')
    ]
    assert len(source_blocks) == 2
    assert "বয়সসীমা" in source_blocks[0]
    assert "<strong>পদের নাম:</strong>" in source_blocks[0]
    assert "বেতন স্কেল" in source_blocks[1]

    session = app_test.session_state["jobrag_session"]
    assert len(session.history) == 1
    assert session.history[0]["query"] == "কম্পিউটার অপারেটর পদের বয়সসীমা কত?"
    assert session.history[0]["answer"] == assistant["content"]


def test_multi_turn_replays_each_turns_own_context(app_test, monkeypatch):
    calls: List[List[Dict[str, Any]]] = []

    class FakeClient:
        def __init__(self, config):
            pass

        def stream(self, messages):
            calls.append(messages)
            yield "প্রথম উত্তর [1]।"

    monkeypatch.setattr(chat_mod, "LLMClient", FakeClient)
    monkeypatch.setattr(
        llm,
        "resolve_config",
        lambda backend="auto": LLMConfig(
            backend="local",
            base_url="http://test/v1",
            api_key="k",
            model="fake",
        ),
    )
    app_test.session_state["jobrag_session"].config = llm.resolve_config("local")

    app_test.chat_input[0].set_value("প্রথম প্রশ্ন?").run()
    app_test.chat_input[0].set_value("দ্বিতীয় প্রশ্ন?").run()

    assert not app_test.exception
    messages = app_test.session_state["jr_messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert len(app_test.session_state["jobrag_session"].history) == 2

    # The second completion sees the first turn *with its own context*.
    second = calls[1]
    assert second[1]["role"] == "user"
    assert "প্রথম প্রশ্ন?" in second[1]["content"]
    assert "CONTEXT:" in second[1]["content"]
    assert second[2] == {"role": "assistant", "content": "প্রথম উত্তর [1]।"}
    assert "দ্বিতীয় প্রশ্ন?" in second[-1]["content"]


def test_follow_up_turn_retrieves_with_the_previous_topic(app_test, monkeypatch):
    queries: List[str] = []
    calls: List[List[Dict[str, Any]]] = []

    class FakeClient:
        def __init__(self, config):
            pass

        def stream(self, messages):
            calls.append(messages)
            yield "উত্তর [1]।"

    monkeypatch.setattr(chat_mod, "LLMClient", FakeClient)
    monkeypatch.setattr(
        llm,
        "resolve_config",
        lambda backend="auto": LLMConfig(
            backend="local",
            base_url="http://test/v1",
            api_key="k",
            model="fake",
        ),
    )
    monkeypatch.setattr(
        chat_mod,
        "retrieve",
        lambda query, **kw: queries.append(query) or list(HITS),
    )
    app_test.session_state["jobrag_session"].config = llm.resolve_config("local")

    app_test.chat_input[0].set_value(
        "bangladesh police e abedon kora jabe?"
    ).run()
    app_test.chat_input[0].set_value("okhane apply er link dau").run()

    assert not app_test.exception
    assert queries[0] == "bangladesh police e abedon kora jabe?"
    assert "bangladesh police e abedon kora jabe?" in queries[1]
    assert "okhane apply er link dau" in queries[1]
    assert "bangladesh police" in calls[1][-1]["content"]
    assert "okhane apply er link dau" in calls[1][-1]["content"]
    session = app_test.session_state["jobrag_session"]
    assert len(session.history) == 2
    assert "bangladesh police" in session.history[1]["resolved_query"]


def test_no_hits_turn_is_not_added_to_model_history(app_test, monkeypatch):
    monkeypatch.setattr(chat_mod, "retrieve", lambda *a, **k: [])

    app_test.chat_input[0].set_value("কিছু নেই").run()

    assert not app_test.exception
    messages = app_test.session_state["jr_messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert "No matching chunks" in messages[1]["content"]
    assert messages[1]["sources"] == []
    assert messages[1]["source_texts"] == []
    assert app_test.session_state["jobrag_session"].history == []


def test_slash_command_updates_the_sidebar(app_test):
    app_test.chat_input[0].set_value("/k 7").run()

    assert not app_test.exception
    assert app_test.session_state["jobrag_session"].top_k == 7
    assert app_test.number_input[0].value == 7
    assert app_test.session_state["jr_messages"][-1]["content"] == "k = 7"


def test_retrieval_mode_command_and_widget_stay_in_sync(app_test):
    app_test.chat_input[0].set_value("/mode bm25").run()

    assert not app_test.exception
    assert app_test.session_state["jobrag_session"].mode == "bm25"
    assert app_test.selectbox[1].value == "bm25"

    app_test.selectbox[1].set_value("semantic").run()
    assert app_test.session_state["jobrag_session"].mode == "semantic"


def test_clear_command_empties_the_conversation(app_test):
    app_test.chat_input[0].set_value("প্রশ্ন").run()
    assert app_test.session_state["jr_messages"]

    app_test.chat_input[0].set_value("/clear").run()

    assert not app_test.exception
    assert app_test.session_state["jr_messages"] == []
    assert app_test.session_state["jobrag_session"].history == []


def test_unusable_backend_keeps_the_previous_one(monkeypatch):
    # Patch *before* the first run: Streamlit keeps the widget callback
    # object (and its module globals) across reruns, so a later patch to
    # ``llm.resolve_config`` would not be seen by that callback.
    def resolve(backend="auto"):
        if backend == "local":
            raise LLMError("no local server")
        return LLMConfig(backend="extractive")

    monkeypatch.setattr(llm, "resolve_config", resolve)
    monkeypatch.setattr(vector_store, "count", lambda: 4)
    monkeypatch.setattr(chat_mod, "retrieve", lambda *a, **k: [])

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()
    at.selectbox[0].set_value("local").run()

    assert not at.exception
    # The selector snaps back and the warning explains why.
    assert at.selectbox[0].value == "auto"
    assert at.session_state["jobrag_session"].config.backend == "extractive"
    assert any("not usable" in w.value for w in at.warning)


def test_streamed_answer_has_no_terminal_escape_codes(app_test, monkeypatch):
    """A TTY on the server must not leak ANSI styling into the browser."""
    monkeypatch.setattr(chat_mod, "_dim", lambda text: f"\x1b[2m{text}\x1b[0m")

    class DeadClient:
        def __init__(self, config):
            pass

        def stream(self, messages):
            yield "আংশিক"
            raise LLMError("server died")

    monkeypatch.setattr(chat_mod, "LLMClient", DeadClient)
    app_test.session_state["jobrag_session"].config = LLMConfig(
        backend="local", base_url="http://test/v1", api_key="k", model="fake"
    )

    app_test.chat_input[0].set_value("প্রশ্ন").run()

    assert not app_test.exception
    answer = app_test.session_state["jr_messages"][-1]["content"]
    assert "আংশিক" in answer
    assert "backend failed" in answer
    assert "\x1b" not in answer
