"""Minimal Streamlit web UI for the jobrag chat.

The turn logic lives in :mod:`jobrag.chat`; this module owns layout,
streaming and browser session state only.

The chat follows Streamlit's canonical pattern: messages are plain dicts in
``st.session_state``, the input is ``st.chat_input`` pinned to the bottom,
and each answer is streamed into its bubble with ``st.write_stream``.  A
turn's context is recorded through ``chat.record_turn`` *after* the stream
finishes, so the next turn replays exactly the conversation the user saw.

Run it with::

    uv pip install -e .[web]
    streamlit run app.py
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

import streamlit as st

from jobrag import chat as chat_mod
from jobrag.answer import hit_label
from jobrag.chat import Session
from jobrag.llm import BACKENDS, LLMConfig, LLMError, resolve_config
from jobrag.retriever import RETRIEVAL_MODES
from jobrag.vector_store import count

#: The watcher log written by the macOS LaunchAgent (see
#: scripts/install-watch-agent.sh).
WATCH_LOG_PATH = Path.home() / "Library" / "Logs" / "jobrag" / "watch.log"


def _is_noise_line(line: str) -> bool:
    """Skip internal warnings and other noise so the UI shows only
    user-relevant watcher activity."""
    lower = line.lower()
    # Skip resource_tracker leak warnings
    if "resource_tracker" in lower and "leak" in lower:
        return True
    # Skip pure-stdout Python warnings (may have leading whitespace)
    if "warnings.warn" in lower:
        return True
    # Skip empty or whitespace-only lines
    if not line.strip():
        return True
    # Skip Streamlit internal runtime warnings
    if "streamlit" in lower:
        return True
    return False


def watcher_log_tail(max_lines: int = 12) -> List[str]:
    """The last *max_lines* of the watcher log, noise-filtered (best effort, [] if absent).

    On each render the latest log lines are shown; in a Streamlit session
    the sidebar expander appears to refresh automatically when the user
    interacts (the app reruns).
    """
    try:
        with WATCH_LOG_PATH.open("r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()
    except OSError:
        return []
    # Filter out noise lines, keep the last max_lines of the useful ones
    useful = [line.rstrip("\n") for line in all_lines if not _is_noise_line(line)]
    return useful[-max_lines:]

st.set_page_config(
    page_title="jobrag",
    page_icon="🔎",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------
# Minimal chrome
# ---------------------------------------------------------------------

_CSS = """
<style>
/* page: narrow column, room for the pinned chat input */
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 47rem;
    padding-top: 2.25rem;
    padding-bottom: 7rem;
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], footer { display: none; }

/* header */
.jr-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    margin: 0 0 1.1rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.18);
}
.jr-wordmark {
    font-size: 1.05rem;
    font-weight: 650;
    letter-spacing: -0.015em;
}
.jr-status {
    max-width: 62%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 0.74rem;
    color: rgba(128, 128, 128, 0.95);
}

/* conversation: no bubble background, just the typography */
[data-testid="stChatMessage"] {
    background: transparent;
    padding: 0.35rem 0;
    gap: 0.7rem;
}
[data-testid="stChatMessageContent"] {
    font-size: 0.96rem;
    line-height: 1.65;
}
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    width: 1.8rem;
    height: 1.8rem;
    min-width: 1.8rem;
    font-size: 0.85rem;
    /* Streamlit's avatars are red/orange; neutral keeps the focus on text. */
    filter: grayscale(1);
    opacity: 0.72;
}

/* sources sit quietly under the answer */
[data-testid="stExpander"] details summary p {
    font-size: 0.78rem;
    color: rgba(128, 128, 128, 0.95);
}
.jr-source {
    padding: 0.05rem 0;
    font-size: 0.8rem;
    line-height: 1.6;
    color: rgba(128, 128, 128, 0.95);
}
.jr-source-text {
    margin: 0.15rem 0 0.65rem 0.7rem;
    padding: 0.1rem 0 0.1rem 0.65rem;
    border-left: 2px solid rgba(128, 128, 128, 0.22);
    font-size: 0.78rem;
    line-height: 1.55;
    color: rgba(128, 128, 128, 0.95);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}
.jr-source-text strong {
    font-weight: 600;
}

/* slash-command output: plain, pre-wrapped, aligned with message text */
.jr-notice {
    margin: 0.15rem 0 0.85rem 2.5rem;
    padding-left: 0.7rem;
    border-left: 2px solid rgba(128, 128, 128, 0.22);
    color: rgba(128, 128, 128, 0.95);
    font-size: 0.8rem;
    line-height: 1.55;
    white-space: pre-wrap;
}

/* empty state */
.jr-empty {
    max-width: 30rem;
    margin: 10vh auto 0;
    text-align: center;
}
.jr-empty .jr-lead {
    margin-bottom: 0.35rem;
    font-size: 1.15rem;
    font-weight: 550;
    letter-spacing: -0.01em;
}
.jr-empty .jr-hint {
    color: rgba(128, 128, 128, 0.95);
    font-size: 0.84rem;
    line-height: 1.65;
}

/* suggested questions in the empty state */
.jr-suggest-label {
    margin: 1.35rem 0 0.35rem;
    text-align: center;
    color: rgba(128, 128, 128, 0.95);
    font-size: 0.78rem;
}
.st-key-jr-suggestions {
    justify-content: center;
}
.st-key-jr-suggestions button {
    border-radius: 999px;
    min-height: 2.1rem;
    padding: 0.25rem 0.8rem;
    font-size: 0.8rem;
    line-height: 1.25;
}

/* input + sidebar */
[data-testid="stChatInput"] { border-radius: 0.9rem; }
[data-testid="stChatInput"] textarea { font-size: 0.95rem; }
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128, 128, 128, 0.14);
}
</style>
"""

_EMPTY_HTML = (
    '<div class="jr-empty">'
    '<div class="jr-lead">Ask the circulars.</div>'
    '<div class="jr-hint">Posts, qualifications, age limits, salaries or '
    "vacancy counts — in Bangla or English.<br>"
    "Type <code>/help</code> for commands.</div>"
    "</div>"
)

#: Clickable starter questions shown before the first message.
_SUGGESTED_QUESTIONS = (
    "কম্পিউটার অপারেটর পদের বয়সসীমা কত?",
    "সহকারী শিক্ষক পদের শিক্ষাগত যোগ্যতা কী?",
    "সহকারী প্রোগ্রামার পদের বেতন স্কেল কত?",
    "পরীক্ষার ফি কত এবং কীভাবে জমা দিতে হয়?",
    "What is the online application deadline?",
)

#: Terminal styling can leak into the web stream when the Streamlit server's
#: stdout is a TTY (``chat._dim`` checks ``sys.stdout.isatty()``).
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

#: Slash commands that change retrieval state.  After one of these the
#: sidebar widgets are re-synced from the session on the next run.
_SETTINGS_COMMANDS = frozenset(
    {"/k", "/mode", "/source", "/post", "/max-age", "/filter"}
)


# ---------------------------------------------------------------------
# Backend / session plumbing
# ---------------------------------------------------------------------

def config_for(backend: str) -> LLMConfig:
    """Resolve *backend* from ``.env`` + the environment.

    The resulting config is stored on the ``Session`` in ``st.session_state``;
    resolution happens on session creation, a deliberate backend switch, or
    "Reconnect" — never on a plain rerun.  (Probing LM Studio costs a two
    second timeout when nothing is listening, so it must not ride along on
    every widget interaction.)
    """
    return resolve_config(backend)


def new_session(backend: str = "auto") -> Session:
    """A fresh session on *backend*."""
    return Session(config=config_for(backend))


def configure_session(session: Session, backend: str) -> Optional[str]:
    """Point *session* at *backend*.

    Returns a warning string when *backend* cannot be used (an explicit
    backend is honoured strictly), else None.  On failure the session keeps
    its previous config.
    """
    try:
        session.config = config_for(backend)
    except (LLMError, ValueError) as exc:
        return f"backend {backend!r} is not usable: {exc}"
    # A backend switch means a new client for the new config.
    session._client = None
    return None


def _index_chunk_count() -> Optional[int]:
    """Total chunks in the store, or None when the store is unavailable."""
    try:
        return count()
    except Exception:  # chromadb missing, no store yet, …
        return None


# ---------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------

class _Sink:
    """A file-like stand-in that collects prints instead of stdout."""

    def __init__(self) -> None:
        self.chunks: List[str] = []

    def write(self, text: str) -> None:
        self.chunks.append(text)

    def flush(self) -> None:
        pass


class CommandResult(NamedTuple):
    """What a slash command printed, and anything the UI must act on."""

    text: str
    clear: bool = False
    quit: bool = False


def run_command(session: Session, line: str) -> CommandResult:
    """Run one slash command through ``chat._handle_command``."""
    out = _Sink()
    keep_going = chat_mod._handle_command(session, line, out)
    command = line.split()[0].lower() if line.split() else ""
    text = _ANSI.sub("", "".join(out.chunks)).strip()
    if not keep_going and not text:
        text = "this chat lives in the browser tab — close it there"
    return CommandResult(
        text=text,
        clear=command == "/clear",
        quit=not keep_going,
    )


# ---------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------

def _messages() -> List[Dict[str, Any]]:
    """The conversation, surviving Streamlit reruns."""
    return st.session_state.setdefault("jr_messages", [])


def _source_labels(hits: Sequence[Dict[str, Any]]) -> List[str]:
    """The citation lines under an answer, numbered like ``build_context``."""
    return [hit_label(i, hit) for i, hit in enumerate(hits, 1)]


def _source_texts(hits: Sequence[Dict[str, Any]]) -> List[str]:
    """The retrieved chunk texts matching :func:`_source_labels`."""
    return [str(hit.get("document", "") or "") for hit in hits]


def _clear_conversation(session: Session) -> None:
    """Forget the visible conversation and the model's replay history."""
    st.session_state["jr_messages"] = []
    session.history.clear()
    session.last_hits = ()
    session.last_answer = ""


# ---------------------------------------------------------------------
# Widget <-> session sync
# ---------------------------------------------------------------------

def _init_widget_state(session: Session) -> None:
    """Seed the sidebar widget keys on the first run of a session."""
    st.session_state.setdefault("jr_top_k", session.top_k)
    st.session_state.setdefault("jr_mode", session.mode)
    st.session_state.setdefault("jr_source", session.filters.source or "")
    st.session_state.setdefault("jr_post", session.filters.post or "")
    st.session_state.setdefault("jr_max_age", session.filters.max_age)
    st.session_state.setdefault("jr_active_backend", "auto")
    st.session_state.setdefault("jr_backend", st.session_state["jr_active_backend"])


def _push_session_to_widgets(session: Session) -> None:
    """Make the sidebar show the session's current values.

    Only ever called *before* the widgets are instantiated: Streamlit refuses
    writes to a widget key after that widget exists in the current run.
    """
    st.session_state["jr_top_k"] = session.top_k
    st.session_state["jr_mode"] = session.mode
    st.session_state["jr_source"] = session.filters.source or ""
    st.session_state["jr_post"] = session.filters.post or ""
    st.session_state["jr_max_age"] = session.filters.max_age


def _sync_session_from_widgets() -> None:
    """``on_change`` callback for the retrieval widgets."""
    session: Session = st.session_state["jobrag_session"]
    session.top_k = int(st.session_state["jr_top_k"])
    session.mode = st.session_state["jr_mode"]
    source = (st.session_state["jr_source"] or "").strip()
    session.filters.source = source or None
    post = (st.session_state["jr_post"] or "").strip()
    session.filters.post = post or None
    session.filters.max_age = st.session_state["jr_max_age"]


def _on_backend_change() -> None:
    """``on_change`` callback for the backend selector."""
    session: Session = st.session_state["jobrag_session"]
    choice = st.session_state["jr_backend"]
    previous = st.session_state.get("jr_active_backend", choice)
    warning = configure_session(session, choice)
    if warning is not None:
        # Keep the previous working backend and snap the selector back.
        st.session_state["jr_backend_warning"] = warning
        st.session_state["jr_backend"] = previous
    else:
        st.session_state["jr_active_backend"] = choice
        st.session_state["jr_backend_warning"] = None


def _reconnect(session: Session) -> None:
    """Re-resolve the selected backend (e.g. after starting LM Studio)."""
    choice = st.session_state.get("jr_backend", "auto")
    warning = configure_session(session, choice)
    st.session_state["jr_backend_warning"] = warning


# ---------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------

def _render_notice(text: str) -> None:
    """Slash-command output as a quiet, pre-wrapped block."""
    st.markdown(
        f'<div class="jr-notice">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def _format_source_text(text: str) -> str:
    """Escape a retrieved chunk and keep its simple bold field labels."""
    escaped = html.escape(text.strip())
    return re.sub(
        r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped, flags=re.S
    )


def _render_sources(
    labels: Sequence[str],
    texts: Optional[Sequence[str]] = None,
) -> None:
    """A collapsed citation list under an answer, with retrieved text."""
    if not labels:
        return
    title = "Sources" if len(labels) == 1 else f"Sources · {len(labels)}"
    with st.expander(title, expanded=False):
        for index, label in enumerate(labels):
            st.markdown(
                f'<div class="jr-source">{html.escape(label)}</div>',
                unsafe_allow_html=True,
            )
            text = texts[index] if texts and index < len(texts) else ""
            if text:
                st.markdown(
                    '<div class="jr-source-text">'
                    f"{_format_source_text(text)}</div>",
                    unsafe_allow_html=True,
                )


def _render_message(message: Dict[str, Any]) -> None:
    """One stored message.  Streams are never stored — only finished text."""
    if message.get("role") == "notice":
        _render_notice(message.get("content", ""))
        return
    with st.chat_message(message.get("role", "assistant")):
        st.markdown(message.get("content", ""))
        _render_sources(
            message.get("sources") or [],
            message.get("source_texts"),
        )


def _render_suggestions() -> Optional[str]:
    """Clickable starter questions for the empty state.

    Returns the selected question, if any.
    """
    st.markdown(
        '<div class="jr-suggest-label">Try asking</div>',
        unsafe_allow_html=True,
    )
    chosen: Optional[str] = None
    with st.container(
        key="jr-suggestions",
        horizontal=True,
        wrap=True,
        horizontal_alignment="center",
        gap="small",
    ):
        for index, question in enumerate(_SUGGESTED_QUESTIONS):
            if st.button(question, key=f"jr_suggest_{index}"):
                chosen = question
    return chosen


def _render_header(session: Session) -> None:
    st.markdown(
        '<div class="jr-header">'
        '<span class="jr-wordmark">jobrag</span>'
        f'<span class="jr-status">{html.escape(session.config.describe())}</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_sidebar(session: Session) -> Optional[int]:
    """Backend + retrieval settings.  Returns the index size, if known."""
    chunk_count = _index_chunk_count()
    with st.sidebar:
        st.markdown("**jobrag**")
        st.caption("job circular assistant")

        if st.button("New chat", width="stretch"):
            _clear_conversation(session)
            st.rerun()

        st.divider()
        st.caption("Answering")
        st.selectbox(
            "Backend",
            list(BACKENDS),
            key="jr_backend",
            on_change=_on_backend_change,
            help=(
                "auto prefers a cloud key, then LM Studio, then the "
                "extractive answerer"
            ),
        )
        warning = st.session_state.pop("jr_backend_warning", None)
        if warning:
            st.warning(warning)
        if (
            st.session_state.get("jr_backend") == "auto"
            and session.config.backend == "extractive"
        ):
            st.caption("no model reachable — quoting the index")
        else:
            st.caption(session.config.describe())

        if st.button("Reconnect backend", width="stretch"):
            _reconnect(session)
            st.rerun()

        st.divider()
        st.caption("Retrieval")
        st.number_input(
            "Chunks per answer",
            min_value=1,
            max_value=50,
            value=15,
            key="jr_top_k",
            on_change=_sync_session_from_widgets,
            help=(
                "More chunks give the model more evidence but consume its "
                "context window. 15 covers the eval set's worst-ranked "
                "match; the prompt is still clipped to the model's window."
            ),
        )
        st.selectbox(
            "Retrieval",
            list(RETRIEVAL_MODES),
            key="jr_mode",
            on_change=_sync_session_from_widgets,
            help=(
                "hybrid fuses E5 embeddings with BM25 exact-term search; "
                "semantic or bm25 use one half alone"
            ),
        )

        # with st.expander("Filters", expanded=not session.filters.is_empty()):
        #     st.text_input(
        #         "Source PDF",
        #         key="jr_source",
        #         on_change=_sync_session_from_widgets,
        #         placeholder="NDR20261127",
        #     )
        #     st.text_input(
        #         "Post contains",
        #         key="jr_post",
        #         on_change=_sync_session_from_widgets,
        #         placeholder="কম্পিউটার",
        #     )
        #     st.number_input(
        #         "Max age ≤ (years)",
        #         min_value=0,
        #         max_value=120,
        #         key="jr_max_age",
        #         on_change=_sync_session_from_widgets,
        #         help="Empty = any age",
        #     )
        #     if st.button(
        #         "Clear filters",
        #         width="stretch",
        #         disabled=session.filters.is_empty(),
        #     ):
        #         session.filters = chat_mod.Filters()
        #         # The widgets for these values already exist in this run;
        #         # push on the next one, before they are re-created.
        #         st.session_state["jr_widgets_dirty"] = True
        #         st.rerun()

        # with st.expander("Background job", expanded=False):
        #     # Show watcher status
        #     import subprocess
        #     try:
        #         result = subprocess.run(
        #             ["pgrep", "-f", "jobrag watch"],
        #             capture_output=True, text=True,
        #         )
        #         watcher_running = bool(result.stdout.strip())
        #     except Exception:
        #         watcher_running = False
        #     st.checkbox("Watcher running", value=watcher_running, disabled=True)

        #     # Manual refresh button
        #     if st.button("🔄 Refresh log", key="refresh_log_btn"):
        #         st.session_state["_log_refreshed"] = True
        #     tail = watcher_log_tail()
        #     # Show last refreshed timestamp
        #     last = tail[-1] if tail else ""
        #     if last:
        #         ts = last.split(" ")[0] + " " + last.split(" ")[1]
        #         st.caption(f"Last updated: {ts}")
        #     if tail:
        #         for line in tail:
        #             st.markdown(html.escape(line))
        #     else:
        #         st.caption(f"No watcher log at {WATCH_LOG_PATH}")

        if chunk_count is None:
            st.caption("index: unavailable")
        else:
            st.caption(f"{chunk_count:,} chunks indexed")
    return chunk_count


# ---------------------------------------------------------------------
# One turn
# ---------------------------------------------------------------------

def _run_turn(session: Session, query: str) -> None:
    """Append the user message, retrieve, and stream the answer."""
    messages = _messages()
    messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        structured = None
        try:
            with st.spinner("Searching…"):
                structured = chat_mod.structured_for(session, query)
                if structured is None:
                    hits = chat_mod.retrieve_for(session, query)
        except Exception as exc:  # missing index, embedding failure, …
            notice = f"Retrieval failed: {exc}"
            _render_notice(notice)
            messages.append({"role": "notice", "content": notice})
            return

        if structured is not None:
            hits = structured.hits
            session.last_hits = hits
            answer = structured.answer
            labels = _source_labels(hits)
            texts = _source_texts(hits)
            st.markdown(answer)
            _render_sources(labels, texts)
            messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": labels,
                    "source_texts": texts,
                }
            )
            if hits:
                chat_mod.record_turn(
                    session, query, hits, answer,
                    context_hits=chat_mod.history_context_hits(hits),
                )
            else:
                session.last_answer = answer
            return

        session.last_hits = hits

        if not hits:
            answer = chat_mod.no_hits_message(session)
            st.markdown(answer)
            messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": [],
                    "source_texts": [],
                }
            )
            session.last_answer = answer
            return

        labels = _source_labels(hits)
        texts = _source_texts(hits)

        # Local models can take several seconds to emit the first token;
        # a quiet placeholder beats an empty bubble.  It is cleared as soon
        # as real text arrives (or when the stream fails).
        thinking = st.empty()
        thinking.caption("Thinking…")

        # Collect the same bytes Streamlit renders, with terminal styling
        # stripped, so a mid-stream failure does not lose a partial answer.
        tokens: List[str] = []
        started = False

        def _plain_stream():
            nonlocal started
            for token in chat_mod.iter_answer(session, query, hits):
                clean = _ANSI.sub("", token)
                if not started:
                    # Models often open with a newline; do not start the
                    # bubble with a blank line.
                    clean = clean.lstrip()
                    if not clean:
                        continue
                    started = True
                    thinking.empty()
                tokens.append(clean)
                yield clean

        try:
            answer = st.write_stream(_plain_stream(), cursor="▌")
            answer = answer.rstrip()
        except Exception as exc:
            thinking.empty()
            answer = "".join(tokens)
            note = f"Answer generation stopped: {exc}"
            if answer:
                st.markdown(f"_{note}_")
                answer = f"{answer}\n\n_{note}_"
            else:
                answer = note
                _render_notice(note)
            messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": labels,
                    "source_texts": texts,
                }
            )
            chat_mod.record_turn(session, query, hits, answer)
            return

        thinking.empty()
        if not answer:
            answer = "The backend returned an empty answer. Try again."
            _render_notice(answer)

        _render_sources(labels, texts)
        messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": labels,
                "source_texts": texts,
            }
        )
        chat_mod.record_turn(session, query, hits, answer)


def _handle_command_input(session: Session, line: str) -> None:
    """Run a slash command, then refresh the UI if it changed anything."""
    result = run_command(session, line)

    if result.clear:
        st.session_state["jr_messages"] = []
        st.rerun()

    messages = _messages()
    if result.text:
        messages.append({"role": "notice", "content": result.text})
        _render_notice(result.text)

    command = line.split()[0].lower() if line.split() else ""
    if command in _SETTINGS_COMMANDS:
        # /k, /source, … bypass the sidebar widgets; make them catch up.
        st.session_state["jr_widgets_dirty"] = True
        st.rerun()


# ---------------------------------------------------------------------
# App
# ---------------------------------------------------------------------

def main() -> None:
    # The chat stack is chatty (embedding weights, chromadb); the web UI
    # shows the conversation, not the plumbing.
    if not st.session_state.get("jr_logs_quiet"):
        chat_mod._quiet_logs()
        st.session_state["jr_logs_quiet"] = True

    st.markdown(_CSS, unsafe_allow_html=True)

    # Session state survives reruns of the Streamlit script.  Resolving the
    # backend is deliberately done once per session: re-probing LM Studio on
    # every rerun would stall the UI when nothing is listening.
    if "jobrag_session" not in st.session_state:
        try:
            st.session_state.jobrag_session = new_session("auto")
        except (LLMError, ValueError) as exc:
            st.error(f"could not configure a chat backend: {exc}")
            st.stop()
    session: Session = st.session_state.jobrag_session

    _init_widget_state(session)
    if st.session_state.pop("jr_widgets_dirty", False):
        _push_session_to_widgets(session)

    chunk_count = _render_sidebar(session)
    _render_header(session)

    messages = _messages()

    # The empty state must be clearable in the same run the first prompt
    # arrives, otherwise it would sit above the first message until the
    # next rerun.
    empty_slot = st.empty()
    suggested: Optional[str] = None
    if not messages:
        with empty_slot.container():
            st.markdown(_EMPTY_HTML, unsafe_allow_html=True)
            if chunk_count == 0:
                st.caption(
                    "The index is empty — run "
                    "`jobrag retriever build-index` first."
                )
            else:
                suggested = _render_suggestions()

    for message in messages:
        _render_message(message)

    prompt = st.chat_input("Ask about a post, qualification, age limit…")
    if not prompt and suggested:
        prompt = suggested
    if prompt:
        prompt = prompt.strip()
        if not prompt:
            return
        empty_slot.empty()
        if prompt.startswith("/"):
            _handle_command_input(session, prompt)
        else:
            _run_turn(session, prompt)


if __name__ == "__main__":
    main()
