"""Chat core over the index (library for the Streamlit web UI).

The turn logic lives here: every turn retrieves, builds a numbered
context, answers, and shows sources.  Slash commands (``/k``, ``/source``,
``/post``, ``/max-age``, ``/filter off``, ``/sources``, ``/model``,
``/clear``) reconfigure the session.  The chat *interface* is the
Streamlit app in ``app.py`` at the repository root.

Backend selection (``jobrag.llm``): ``auto`` prefers a reachable LM Studio
server, then a cloud key from ``.env``, then falls back to the extractive
answerer so the command always works — even with nothing configured.

Every turn: retrieve → build context → answer → show sources.  Structured
filters (``/source``, ``/post``, ``/max-age``) narrow the retrieval, never
the prompt, so the model only ever sees chunks that already match.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .answer import (
    build_context,
    estimate_tokens,
    extractive_answer,
    format_sources,
    prompt_budget_of,
    synthesize,
)
from .jobs_db import (
    JobQuery,
    StructuredResult,
    format_structured_answer,
    query_jobs,
    result_to_hits,
)
from .llm import (
    LLMClient,
    LLMConfig,
    LLMError,
    context_limit_from_error,
    is_context_length_error,
)
from .retriever import RETRIEVAL_MODES, build_where, retrieve
from .router import RouteDecision, route_query

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Quiet logging: a chat interface shows the answer, not the plumbing
# ---------------------------------------------------------------------

# Per-request / per-load chatter from the stack behind us.  Their *errors*
# still matter, so they are capped at ERROR rather than disabled.
_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "openai",
    "huggingface_hub",
    "sentence_transformers",
    "chromadb",
)


class _DropNoise(logging.Filter):
    """Drop chatty third-party records at the handler.

    Attached to the root *handlers* rather than set as a logger level:
    huggingface_hub resets its own library level on import (after we run),
    which would silently undo a level set here.  Handler filters are
    consulted at emit time and cannot be overridden by the library.
    Errors are never dropped — only the warning-level chatter is.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.ERROR:
            return True
        return not record.name.startswith(_NOISY_LOGGERS)


def _quiet_logs() -> None:
    """Silence INFO logs for the duration of a chat session.

    The root logger drops to WARNING so ``jobrag.llm`` warnings — the
    extractive fallback notice, a malformed ``JOBRAG_TEMPERATURE`` — still
    reach the user, while the per-turn ``vector_store``/``retriever``/``httpx``
    INFO lines disappear.

    Third-party *warnings* (huggingface_hub's server-supplied "unauthenticated
    requests" notice) are pure noise here and are dropped by a handler-level
    filter: a plain logger level cannot do that job, because huggingface_hub
    resets its own library level when it is imported — which happens after
    this runs, on the first query — and would silently undo it.  Genuine
    errors pass through the filter untouched.

    the chat UI's verbose toggle skips this, which is how you get the logs back.
    """
    logging.getLogger().setLevel(logging.WARNING)
    noise = _DropNoise()
    for handler in logging.getLogger().handlers:
        handler.addFilter(noise)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    # The embedding model's tqdm bars ("Loading weights", hub downloads) —
    # huggingface_hub/transformers read this at import time, and they are
    # imported later, on the first query, so setting it here still lands.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    # huggingface_hub attaches its *own* bare StreamHandler to its library
    # logger at import (after we run), so a handler filter on root cannot
    # reach those records — its own verbosity env var can: level ERROR makes
    # the record die at the source, handler or not.  Server-supplied
    # X-HF-Warning notices ("You are sending unauthenticated requests…")
    # arrive exactly this way.
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")


# ---------------------------------------------------------------------
# Answer rendering: markdown markers are made terminal-safe as tokens
# stream (the web UI captures the same output and shows the raw answer)
# ---------------------------------------------------------------------

_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

_BENGALI_START, _BENGALI_END = 0x0980, 0x09FF   # Bengali block
_VIRAMA = "্"                                          # U+09CD


def _cluster_start(text: str) -> int:
    """Index where the trailing Bengali grapheme cluster begins.

    Model tokens split clusters all the time (observed live:
    ``…প্রোগ`` | ``্ৰামার``), and writing the consonant before its
    hasant/matras arrive makes the terminal flash a detached mark — the
    "broken akar" look.  So a cluster is only ever written whole: the
    trailing cluster is held back until the next token extends it (or
    ``close()`` flushes it).

    Latin, digits and ``*`` markers never trigger a hold — they carry no
    shaping, and holding them would split markdown markers.
    """
    if not text or not (_BENGALI_START <= ord(text[-1]) <= _BENGALI_END):
        return len(text)
    i = len(text)
    while i > 0:
        ch = text[i - 1]
        if unicodedata.category(ch) in ("Mn", "Mc", "Me"):
            i -= 1                      # matra / hasant join the cluster
            continue
        if _BENGALI_START <= ord(ch) <= _BENGALI_END:
            i -= 1                      # take this base as well
            if i == 0 or text[i - 1] != _VIRAMA:
                break                   # it was the anchor — stop here
            continue                    # conjunct: keep going through ্
        break                           # Latin / digits / markers: outside
    return i


def _render_bold(text: str) -> str:
    """Turn ``**bold**`` into ANSI bold — or plain text when colors are off."""
    return _BOLD.sub(lambda m: _bold(m.group(1)), text)


class _MarkdownStream:
    """Print a streaming answer, converting ``**bold**`` as it completes.

    A ``**`` can straddle two model tokens, so a possibly-unfinished marker
    is held back until the next token proves otherwise — otherwise the
    terminal would flash literal asterisks mid-sentence (``**০১**``), which
    is exactly the defect this exists to fix.
    """

    def __init__(self, out=sys.stdout) -> None:
        self._out = out
        self._buf = ""

    def feed(self, text: str) -> None:
        self._buf += text
        md_cut = self._safe_cut()
        if not md_cut:
            return
        # Never cut inside the trailing Bengali cluster either — two
        # independent constraints, both satisfied by cutting at the
        # earlier of the two points.
        cut = _cluster_start(self._buf[:md_cut])
        if cut:
            print(_render_bold(self._buf[:cut]), end="", flush=True, file=self._out)
            self._buf = self._buf[cut:]

    def close(self) -> None:
        if self._buf:
            # Anything unmatched at the end is a stray marker, not content.
            tail = _render_bold(self._buf).replace("**", "")
            print(tail, end="", flush=True, file=self._out)
            self._buf = ""

    def _safe_cut(self) -> int:
        if self._buf.count("**") % 2:      # an unclosed marker — hold from it
            return self._buf.rfind("**")
        if self._buf.endswith("*") and not self._buf.endswith("**"):
            # A lone trailing * might be the first half of the next **.
            # (A buffer ending in ** has a *completed* pair — count is even
            # here — so it must not be held back.)
            return len(self._buf) - 1
        return len(self._buf)


# ---------------------------------------------------------------------
# Terminal styling (never a TTY → never an escape code)
# ---------------------------------------------------------------------

_NO_COLOR = bool(os.environ.get("NO_COLOR"))


def _c(code: str, text: str) -> str:
    if _NO_COLOR or not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def _dim(text: str) -> str:
    return _c("2", text)


def _bold(text: str) -> str:
    return _c("1", text)


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------

@dataclass
class Filters:
    """Structured retrieval filters, settable from the web UI."""

    source: Optional[str] = None
    post: Optional[str] = None
    max_age: Optional[int] = None

    def where(self):
        return build_where(source=self.source, max_age=self.max_age)

    def describe(self) -> str:
        bits = []
        if self.source:
            bits.append(f"source={self.source}")
        if self.post:
            bits.append(f"post~{self.post}")
        if self.max_age is not None:
            bits.append(f"age≤{self.max_age}")
        return ", ".join(bits) if bits else "none"

    def is_empty(self) -> bool:
        return not (self.source or self.post or self.max_age is not None)


@dataclass
class Session:
    """Everything that survives across turns in the web UI."""

    config: LLMConfig
    #: Chunks per answer.  15 covers the measured worst-case rank (12) on the
    #: eval set while ``build_messages`` still clips the prompt to the model's
    #: window; raising it only helps after raising LM Studio's context.
    top_k: int = 15
    mode: str = "hybrid"
    filters: Filters = field(default_factory=Filters)
    history: List[Dict[str, str]] = field(default_factory=list)
    last_hits: Sequence[Dict[str, Any]] = field(default_factory=list)
    last_answer: str = ""
    _client: Optional[LLMClient] = field(default=None, repr=False, compare=False)

    @property
    def client(self) -> Optional[LLMClient]:
        """Lazily built — the extractive backend never constructs one."""
        if self.config.backend == "extractive":
            return None
        if self._client is None:
            self._client = LLMClient(self.config)
        return self._client


# ---------------------------------------------------------------------
# Structured path (exhaustive lists / counts / numeric filters)
# ---------------------------------------------------------------------

@dataclass
class StructuredAnswer:
    """A deterministic structured-DB answer, with citation-compatible hits."""

    decision: RouteDecision
    result: StructuredResult
    hits: List[Dict[str, Any]]
    answer: str


def _merge_filters(spec: JobQuery, filters: Optional[Filters]) -> JobQuery:
    """Apply session/CLI filters on top of a router-built :class:`JobQuery`."""
    merged = replace(
        spec,
        extra_post_contains=(
            list(spec.extra_post_contains)
            if spec.extra_post_contains
            else spec.extra_post_contains
        ),
        qualification_terms=(
            list(spec.qualification_terms)
            if spec.qualification_terms
            else spec.qualification_terms
        ),
    )
    if filters is None:
        return merged
    if filters.source:
        merged.source_pdf = filters.source
    if filters.post:
        extras = list(merged.extra_post_contains or [])
        extras.append(filters.post)
        merged.extra_post_contains = extras
    if filters.max_age is not None:
        merged.max_age = (
            int(filters.max_age)
            if merged.max_age is None
            else min(int(merged.max_age), int(filters.max_age))
        )
    return merged


def structured_lookup(
    query: str,
    filters: Optional[Filters] = None,
    db_path: Optional[str | Path] = None,
) -> Optional[StructuredAnswer]:
    """Route *query* to the structured DB, or return None for RAG.

    Exhaustive list/count/filter questions are answered deterministically from
    SQLite; open-ended fact questions return None and stay on hybrid RAG.
    """
    decision = route_query(query)
    if not decision.structured:
        return None
    spec = _merge_filters(decision.query, filters)
    result = query_jobs(spec, aggregate=decision.aggregate, db_path=db_path)
    return StructuredAnswer(
        decision=decision,
        result=result,
        hits=result_to_hits(result),
        answer=format_structured_answer(query, result),
    )


def structured_for(session: Session, query: str) -> Optional[StructuredAnswer]:
    """Structured lookup under the session's current filters."""
    return structured_lookup(query, session.filters)


#: Exhaustive structured lists can have hundreds of rows; the full hits stay
#: in ``session.last_hits`` (for the sources panel), but only a prefix whose
#: rendered context fits this budget is replayed to the LLM on later turns.
_HISTORY_CONTEXT_TOKENS = 1500


def history_context_hits(
    hits: Sequence[Dict[str, Any]],
    max_tokens: int = _HISTORY_CONTEXT_TOKENS,
) -> List[Dict[str, Any]]:
    """Prefix of *hits* whose context fits *max_tokens* (citation order kept)."""
    if not hits or max_tokens <= 0:
        return []
    selected: List[Dict[str, Any]] = []
    for hit in hits:
        trial = selected + [hit]
        if selected and estimate_tokens(build_context(trial)) > max_tokens:
            break
        selected.append(hit)
        if estimate_tokens(build_context(selected)) > max_tokens:
            break
    return selected


# ---------------------------------------------------------------------
# Conversational context (follow-up resolution)
# ---------------------------------------------------------------------

#: Words that point back at an earlier turn instead of naming their own
#: topic.  Covers Bangla, romanised Bangla ("Banglish"), and English.
_ANAPHORA_TOKENS = frozenset("""
    সেখানে সেখান সেখানের সেখানকার ওখানে ওখান ওখানের ওখানকার
    এখানে এখান এখানের এখানকার তেখানে তেখানে ঐখানে
    সেই সেইটা সেটা সেটার সেটি সেটির ওই ওটা ওটার এই এটা এটার এটি এটির
    ঐ উক্ত পূর্বের আগের উপরের একই তার তাঁদের তাদের এদের ওদের
    এর ওর এগুলোর সেগুলোর ওগুলোর এগুলো সেগুলো ওগুলো
    okhane oikhane oikhan okhan shekhane sekhane sekhan ekhane eikhane eikhan
    oita oitar sheta shetar seta setar eita eitar eta etar sei oi ei
    tar tader eder oder er or egulo segulo ogulo eigulo
    upore uporer ager shei
    there that this those these it its they them their same above previous
    earlier aforementioned
""".split())

#: Words a follow-up can consist of once the topic is omitted: question
#: words, request verbs, and field names.  A query made only of these (plus
#: stopwords) is elliptical — "লিংক দাও", "apply er link", "what is the
#: deadline?" — and relies on the previous turn for its topic.  A query
#: containing any other word ("Assistant Teacher", "Bangladesh police")
#: names its own topic and is left alone.
_GENERIC_TOKENS = frozenset("""
    link links url urls website websites site sites apply application online
    form deadline date last salary pay scale grade fee fees age limit
    qualification qualifications eligibility experience vacancy vacancies
    post posts job jobs circular circulars notice details detail information
    info how many much what when where which who why please give send show
    tell me my can could will would should get have has was were is are do
    does the a an of for in on to and or about also take
    koto koy koyti kotota kokhon kothay kivabe kemne ki kii dao dau den din
    de diye bolo bolun abedon abedoner beton betoner boyos boyosheema
    boyosima pod podder chakri ta ti gulo gulor gulote e er o ar
    লিংক লিঙ্ক ওয়েবসাইট ওয়েবসাইট সাইট আবেদন আবেদনের আবেদনপত্র আবেদনপত্রের
    অনলাইন ফরম ফরমের শেষ তারিখ তারিখের বেতন বেতনের স্কেল গ্রেড ফি বয়স বয়সের
    বয়সসীমা বয়সসীমার যোগ্যতা যোগ্যতার অভিজ্ঞতা অভিজ্ঞতার পদ পদের পদটা পদগুলো
    পদগুলোর শূন্যপদ শূন্যপদের বিজ্ঞপ্তি বিজ্ঞপ্তির চাকরি চাকরির তথ্য তথ্যের
    বিস্তারিত নিয়ম নিয়মাবলী নিয়মের কত কয় কয়টি কতটা কতটি কখন কোথায় কীভাবে
    কিভাবে কী কি কেন কোন কোনটি দাও দিন দেও বলুন বলো জানাও জানান দেখাও দেখান
    এবং আর ও এর ওর তার এই সেই টা টি গুলো গুলোর গুলোতে হবে করতে করব পারব পারি
""".split())


def _memory_tokens(text: str) -> List[str]:
    """Case-folded whitespace tokens, punctuation stripped (Bangla-safe)."""
    stripped = (
        ".,?!:;()[]{}\"'“”‘’।"
    )
    tokens = [
        token.strip(stripped)
        for token in (text or "").casefold().split()
    ]
    return [token for token in tokens if token]


def is_follow_up(query: str) -> bool:
    """Does *query* lean on an earlier turn for its topic?

    Two signals: an anaphoric word ("okhane", "সেখানে", "that", "its"), or
    an elliptical request made only of field/question/request words
    ("apply er link dau", "what is the deadline?").  A query that names its
    own subject is not a follow-up, so topic switches still retrieve alone.
    """
    tokens = _memory_tokens(query)
    if not tokens:
        return False
    if any(token in _ANAPHORA_TOKENS for token in tokens):
        return True
    return all(token in _GENERIC_TOKENS for token in tokens)


def resolve_query(session: Session, query: str) -> str:
    """Make a follow-up self-contained using the previous turn's topic.

    ``"okhane apply er link dau"`` becomes ``"bangladesh police e abedon
    kora jabe? — okhane apply er link dau"`` so both retrieval and the model
    know what "there" refers to.  Standalone questions and the first turn
    are returned unchanged.
    """
    text = (query or "").strip()
    if not text or not session.history or not is_follow_up(text):
        return text
    for turn in reversed(session.history[-4:]):
        previous = str(
            turn.get("resolved_query") or turn.get("query") or ""
        ).strip()
        if not previous:
            continue
        if text.casefold() in previous.casefold():
            return previous
        return f"{previous} — {text}"
    return text


def _memory_snippet(text: str, limit: int = 400) -> str:
    """Clipped plain-text tail of a previous answer for the search query."""
    clean = re.sub(r"\[\d+\]", " ", text or "")
    clean = clean.replace("**", " ")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:limit]


def retrieval_query(session: Session, query: str) -> str:
    """The search text for *query*, resolved against the previous turn.

    Follow-ups carry the previous question **and** a clipped previous answer
    into the search: the answer is in the corpus's own Bangla/English
    wording, so romanised follow-ups ("okhane apply er link dau") still find
    the Police circular the previous turn was about.  Non-follow-ups search
    with the raw query, so topic switches are unaffected.
    """
    text = (query or "").strip()
    if not text or not session.history or not is_follow_up(text):
        return query
    resolved = resolve_query(session, query)
    answer = _memory_snippet(str(session.history[-1].get("answer", "")))
    parts = [resolved] if resolved else []
    if answer:
        parts.append(answer)
    combined = " ".join(parts)
    if text.casefold() not in combined.casefold():
        parts.append(text)
    return " ".join(parts)


# ---------------------------------------------------------------------
# One turn
# ---------------------------------------------------------------------

def retrieve_for(session: Session, query: str) -> List[Dict[str, Any]]:
    """Run the current query through the current filters.

    Follow-up questions are resolved with the previous turn's topic first so
    "okhane ..." searches the subject the conversation was about.
    """
    return retrieve(
        retrieval_query(session, query),
        top_k=session.top_k,
        where=session.filters.where(),
        post=session.filters.post,
        mode=session.mode,
    )


def iter_answer(session: Session, query: str, hits: Sequence[Dict[str, Any]]):
    """Yield the answer to *query* over *hits*, backend permitting.

    Falls back to the extractive answerer when the configured backend fails
    *before* any token was printed, so a dead LM Studio server degrades into
    a useful quotation instead of a stack trace.
    """
    client = session.client
    question = resolve_query(session, query)
    if client is None:
        yield extractive_answer(question, hits)
        return

    budget = prompt_budget_of(client)
    retries = 0
    while True:
        emitted = 0
        try:
            for token in synthesize(
                question, hits, client, session.history,
                max_prompt_tokens=budget,
            ):
                emitted += 1
                yield token
            return
        except LLMError as exc:
            if emitted:
                # Nothing honest to do mid-stream: keep what we have and say why.
                yield f"\n\n{_dim(f'! backend failed after {emitted} tokens: {exc}')}"
                return
            if is_context_length_error(exc) and retries < 2:
                # The prompt overflowed the server's window despite (or
                # without) the estimator.  Retry tighter before giving up.
                # Prefer the server's own reported limit: when context
                # auto-detection failed at session start (budget is None),
                # guessing 2500 can still be too big for a 4k window.
                retries += 1
                ceiling = context_limit_from_error(exc)
                if ceiling:
                    reply = int(getattr(getattr(client, "config", None), "max_tokens", 1024))
                    ceiling = max(400, ceiling - max(256, reply) - 64)
                    # The estimator can undercount on some tokenizers; keep
                    # a margin instead of filling the whole window.
                    ceiling = int(ceiling * 0.8)
                    budget = min(int(budget * 0.6), ceiling) if budget else ceiling
                else:
                    budget = int(budget * 0.6) if budget else 2500
                budget = max(400, budget)
                _logger.info(
                    "prompt exceeded the context window; retrying with a "
                    "%d-token prompt budget",
                    budget,
                )
                continue
            _logger.info("backend failed, falling back to extractive: %s", exc)
            yield f"{_dim(f'! {exc}')}\n\n"
            yield extractive_answer(question, hits)
            return


def no_hits_message(session: Session) -> str:
    """The answer shown when retrieval returns nothing.

    Kept next to ``run_turn`` so the CLI and the web UI explain an empty
    result identically — the UI calls this directly instead of retrieving
    twice just to reuse ``run_turn``.
    """
    message = "No matching chunks"
    if not session.filters.is_empty():
        message += f" under filters ({session.filters.describe()})"
    return message + ". Try `/filter off` or a different phrasing."


def record_turn(
    session: Session,
    query: str,
    hits: Sequence[Dict[str, Any]],
    answer: str,
    context_hits: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    """Record a completed turn for the next prompt's history replay.

    Both ``run_turn`` (CLI) and the Streamlit UI call this, so multi-turn
    context and the per-turn citation numbering cannot drift between the
    two interfaces.  ``context_hits`` may be a prefix of *hits* for huge
    structured lists; citation numbers are preserved because numbering is
    positional over the prefix.
    """
    if context_hits is None:
        context_hits = hits
    resolved = resolve_query(session, query)
    session.last_answer = answer
    session.history.append({
        "query": query,
        "resolved_query": resolved,
        "context": build_context(context_hits),
        "answer": answer,
    })
    session.history = session.history[-8:]


def run_turn(session: Session, query: str, out=sys.stdout) -> str:
    """Retrieve, answer, record history.  Returns the full answer text."""
    structured = structured_for(session, query)
    if structured is not None:
        hits = structured.hits
        session.last_hits = hits
        answer = structured.answer
        print(answer, file=out)
        if hits:
            print(_dim(format_sources(hits)), file=out)
        print(file=out)
        if hits:
            record_turn(
                session, query, hits, answer,
                context_hits=history_context_hits(hits),
            )
        else:
            session.last_answer = answer
        return answer

    hits = retrieve_for(session, query)
    session.last_hits = hits

    if not hits:
        message = no_hits_message(session)
        print(message, file=out)
        session.last_answer = message
        return message

    parts: List[str] = []
    stream = _MarkdownStream(out)
    for token in iter_answer(session, query, hits):
        parts.append(token)
        stream.feed(token)
    stream.close()
    print(file=out)

    answer = "".join(parts)
    print(_dim(format_sources(hits)), file=out)
    print(file=out)

    record_turn(session, query, hits, answer)
    return answer


# ---------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------

_HELP = """\
commands
  /help              show this help
  /k [N]             show or set results per question (default 5)
  /mode [hybrid|semantic|bm25]  show or switch the retriever
  /source [STEM]     restrict to one PDF, e.g. /source NDR20261127
  /post [TEXT]       restrict to post names containing TEXT
  /max-age [N]       only postings with age limit ≤ N years
  /filter off        drop all structured filters
  /sources           re-show the sources of the last answer
  /model             show the backend in use
  /clear             forget the conversation (keeps filters)

anything else is answered over the retrieved chunks; exhaustive
list/count/filter questions use the structured job database."""


def _handle_command(session: Session, line: str, out=sys.stdout) -> bool:
    """Handle a slash command.  Returns False when the UI should exit."""
    parts = line.split()
    cmd, args = parts[0].lower(), parts[1:]

    if cmd in ("/quit", "/exit"):
        return False

    if cmd == "/help":
        print(_HELP, file=out)
    elif cmd == "/clear":
        session.history.clear()
        session.last_hits = ()
        session.last_answer = ""
        print(_dim("conversation cleared"), file=out)
    elif cmd == "/sources":
        if session.last_hits:
            print(format_sources(session.last_hits), file=out)
        else:
            print(_dim("nothing retrieved yet"), file=out)
    elif cmd == "/model":
        print(session.config.describe(), file=out)
    elif cmd == "/k":
        if not args:
            print(f"k = {session.top_k}", file=out)
        else:
            try:
                session.top_k = max(1, min(50, int(args[0])))
                print(f"k = {session.top_k}", file=out)
            except ValueError:
                print("usage: /k [N]", file=out)
    elif cmd == "/mode":
        if not args:
            print(f"mode = {session.mode}", file=out)
        elif args[0].lower() in RETRIEVAL_MODES:
            session.mode = args[0].lower()
            print(f"mode = {session.mode}", file=out)
        else:
            print(
                f"usage: /mode {'|'.join(RETRIEVAL_MODES)}", file=out
            )
    elif cmd == "/source":
        if not args:
            print(f"source = {session.filters.source or 'any'}", file=out)
        else:
            session.filters.source = args[0]
            print(f"source = {args[0]}", file=out)
    elif cmd == "/post":
        if not args:
            print(f"post = {session.filters.post or 'any'}", file=out)
        else:
            session.filters.post = " ".join(args)
            print(f"post ~ {session.filters.post}", file=out)
    elif cmd == "/max-age":
        if not args:
            print(f"max-age = {session.filters.max_age or 'any'}", file=out)
        else:
            try:
                session.filters.max_age = int(args[0])
                print(f"max-age ≤ {session.filters.max_age}", file=out)
            except ValueError:
                print("usage: /max-age [N]", file=out)
    elif cmd == "/filter":
        if args and args[0].lower() in ("off", "none", "clear"):
            session.filters = Filters()
            print(_dim("filters cleared"), file=out)
        else:
            print(f"filters = {session.filters.describe()}", file=out)
    else:
        print(f"unknown command: {cmd} — try /help", file=out)
    return True
