"""Answer generation over retrieved chunks.

Two answerers share one context format so a citation like ``[2]`` means the
same thing in both:

``synthesize``
    Streams an answer from an LLM backend (``jobrag.llm``), grounded on the
    numbered context built by ``build_context``.
``extractive_answer``
    No model: picks the field lines that actually contain the query terms
    and quotes them with the same ``[n]`` markers.  This is the fallback
    when no backend is configured — it cannot invent a salary or an age
    limit, which matters more than fluency for recruitment facts.

Both are deliberately dumb about *retrieval*: the caller (the chat UI)
decides which chunks go in, so filtering, ``-k`` and index refresh stay in
one place.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

#: Grounding rules for the model.  Written for OCR'd Bangla circulars where a
#: wrong number is worse than a stiff sentence.
SYSTEM_PROMPT = """\
You are jobrag, an assistant answering questions about Bangladeshi government \
job circulars. The CONTEXT below is numbered chunks extracted by OCR from \
real circular PDFs.

Rules:
1. Answer ONLY from the CONTEXT. Never use outside knowledge and never invent \
a number (salary, age, vacancy count, date, fee). OCR is imperfect — if a \
figure looks garbled, quote it as written instead of correcting it.
2. Cite every factual claim inline as [1], [2], … matching the CONTEXT \
numbering. If you are not sure which chunk supports a claim, omit the claim.
3. Reply in the language of the question: Bangla question → Bangla answer, \
English → English, mixed → mixed. Keep Bangla digits (৩৫) as written.
4. If the CONTEXT does not answer the question, say plainly that the \
indexed circulars do not cover it. Do not guess.
5. Be direct: answer first, then the supporting details (post name, \
qualification, source). Short is better than complete-sounding.
"""

#: Words that carry no retrieval signal; dropped before matching so
#: "কোন পদে আছে" does not rank a chunk for containing "আছে".
_STOPWORDS = frozenset(
    "কি কোন কোনো এবং অথবা ও ওরা তারা আছে করে হবে না নয় থেকে জন্য সঙ্গে "
    "the a an of for in on to is are does do what which how and or".split()
)

#: Field lines are quoted verbatim, but a paragraph chunk can be a whole
#: page of prose — clip it around the first match instead.
_EXTRACTIVE_CLIP = 400


# ---------------------------------------------------------------------
# Context + messages
# ---------------------------------------------------------------------

def hit_label(index: int, hit: Dict[str, Any]) -> str:
    """``[3] NDR20261127 p.2 · সহকারী পরিচালক`` — used in prompts and UI."""
    meta = hit.get("metadata", {}) or {}
    page = int(meta.get("page", 0)) + 1
    label = f"[{index}] {meta.get('source_pdf', '?')} p.{page}"
    post = meta.get("post_name")
    if post:
        label += f" · {post}"
    return label


def build_context(hits: Sequence[Dict[str, Any]]) -> str:
    """Number the retrieved chunks into one CONTEXT block for the prompt."""
    blocks: List[str] = []
    for i, hit in enumerate(hits, 1):
        blocks.append(f"{hit_label(i, hit)}\n{hit.get('document', '')}")
    return "\n\n".join(blocks)


#: Conservative prompt-size estimate without shipping a tokenizer.  Measured
#: on the loaded gpt-oss model: ~0.59 tokens/Bangla char, ~0.27 tokens/Latin
#: char.  The small margin means a budgeted prompt usually fits on the first
#: try; a tokenizer that splits Bangla more finely still hits the reactive
#: retry in ``chat.iter_answer`` rather than failing the turn.
_TOKENS_PER_BANGLA_CHAR = 0.65
_TOKENS_PER_OTHER_CHAR = 0.30
_MESSAGE_OVERHEAD_TOKENS = 8


def estimate_tokens(text: str) -> int:
    """Approximate token count for a mixed Bangla/Latin prompt string."""
    if not text:
        return 0
    bangla = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff")
    other = len(text) - bangla
    return max(
        1,
        math.ceil(
            bangla * _TOKENS_PER_BANGLA_CHAR + other * _TOKENS_PER_OTHER_CHAR
        ),
    )


def _message_tokens(content: str) -> int:
    return estimate_tokens(content) + _MESSAGE_OVERHEAD_TOKENS


def _clip_to_tokens(text: str, max_tokens: int) -> str:
    """Longest prefix of *text* that fits *max_tokens*, with an ellipsis."""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    if lo <= 1:
        return ""
    clipped = text[:lo].rstrip()
    while clipped and estimate_tokens(clipped + "…") > max_tokens:
        clipped = clipped[:-1].rstrip()
    return clipped + "…" if clipped else ""


def _fit_context(hits: Sequence[Dict[str, Any]], max_tokens: Optional[int]) -> str:
    """Number as many hits as fit, dropping tail hits (never renumbering)."""
    if max_tokens is None:
        return build_context(hits)
    if max_tokens <= 0:
        return ""
    blocks: List[str] = []
    for i, hit in enumerate(hits, 1):
        block = f"{hit_label(i, hit)}\n{hit.get('document', '')}"
        candidate = "\n\n".join(blocks + [block])
        if estimate_tokens(candidate) <= max_tokens:
            blocks.append(block)
            continue
        if not blocks:
            clipped = _clip_to_tokens(block, max_tokens)
            if clipped:
                blocks.append(clipped)
        break
    return "\n\n".join(blocks)


def build_messages(
    query: str,
    hits: Sequence[Dict[str, Any]],
    history: Sequence[Dict[str, str]] = (),
    max_prompt_tokens: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Assemble the chat completion messages.

    ``history`` entries are ``{"query", "context", "answer"}`` dicts from
    *previous* turns.  Each is replayed with **its own** context: a citation
    ``[2]`` in an old answer must keep pointing at the chunk it referred to,
    not at whatever ranks second now.

    With *max_prompt_tokens* set (the backend's context window minus the
    reply budget), the current context is kept first and trimmed from the
    tail if needed, then recent history turns are replayed with their own
    contexts clipped to whatever budget remains.  Old citations are never
    renumbered, so a smaller local context window degrades gracefully
    instead of rejecting the second turn.
    """
    system = {"role": "system", "content": SYSTEM_PROMPT}
    if not max_prompt_tokens or max_prompt_tokens <= 0:
        messages: List[Dict[str, str]] = [system]
        for turn in history[-4:]:
            messages.append({
                "role": "user",
                "content": (
                    f"CONTEXT:\n{turn.get('context', '')}\n\n"
                    f"QUESTION: {turn['query']}"
                ),
            })
            messages.append({"role": "assistant", "content": turn.get("answer", "")})
        messages.append({
            "role": "user",
            "content": f"CONTEXT:\n{build_context(hits)}\n\nQUESTION: {query}",
        })
        return messages

    total = int(max_prompt_tokens)
    used = _message_tokens(SYSTEM_PROMPT)
    shell = f"CONTEXT:\n\n\nQUESTION: {query}"
    # Reserve room for the most recent turn's question + answer (not its
    # context) so a large current context cannot crowd out conversational
    # memory entirely.  Capped so the current question always keeps priority.
    history_reserve = 0
    if history:
        latest = history[-1]
        fixed = (
            _message_tokens(
                f"CONTEXT:\n\nQUESTION: {latest.get('query', '')}"
            )
            + _message_tokens(latest.get("answer", ""))
        )
        history_reserve = min(fixed, int(total * 0.35))
    context_budget = max(
        0, total - used - _message_tokens(shell) - history_reserve
    )
    current_context = _fit_context(hits, context_budget)
    current_content = f"CONTEXT:\n{current_context}\n\nQUESTION: {query}"
    current_tokens = _message_tokens(current_content)

    # Rounding in the estimator can still leave the current message a few
    # tokens over; shrink its context until it fits.
    while used + current_tokens > total and context_budget > 0:
        context_budget = max(0, context_budget - max(1, used + current_tokens - total))
        current_context = _fit_context(hits, context_budget)
        current_content = f"CONTEXT:\n{current_context}\n\nQUESTION: {query}"
        current_tokens = _message_tokens(current_content)

    remaining = max(0, total - used - current_tokens)
    chosen: List[Tuple[str, str]] = []
    for turn in reversed(list(history[-4:])):
        q = turn.get("query", "")
        answer = turn.get("answer", "")
        ctx = turn.get("context", "")
        prefix = "CONTEXT:\n"
        suffix = f"\n\nQUESTION: {q}"
        fixed = _message_tokens(prefix + suffix) + _message_tokens(answer)
        if fixed > remaining:
            break
        ctx_budget = remaining - fixed
        if estimate_tokens(ctx) > ctx_budget:
            ctx = _clip_to_tokens(ctx, max(0, ctx_budget - 2))
        content = prefix + ctx + suffix
        pair = _message_tokens(content) + _message_tokens(answer)
        if pair > remaining:
            excess = pair - remaining
            ctx = _clip_to_tokens(
                ctx, max(0, estimate_tokens(ctx) - excess - 2)
            )
            content = prefix + ctx + suffix
            pair = _message_tokens(content) + _message_tokens(answer)
            if pair > remaining:
                break
        chosen.append((content, answer))
        remaining -= pair

    messages = [system]
    for content, answer in reversed(chosen):
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": current_content})
    return messages


_UNSET = object()


def prompt_budget_of(client: Any) -> Optional[int]:
    """The client's context budget, from the client or its config."""
    budget = getattr(client, "prompt_budget", None)
    if budget is None:
        config = getattr(client, "config", None)
        if config is not None:
            budget = getattr(config, "prompt_budget", None)
    return budget


def synthesize(
    query: str,
    hits: Sequence[Dict[str, Any]],
    client: Any,
    history: Sequence[Dict[str, str]] = (),
    max_prompt_tokens: Any = _UNSET,
) -> Iterable[str]:
    """Stream the LLM's answer, one chunk at a time."""
    if max_prompt_tokens is _UNSET:
        max_prompt_tokens = prompt_budget_of(client)
    return client.stream(
        build_messages(query, hits, history, max_prompt_tokens=max_prompt_tokens)
    )


# ---------------------------------------------------------------------
# Extractive answerer (no model)
# ---------------------------------------------------------------------

def _query_terms(query: str) -> List[str]:
    """Content words of the query, case-folded.

    Bangla is whitespace-tokenised here, which is enough for the query shapes
    this CLI sees (``কম্পিউটার অপারেটর``, ``বয়সসীমা ৩৫``).  Stopwords are
    dropped unless nothing else remains.
    """
    raw = [w.strip("?.!,:;()\"'“”‘’").casefold() for w in query.split()]
    words = [w for w in raw if len(w) >= 2 and w not in _STOPWORDS]
    return words or [w for w in raw if len(w) >= 2]


def _clip_around(text: str, term: str, width: int = _EXTRACTIVE_CLIP) -> str:
    """Return *text* clipped to *width* chars centred on the first *term*."""
    if len(text) <= width:
        return text
    at = text.casefold().find(term)
    if at < 0:
        return text[:width] + " …"
    start = max(0, at - width // 3)
    end = min(len(text), start + width)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def extractive_answer(query: str, hits: Sequence[Dict[str, Any]]) -> str:
    """Quote the retrieved chunks that actually contain the query terms.

    Returns a plain-text answer whose ``[n]`` markers match
    ``format_sources``/``hit_label`` numbering.  Never invents content: it
    only repeats bytes that are already in the index.
    """
    terms = _query_terms(query)
    if not terms or not hits:
        return "No matching information found in the indexed circulars."

    selected: List[Tuple[int, Dict[str, Any], List[str]]] = []
    seen_lines: set = set()
    for i, hit in enumerate(hits, 1):
        text = hit.get("document", "")
        folded = text.casefold()
        matched = [t for t in terms if t in folded]
        if not matched:
            continue

        meta = hit.get("metadata", {}) or {}
        if meta.get("kind") == "record":
            # Keep only the labelled field lines that carry a matched term.
            lines = [
                line for line in text.splitlines()
                if any(t in line.casefold() for t in matched)
            ]
            if not lines:  # term spans lines (OCR wrapped a value)
                lines = text.splitlines()[:4]
        else:
            lines = [_clip_around(text, matched[0])]

        lines = [
            line if len(line) <= _EXTRACTIVE_CLIP
            else line[:_EXTRACTIVE_CLIP] + " …"
            for line in lines[:8]
        ]
        # The same posting often repeats across pages of one circular —
        # quote it once instead of five times.
        fresh = [line for line in lines if line not in seen_lines]
        if not fresh:
            continue
        seen_lines.update(fresh)
        selected.append((i, meta, fresh))

    if not selected:
        # Retrieval did return rows, so the index exists; the mismatch is
        # vocabulary (often an English question over Bangla circulars).
        return (
            "None of the retrieved chunks contain the query terms — the "
            "index is built, but the closest postings use different "
            "wording. Try shorter keywords (Bangla or English), e.g. "
            "`সহকারী শিক্ষক` or `বয়সসীমা`."
        )

    parts = ["From the indexed circulars:"]
    for index, meta, lines in selected:
        page = int(meta.get("page", 0)) + 1
        head = f"{meta.get('source_pdf', '?')} p.{page}"
        if meta.get("post_name"):
            head += f" · {meta['post_name']}"
        parts.append(f"\n[{index}] {head}")
        parts.extend(f"  {line}" for line in lines)
    return "\n".join(parts)


def format_sources(hits: Sequence[Dict[str, Any]]) -> str:
    """The sources panel shown under an answer."""
    if not hits:
        return ""
    lines = ["sources:"]
    for i, hit in enumerate(hits, 1):
        lines.append(f"  {hit_label(i, hit)}")
    return "\n".join(lines)
