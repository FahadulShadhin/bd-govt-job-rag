"""Turn layout-aware OCR blocks into markdown / plain text.

Two table renderings are supported:

``records``
    Each table row becomes a run of ``**Header:** value`` lines separated by a
    blank line. Every field keeps its label, so a row is a self-contained
    record -- ideal for embedding, because a retriever matching "কম্পিউটার
    অপারেটর" lands on the whole job posting rather than half a table row.

    Long tables in these circulars break across page boundaries, which leaves a
    trailing row holding a single cell. Those fragments are stitched back onto
    the record they belong to instead of becoming a bogus all-blank record.

``markdown``
    A faithful GitHub-flavoured markdown table. Nicer to read by hand, but a
    single cell (e.g. a long শিক্ষাগত যোগ্যতা paragraph) makes rows hundreds of
    characters wide, which chunks badly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import DROP_LABELS
from .htmlfrag import Paragraph, Table, parse_fragment
from .ocr.base import PageOCR

#: OCR labels that should become markdown headings rather than body text.
_HEADING_LEVELS = {
    "title": "#",
    "subtitle": "##",
    "sectionheader": "##",
    "sectiontitle": "##",
    "header": "##",
    "heading": "##",
}

_MULTI_BLANK = re.compile(r"\n{3,}")


def _heading_level(label: str) -> str | None:
    return _HEADING_LEVELS.get(label.strip().lower())


def _md_cell(value: str) -> str:
    """Make a value safe inside a single markdown table cell."""
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _inline(value: str) -> str:
    """Collapse a value onto one line for a ``**key:** value`` bullet."""
    return " ".join(value.split())


def render_table_markdown(table: Table) -> str:
    header = "| " + " | ".join(_md_cell(h) for h in table.headers) + " |"
    rule = "| " + " | ".join("---" for _ in table.headers) + " |"
    rows = ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in table.rows]
    return "\n".join([header, rule, *rows])


def render_table_records(table: Table) -> list[tuple[str, bool, str | None]]:
    """Render one chunk per row as ``(text, is_continuation, header)``.

    ``header`` names the field a continuation fragment belongs to, so the
    caller can merge it back into that field instead of dangling it at the
    end of the record.

    ``table.positional_headers`` marks labels that ``htmlfrag`` *fabricated*
    because the source table had no ``<th>`` row at all.  Inventing
    ``**Column 1:**`` labels adds noise without information (and fails the
    "no stray Column N" sanity check), so those rows are emitted as bare
    values instead -- the cells are self-describing (serial, prose, date).
    """
    synthetic = table.positional_headers
    chunks: list[tuple[str, bool, str | None]] = []
    for row in table.rows:
        pairs = [
            (header, value)
            for header, value in zip(table.headers, row)
            if value.strip()
        ]
        if not pairs:
            continue
        if len(pairs) == 1:
            # A single surviving cell is almost always the rest of a row that
            # crossed a page boundary -- keep the value, drop the empty labels.
            value = _inline(pairs[0][1])
            header = None if synthetic else _inline(pairs[0][0])
            chunks.append((value, True, header))
            continue
        if synthetic:
            chunks.append(("\n".join(_inline(v) for _, v in pairs), False, None))
            continue
        chunks.append(
            (
                "\n".join(
                    f"**{_inline(header)}:** {_inline(value)}" for header, value in pairs
                ),
                False,
                None,
            )
        )
    return chunks


def _is_record(chunk: str) -> bool:
    return chunk.startswith("**") and "\n**" in chunk


def _stitch(record: str, tail: str, header: str | None) -> str:
    """Append a page-break tail to the field it was cut from.

    The tail of a split qualification cell should extend the
    ``**শিক্ষাগত যোগ্যতা:**`` line, not appear as a bare line after the
    salary field. If the field cannot be located, fall back to the record end.
    """
    if header:
        prefix = f"**{header}:**"
        lines = record.split("\n")
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].startswith(prefix):
                lines[i] = f"{lines[i]} {tail}"
                return "\n".join(lines)
    return f"{record}\n{tail}"


def _carry_headers(
    fragment: Table, previous: list[str] | None
) -> tuple[Table, list[str]]:
    """Reuse the previous table's headers for a headerless continuation.

    A long table breaks across pages and Surya does not repeat the ``<tr><th>``
    row on the next page, which would otherwise label every field "Column 6".
    Only applies to tables that sit directly after another table, so an
    unrelated headerless table cannot inherit the wrong labels.
    """
    if (
        fragment.positional_headers
        and previous is not None
        and len(previous) == len(fragment.headers)
    ):
        return (
            Table(headers=previous, rows=fragment.rows, positional_headers=False),
            previous,
        )
    return fragment, fragment.headers


def _iter_fragments(
    pages: list[PageOCR],
    drop_labels: tuple[str, ...] = DROP_LABELS,
):
    """Walk every page/block in reading order, yielding ``(page, label, fragment)``.

    Page furniture is skipped, headers are carried across page breaks, and
    empty paragraphs are dropped.  This is the *only* place that walk exists,
    so ``render_pages`` and the Stage 2 chunker cannot disagree about what a
    document contains.
    """
    prev_headers: list[str] | None = None
    for page in sorted(pages, key=lambda p: p.page):
        for block in sorted(page.blocks, key=lambda b: (b.reading_order, b.bbox[1])):
            if block.label in drop_labels:
                continue
            for fragment in parse_fragment(block.html):
                if isinstance(fragment, Paragraph):
                    if not fragment.text:
                        continue
                    # A paragraph resets header carry-over (invariant 7).
                    prev_headers = None
                elif fragment.rows:
                    fragment, prev_headers = _carry_headers(fragment, prev_headers)
                else:
                    # Header-only table: keep it, but don't touch the carry state.
                    pass
                yield page.page, block.label, fragment


@dataclass(frozen=True)
class Segment:
    """One renderable/runnable unit of a document, with provenance.

    ``kind`` is one of:

    ``heading``
        A short block under a heading label; rendered as ``## text``.
    ``paragraph``
        Body text (eligibility notes, deadlines, instructions).
    ``record``
        One table row as ``**label:** value`` lines -- a complete job posting.
    ``table``
        A whole markdown table (only produced for ``table_style="markdown"``).
    """

    kind: str
    text: str
    page: int  #: 0-based page index
    label: str = ""  #: OCR block label that produced it


def iter_segments(
    pages: list[PageOCR],
    table_style: str = "records",
    drop_labels: tuple[str, ...] = DROP_LABELS,
) -> list[Segment]:
    """Turn pages into an ordered list of segments.

    This is the single source of truth shared by ``render_pages`` (which joins
    the segments into ``document.md``) and ``jobrag.chunking`` (which turns the
    same segments into embeddable chunks).  Chunk boundaries therefore match
    what a reader sees in the rendered document, and the header-carry /
    page-break stitching invariants hold for both.
    """
    segments: list[Segment] = []
    for page_no, label, fragment in _iter_fragments(pages, drop_labels):
        if isinstance(fragment, Paragraph):
            level = _heading_level(label)
            if level and len(fragment.text) < 200:
                segments.append(Segment("heading", fragment.text, page_no, label))
            else:
                segments.append(Segment("paragraph", fragment.text, page_no, label))
            continue

        if table_style == "markdown":
            segments.append(
                Segment("table", render_table_markdown(fragment), page_no, label)
            )
            continue

        for text, is_continuation, header in render_table_records(fragment):
            if (
                is_continuation
                and segments
                and segments[-1].kind == "record"
                and _is_record(segments[-1].text)
            ):
                prev = segments[-1]
                segments[-1] = Segment(
                    "record", _stitch(prev.text, text, header), prev.page, prev.label
                )
            else:
                segments.append(Segment("record", text, page_no, label))
    return segments


_RECORD_FIELD = re.compile(r"^\*\*(.+?):\*\* (.*)$", re.MULTILINE)


def parse_record_fields(record: str) -> dict[str, str]:
    """Parse a ``**label:** value`` record back into ``{label: value}``.

    Uses exactly the inverse of the format ``render_table_records`` emits, so
    field extraction can never drift from field rendering.  Values are
    single-line (``_inline`` collapses whitespace), so a simple line regex is
    sufficient.  Repeated labels keep their first value.
    """
    fields: dict[str, str] = {}
    for match in _RECORD_FIELD.finditer(record):
        fields.setdefault(_inline(match.group(1)), _inline(match.group(2)))
    return fields


def render_pages(
    pages: list[PageOCR],
    table_style: str = "records",
    drop_labels: tuple[str, ...] = DROP_LABELS,
) -> str:
    """Render pages (in page order) into a single markdown document."""
    parts: list[str] = []
    for segment in iter_segments(pages, table_style, drop_labels):
        if segment.kind == "heading":
            parts.append(f"{_heading_level(segment.label)} {segment.text}")
        else:
            parts.append(segment.text)
    return _MULTI_BLANK.sub("\n\n", "\n\n".join(parts)).strip() + "\n"


def render_text(
    pages: list[PageOCR],
    drop_labels: tuple[str, ...] = DROP_LABELS,
) -> str:
    """Render pages into plain reading-order text (no markup)."""
    parts: list[str] = []
    prev_headers: list[str] | None = None
    for page in sorted(pages, key=lambda p: p.page):
        for block in sorted(page.blocks, key=lambda b: (b.reading_order, b.bbox[1])):
            if block.label in drop_labels:
                continue
            for fragment in parse_fragment(block.html):
                if isinstance(fragment, Paragraph):
                    if fragment.text:
                        prev_headers = None
                        parts.append(fragment.text)
                else:
                    fragment, prev_headers = _carry_headers(fragment, prev_headers)
                    for row in [fragment.headers, *fragment.rows]:
                        line = " | ".join(_inline(c) for c in row if c.strip())
                        if line:
                            parts.append(line)
    return _MULTI_BLANK.sub("\n\n", "\n\n".join(parts)).strip() + "\n"
