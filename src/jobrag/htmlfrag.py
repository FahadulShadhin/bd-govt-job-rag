"""Parse the HTML fragments Surya emits into plain structure.

Two shapes matter for these circulars:

* ``<p>text</p>``                 -> a paragraph
* ``<table>...</table>``          -> headers + rows (``rowspan`` already resolved
                                     by Surya into a rectangular grid)

Everything else (``<b>``, ``<span>``, ``<sup>`` ...) is unwrapped so we keep the
words but not the markup noise; tags that carry no text (``<script>``) are
dropped along with their contents.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

#: Tags that contribute no text at all, contents included.
_SKIP = {"script", "style", "head", "meta", "link"}
_BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}


@dataclass
class Paragraph:
    text: str

    kind = "paragraph"


@dataclass
class Table:
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    #: True when the source table had no <th> row, so headers are positional.
    positional_headers: bool = False

    kind = "table"


Fragment = Paragraph | Table


class _FragmentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[Fragment] = []
        self._buf: list[str] = []

        self._in_table = False
        self._rows: list[tuple[bool, list[tuple[str, int, int]]]] = []
        self._row: list[tuple[str, int, int]] | None = None
        self._cell: list[str] | None = None
        self._cell_rowspan = 1
        self._cell_colspan = 1
        self._row_is_th = False
        self._skip_depth = 0

    # -- helpers --------------------------------------------------------
    def _flush_para(self) -> None:
        text = _clean("".join(self._buf))
        self._buf = []
        if text:
            self.out.append(Paragraph(text))

    # -- parser hooks ---------------------------------------------------
    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "table":
            self._flush_para()
            self._in_table = True
            self._rows = []
        elif tag == "tr" and self._in_table:
            self._row, self._row_is_th = [], False
        elif tag in ("td", "th") and self._in_table and self._row is not None:
            self._cell = []
            self._cell_rowspan, self._cell_colspan = _span_attrs(attrs)
            if tag == "th":
                self._row_is_th = True
        elif tag == "br":
            (self._cell if self._cell is not None else self._buf).append("\n")
        elif tag in _BLOCK:
            if self._cell is None:
                self._flush_para()

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if tag in _SKIP:
                self._skip_depth -= 1
            return
        if tag == "table":
            self._flush_para()
            self._in_table = False
            if self._rows:
                self._emit_table()
                self._rows = []
        elif tag == "tr" and self._row is not None:
            self._rows.append((self._row_is_th, self._row))
            self._row = None
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(
                (_clean("".join(self._cell)), self._cell_rowspan, self._cell_colspan)
            )
            self._cell = None
        elif tag in _BLOCK and self._cell is None:
            self._flush_para()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._cell is not None:
            self._cell.append(data)
        elif self._in_table:
            return
        else:
            self._buf.append(data)

    def close(self) -> None:
        super().close()
        if self._cell is not None and self._row is not None:
            self._row.append(
                (_clean("".join(self._cell)), self._cell_rowspan, self._cell_colspan)
            )
            self._cell = None
        if self._row is not None:
            self._rows.append((self._row_is_th, self._row))
            self._row = None
        self._flush_para()
        if self._in_table and self._rows:
            self._emit_table()
            self._in_table = False

    def _emit_table(self) -> None:
        rows = [(hdr, cells) for hdr, cells in self._rows if cells]
        if not rows:
            return
        grid = _expand_spans(rows)
        width = max(len(cells) for _, cells in grid)
        kinds, fills = _learn_columns([cells for _, cells in grid], width)
        grid = [(hdr, _align_row(cells, width, kinds, fills)) for hdr, cells in grid]
        header_row = next((cells for hdr, cells in grid if hdr), None)
        body = [cells for hdr, cells in grid if not hdr]
        if header_row is None:
            # No <th>. Promote the first row only when there is body left
            # after it -- otherwise a one-row table would lose its only row.
            first = grid[0][1]
            if len(grid) > 1 and all(len(c) <= 40 for c in first):
                header_row, body = first, [cells for _, cells in grid[1:]]
            else:
                header_row, body = None, [cells for _, cells in grid]
        width = max(len(r) for r in ([header_row] if header_row else []) + body)
        if header_row is None:
            header_row = [f"Column {i + 1}" for i in range(width)]
            positional = True
        else:
            positional = False
        header_row = _pad(header_row, width)
        body = [_pad(r, width) for r in body]
        self.out.append(Table(headers=header_row, rows=body, positional_headers=positional))


def _span_attrs(attrs: list[tuple[str, str | None]]) -> tuple[int, int]:
    """Read ``rowspan``/``colspan`` off a ``<td>``/``<th>`` tag."""
    rowspan = colspan = 1
    for name, value in attrs:
        if not value:
            continue
        try:
            if name.lower() == "rowspan":
                rowspan = max(1, int(value))
            elif name.lower() == "colspan":
                colspan = max(1, int(value))
        except ValueError:
            continue
    return rowspan, colspan


def _expand_spans(
    rows: list[tuple[bool, list[tuple[str, int, int]]]],
) -> list[tuple[bool, list[str]]]:
    """Resolve ``rowspan``/``colspan`` into a rectangular grid.

    Surya puts ``rowspan`` on the spanning cell and omits the covered cells from
    the rows below, so simply collecting cells left-to-right shifts every later
    column by one -- which silently pairs "ক্র. নং" with a post name. Continuing
    spans are carried down and re-inserted under the column they belong to.
    """
    grid: list[tuple[bool, list[str]]] = []
    spans: dict[int, str] = {}  # columns still covered by a cell from above

    for is_header, cells in rows:
        row: dict[int, str] = dict(spans)
        next_spans: dict[int, str] = {}
        for text, rowspan, colspan in cells:
            col = 0
            while col in row:
                col += 1
            for offset in range(colspan):
                row[col] = text if offset == 0 else ""
                if rowspan > 1:
                    next_spans[col] = text
                col += 1
        spans = next_spans
        width = max(row) + 1 if row else 0
        grid.append((is_header, [row.get(i, "") for i in range(width)]))
    return grid


def _pad(cells: list[str], width: int) -> list[str]:
    return cells + [""] * (width - len(cells))


#: How many missing cells we are willing to place by guessing. Beyond this a
#: row is right-padded as before rather than combinatorially realigned.
_MAX_GAP = 4
_SERIAL = re.compile(r"^[০-৯\d]{1,3}\s*[.।]?$")
_MONEY = re.compile(r"[০-৯\d]\s*[,،]\s*[০-৯\d]")
_AGE_WORDS = ("বৎসর", "ছবি", "বছর", "বর্ষ")
_QUAL_WORDS = (
    "স্নাতক", "ডিগ্রী", "সিজিপিএ", "যোগ্যতা", "পাস", "সম্মান",
    "অভিজ্ঞতা", "কোর্স",
)


def _cell_kind(text: str) -> frozenset[str]:
    """Coarse content class of a cell: serial / count / age / salary / qual.

    Used to recognise which column a cell of a *ragged* row belongs in. Only
    cheap, high-precision signals -- anything unrecognised is a wildcard.
    """
    s = text.strip()
    if not s:
        return frozenset()
    kind: set[str] = set()
    if len(s) > 90:
        kind.add("long")
    if _SERIAL.fullmatch(s):
        kind.add("serial")
    if len(s) < 30 and "টি" in s:
        kind.add("count")
    if len(s) < 40 and any(w in s for w in _AGE_WORDS):
        kind.add("age")
    if len(s) < 60 and _MONEY.search(s) and ("-" in s or "/" in s):
        kind.add("salary")
    if any(w in s for w in _QUAL_WORDS):
        kind.add("qual")
    return frozenset(kind)


def _learn_columns(
    rows: list[list[str]], width: int
) -> tuple[list[frozenset[str]], list[float]]:
    """Majority content class and fill rate of each column, from complete rows."""
    flags: list[dict[str, int]] = [{} for _ in range(width)]
    filled = [0] * width
    complete = [r for r in rows if len(r) == width]
    for cells in complete:
        for i, cell in enumerate(cells):
            if not cell.strip():
                continue
            filled[i] += 1
            for f in _cell_kind(cell):
                flags[i][f] = flags[i].get(f, 0) + 1
    kinds = [
        frozenset(f for f, n in flags[i].items() if n * 2 >= filled[i])
        for i in range(width)
    ]
    fills = [f / len(complete) for f in filled] if complete else [0.0] * width
    return kinds, fills


def _score_alignment(
    row: list[str], kinds: list[frozenset[str]], fills: list[float]
) -> float:
    score = 0.0
    for cell, col_kind, fill in zip(row, kinds, fills):
        kind = _cell_kind(cell)
        if kind and col_kind:
            # A cell whose class contradicts the column it landed in is almost
            # certainly misaligned; unrecognised cells are wildcards.
            score += 2.0 if kind & col_kind else -5.0
        if cell.strip():
            score += 0.1 * fill
    return score


def _align_row(
    cells: list[str],
    width: int,
    kinds: list[frozenset[str]],
    fills: list[float],
) -> list[str]:
    """Place the missing cells of a ragged row into their most likely columns.

    Surya occasionally drops cells (usually empty leading ones) from a ``<tr>``,
    so right-padding would shift every later value one column to the left --
    "০১ টি" ends up under ``পদের নাম``. Try every way of inserting the missing
    blanks and keep the one whose cells best match the column signatures
    learned from the table's complete rows. Ties prefer the leftmost blanks.
    """
    gap = width - len(cells)
    if gap <= 0 or gap > _MAX_GAP:
        return cells
    best_row, best_score = cells, None
    for blanks in itertools.combinations(range(width), gap):
        blank_at = set(blanks)
        row: list[str] = []
        it = iter(cells)
        for i in range(width):
            row.append("" if i in blank_at else next(it))
        score = _score_alignment(row, kinds, fills)
        if best_score is None or score > best_score:
            best_row, best_score = row, score
    return best_row


def _clean(text: str) -> str:
    """Collapse runs of whitespace but keep intentional line breaks."""
    lines = [" ".join(line.split()) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned.strip(" \t\r\n")


def parse_fragment(fragment: str) -> list[Fragment]:
    """Parse an HTML fragment into paragraphs and tables, in document order."""
    if not fragment or not fragment.strip():
        return []
    parser = _FragmentParser()
    parser.feed(fragment)
    parser.close()
    return parser.out
