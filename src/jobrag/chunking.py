"""Turn OCR pages into embeddable chunks.

Design
------
Chunking does **not** re-implement rendering.  It consumes
``render.iter_segments()`` -- the same iterator that produces ``document.md`` --
so a chunk boundary is exactly a boundary a reader sees in the rendered
document, and the Stage 1 invariants hold for both:

* header carry-over across page breaks (invariant 7),
* page-break fragments stitched onto the record they belong to (invariant 7),
* ``PageFooter``/``PageHeader`` furniture dropped (invariant 6),
* Bangla + English mixed text kept intact, never normalised (invariant 9).

The default strategy is one chunk per **job posting**: each table row becomes a
run of ``**label:** value`` lines, so a retrieved chunk is one complete
posting rather than half a table row.  Paragraphs (eligibility notes,
deadlines, application instructions) are also emitted, because a circular's
narrative half is just as queryable as its table.

Metadata is deliberately restricted to scalars (``str``/``int``/``bool``) so it
can go straight into ChromaDB.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DROP_LABELS
from .ocr.base import PageOCR
from .render import iter_segments, parse_record_fields

logger = logging.getLogger(__name__)

#: Bangla digits -> ASCII, so ``৩৫`` becomes a real ``int`` ChromaDB can
#: compare with ``$lte``/``$gte``.  The glyphs themselves stay untouched in
#: the chunk text (invariant 9) -- only metadata is converted.
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def to_ascii_digits(text: str) -> str:
    """Return *text* with Bangla digits translated to ASCII (for parsing only)."""
    return text.translate(_BANGLA_DIGITS)

#: Field families whose value is a filterable scalar, mapped to the metadata
#: key it is stored under.  Both are extracted as the *first* integer in the
#: value, which matches every real form: ``৩৫ বৎসর`` -> 35, ``০১ (এক)টি`` -> 1.
_SCALAR_FIELDS: Dict[str, str] = {"age": "age_max", "vacancy": "vacancies"}

#: Label families.  Bangla headers vary per circular -- ``পদের নাম`` vs
#: ``পদের নাম, গ্রেড ও বেতনস্কেল``, ``পদের সংখ্যা`` vs ``শূন্য পদের সংখ্যা`` --
#: so families are matched by substring rather than equality.
_FIELD_FAMILIES: Dict[str, tuple[str, ...]] = {
    "serial": ("নং", "ক্রমিক", "sl. no"),
    "post": (
        "পদের নাম", "নাম, গ্রেড", "post name", "name of post",
        "name of the post", "no. of the post", "no of the post",
        "post title",
    ),
    "vacancy": ("সংখ্যা", "vacanc"),
    "qualification": ("যোগ্যতা", "অভিজ্ঞতা", "qualification"),
    "age": ("বয়স", "age limit", "& age", " age", "age:"),
    "pay": ("বেতন", "pay scale", "salary"),
}

#: A record counts as a *complete job posting* when it names the post, how
#: many there are, and what qualification is needed.  Age and pay are absent
#: from some circulars (NDR20261127 has neither as its own field), so they are
#: reported but never required.
_REQUIRED_FAMILIES = ("post", "vacancy", "qualification")

#: Paragraphs shorter than this are OCR fragments (dates, addresses, the
#: single character ``ও``), not content.  See ``chunk_blocks``.
MIN_PARAGRAPH_CHARS = 40


def classify_labels(labels: List[str]) -> Dict[str, Optional[str]]:
    """Map field families to the first label that belongs to them."""
    found: Dict[str, Optional[str]] = {family: None for family in _FIELD_FAMILIES}
    for label in labels:
        lowered = label.casefold()
        for family, needles in _FIELD_FAMILIES.items():
            if found[family] is None and any(n in lowered for n in needles):
                found[family] = label
    return found


def first_int(value: str) -> Optional[int]:
    """First integer in *value*, reading Bangla digits as numbers.

    ``৩৫ বৎসর`` -> 35, ``০১ (এক)টি`` -> 1, ``স্নাতক`` -> ``None``.
    """
    match = re.search(r"\d+", to_ascii_digits(value))
    return int(match.group()) if match else None


# Backwards-compatible private aliases used inside this module/tests.
_classify_labels = classify_labels
_first_int = first_int


def _extract_scalars(
    fields: Dict[str, str], families: Dict[str, Optional[str]]
) -> Dict[str, int]:
    """Pull filterable numbers (age limit, vacancy count) out of a record.

    These become metadata so ``jobrag rag --max-age`` / ``--vacancies`` can
    filter in ChromaDB instead of post-hoc.  Absent fields are simply absent
    -- ChromaDB excludes documents that lack a filtered key, which is the
    semantics we want (a record with no age field is not "age 0").
    """
    scalars: Dict[str, int] = {}
    for family, key in _SCALAR_FIELDS.items():
        label = families.get(family)
        if not label:
            continue
        number = _first_int(fields.get(label, ""))
        if number is not None:
            scalars[key] = number
    return scalars


def _build_meta(
    source_pdf: str,
    page: int,
    kind: str,
    label: str,
    fields: Dict[str, str],
) -> Dict[str, Any]:
    """Build ChromaDB-safe metadata for one chunk."""
    families = _classify_labels(list(fields))
    post_name = None
    if families["post"]:
        post_name = fields.get(families["post"])
    if post_name:
        post_name = " ".join(post_name.split())[:200]

    meta: Dict[str, Any] = {
        "source_pdf": source_pdf,
        "page": int(page),
        "kind": kind,
        "block_label": label,
        "n_fields": len(fields),
        "has_fields": all(families[f] for f in _REQUIRED_FAMILIES),
    }
    if post_name:
        meta["post_name"] = post_name
    meta.update(_extract_scalars(fields, families))
    return meta


def chunk_blocks(
    pages: List[PageOCR],
    table_style: str = "records",
    drop_labels: tuple[str, ...] = DROP_LABELS,
    source_pdf: str = "unknown",
    include_paragraphs: bool = True,
    min_paragraph_chars: int = MIN_PARAGRAPH_CHARS,
) -> List[Dict[str, Any]]:
    """Convert ordered ``PageOCR`` blocks into embeddable chunk dictionaries.

    Parameters
    ----------
    pages:
        Pages in any order; they are walked in reading order internally.
    table_style:
        ``"records"`` (default, the RAG-relevant one) or ``"markdown"``.
        With ``"markdown"`` no ``record`` segments are produced, so only
        paragraphs are returned -- use ``records`` for retrieval.
    drop_labels:
        Page furniture to skip.  Defaults to ``DROP_LABELS`` (headers/footers).
    source_pdf:
        Provenance written into every chunk's metadata as ``source_pdf``.
    include_paragraphs:
        Emit body paragraphs as their own chunks (deadlines, eligibility
        prose, application instructions).  Headings are always skipped --
        they are structural, not queryable.
    min_paragraph_chars:
        Drop paragraphs shorter than this.  OCR splits documents into
        fragments like ``ও``, ``24.11.26`` or ``সদস্য সচিব``; as chunks they
        are near-meaningless yet rank highly against in-domain queries
        because they are short and dense in shared vocabulary.  Records are
        never filtered this way.

    Returns
    -------
    List[Dict]
        Each dict has ``"text"`` (the chunk) and ``"meta"`` (ChromaDB-safe
        scalars: ``source_pdf``, ``page``, ``kind``, ``block_label``,
        ``n_fields``, ``has_fields``, plus ``post_name``, ``age_max`` and
        ``vacancies`` when the record carries them -- the last two power
        ``jobrag rag --max-age`` / ``--vacancies``).
    """
    chunks: List[Dict[str, Any]] = []

    for segment in iter_segments(pages, table_style, drop_labels):
        text = segment.text.strip()
        if not text:
            continue

        if segment.kind == "record":
            fields = parse_record_fields(text)
            meta = _build_meta(
                source_pdf, segment.page, "record", segment.label, fields
            )
        elif segment.kind == "paragraph":
            if not include_paragraphs or len(text) < min_paragraph_chars:
                continue
            meta = _build_meta(source_pdf, segment.page, "paragraph", segment.label, {})
        else:
            # headings and whole markdown tables are not retrieval units
            continue

        chunks.append({"text": text, "meta": meta})

    logger.debug("Chunked %d segments from %d page(s)", len(chunks), len(pages))
    return chunks


# ---------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------

def chunk_document(
    pages_path: str | Path,
    table_style: str = "records",
    drop_labels: tuple[str, ...] = DROP_LABELS,
    source_pdf: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Chunk a document from its ``pages.json`` file.

    ``source_pdf`` defaults to the stem recorded in the sibling ``meta.json``
    (falling back to the directory name), so provenance survives without the
    caller having to pass it.
    """
    from .pages_io import load_pages_for_document

    pages_path = Path(pages_path)
    if not pages_path.exists():
        raise FileNotFoundError(pages_path)

    pages, derived, fingerprint = load_pages_for_document(pages_path.parent)
    chunks = chunk_blocks(
        pages,
        table_style=table_style,
        drop_labels=drop_labels,
        source_pdf=source_pdf or derived,
    )
    if fingerprint:
        for chunk in chunks:
            chunk["meta"]["fingerprint"] = fingerprint
    return chunks


def chunk_output_dir(
    out_dir: str | Path,
    table_style: str = "records",
    drop_labels: tuple[str, ...] = DROP_LABELS,
) -> List[Dict[str, Any]]:
    """Chunk one ``jobrag ocr`` output directory (its ``pages.json``)."""
    return chunk_document(
        Path(out_dir) / "pages.json",
        table_style=table_style,
        drop_labels=drop_labels,
    )
