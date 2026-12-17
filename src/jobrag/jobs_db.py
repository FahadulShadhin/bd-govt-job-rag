"""Structured job-record database (SQLite) derived from indexed chunks.

The vector store is great for open-ended questions, but top-K retrieval cannot
reliably answer exhaustive lists, counts, or numeric filters such as
"list all jobs paying more than 50,000".  This module maintains a small SQLite
database of the job records extracted from the same chunks ChromaDB stores:

* ``job_records`` -- one row per complete record chunk (post name, vacancies,
  age limit, qualification, salary range, grade, deadline, source/page and
  the original chunk text so citations still show what was retrieved).
* ``circulars`` -- per-PDF facts scraped from the narrative chunks
  (application deadline/start date, fee).

Derivation is deliberate: the database is *rebuilt* from ChromaDB rows by
``retriever.build_index`` (and therefore by the watcher), so it can never drift
from the retrieval index or survive a deleted circular.  The default path is
``~/.cache/jobrag/jobs.sqlite``; set ``JOBRAG_JOBS_DB`` to override it.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .chunking import classify_labels, first_int, to_ascii_digits
from .render import parse_record_fields

logger = logging.getLogger(__name__)

#: Field families required before a row is considered a complete job posting.
_REQUIRED_FAMILIES = ("post", "vacancy", "qualification")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS job_records (
    id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL,
    source_pdf TEXT NOT NULL,
    page INTEGER NOT NULL,
    post_name TEXT NOT NULL,
    post_name_raw TEXT,
    vacancies INTEGER,
    age_max INTEGER,
    age_raw TEXT,
    qualification TEXT,
    qualification_label TEXT,
    salary_min INTEGER,
    salary_max INTEGER,
    salary_raw TEXT,
    grade INTEGER,
    deadline TEXT,
    deadline_raw TEXT,
    raw_text TEXT NOT NULL,
    has_fields INTEGER NOT NULL DEFAULT 0,
    fingerprint TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_job_records_source ON job_records(source_pdf);
CREATE INDEX IF NOT EXISTS idx_job_records_post ON job_records(post_name);
CREATE INDEX IF NOT EXISTS idx_job_records_deadline ON job_records(deadline);

CREATE TABLE IF NOT EXISTS circulars (
    source_pdf TEXT PRIMARY KEY,
    deadline TEXT,
    deadline_raw TEXT,
    application_start TEXT,
    fee INTEGER,
    age_max INTEGER,
    fingerprint TEXT,
    record_count INTEGER,
    updated_at TEXT NOT NULL
);
"""

_INSERT_RECORD = """
INSERT INTO job_records (
    id, chunk_id, source_pdf, page, post_name, post_name_raw, vacancies,
    age_max, age_raw, qualification, qualification_label, salary_min,
    salary_max, salary_raw, grade, deadline, deadline_raw, raw_text,
    has_fields, fingerprint, updated_at
) VALUES (
    :id, :chunk_id, :source_pdf, :page, :post_name, :post_name_raw, :vacancies,
    :age_max, :age_raw, :qualification, :qualification_label, :salary_min,
    :salary_max, :salary_raw, :grade, :deadline, :deadline_raw, :raw_text,
    :has_fields, :fingerprint, :updated_at
)
"""

_INSERT_CIRCULAR = """
INSERT INTO circulars (
    source_pdf, deadline, deadline_raw, application_start, fee, age_max,
    fingerprint, record_count, updated_at
) VALUES (
    :source_pdf, :deadline, :deadline_raw, :application_start, :fee, :age_max,
    :fingerprint, :record_count, :updated_at
)
"""


# ---------------------------------------------------------------------
# Paths / schema
# ---------------------------------------------------------------------

def default_db_path() -> Path:
    """Location of the structured DB (``JOBRAG_JOBS_DB`` overrides)."""
    override = os.environ.get("JOBRAG_JOBS_DB")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "jobrag" / "jobs.sqlite"


def _connect(path: Optional[str | Path] = None) -> sqlite3.Connection:
    db_path = Path(path) if path is not None else default_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    # Forward-compatible migration for DBs created before record_count was
    # added to circulars.
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(circulars)").fetchall()
    }
    if "record_count" not in columns:
        conn.execute("ALTER TABLE circulars ADD COLUMN record_count INTEGER")
    if "age_max" not in columns:
        conn.execute("ALTER TABLE circulars ADD COLUMN age_max INTEGER")
    conn.commit()
    return conn


# ---------------------------------------------------------------------
# Query / result data model
# ---------------------------------------------------------------------

@dataclass
class JobQuery:
    """Structured constraints understood by :func:`query_jobs`."""

    post_contains: Optional[str] = None
    #: Additional post substrings that must all match (e.g. a ``/post`` session
    #: filter combined with a post mentioned in the question itself).
    extra_post_contains: Optional[List[str]] = None
    qualification_contains: Optional[str] = None
    #: Optional extra degrees that also satisfy the qualification filter
    #: (SQL OR).  ``qualification_contains`` stays the human-readable label.
    qualification_terms: Optional[List[str]] = None
    source_pdf: Optional[str] = None
    max_age: Optional[int] = None          # age_max <= N
    min_age: Optional[int] = None          # age_max >= N
    min_vacancies: Optional[int] = None    # vacancies >= N
    max_vacancies: Optional[int] = None    # vacancies <= N
    min_salary: Optional[int] = None       # salary_min >= N
    max_salary: Optional[int] = None       # salary_max <= N
    deadline_before: Optional[str] = None  # ISO YYYY-MM-DD
    deadline_after: Optional[str] = None   # ISO YYYY-MM-DD
    limit: Optional[int] = None
    order: str = "post"

    def active_filters(self) -> List[str]:
        names = (
            "post_contains", "extra_post_contains", "qualification_contains",
            "source_pdf", "max_age", "min_age", "min_vacancies",
            "max_vacancies", "min_salary", "max_salary", "deadline_before",
            "deadline_after",
        )
        return [name for name in names if getattr(self, name) is not None]


@dataclass
class StructuredResult:
    """Rows returned by a structured query, plus aggregate bookkeeping."""

    query: JobQuery
    rows: List[Dict[str, Any]] = field(default_factory=list)
    aggregate: Optional[str] = None
    total_vacancies: int = 0
    missing_vacancies: int = 0
    source_count: int = 0
    db_ready: bool = True

    @property
    def count(self) -> int:
        return len(self.rows)


# ---------------------------------------------------------------------
# Record extraction (pure helpers -- unit-tested directly)
# ---------------------------------------------------------------------

_POST_SUFFIX_RE = re.compile(
    r"(?:গ্রেড|বেতন|স্কেল|বেতনস্কেল|বেতনক্রম|পে\s*স্কেল|টাকা|grade|"
    r"basic\s+salary|salary|pay\s*scale|\[)",
    re.IGNORECASE,
)
#: A grade/salary range OCR sometimes leaves inside the post-name cell, e.g.
#: ``… ২১৯০০-৫২৯০০/- (গ্রেড-১৬)`` -- not a real part of the post title.
_POST_SALARY_RANGE_RE = re.compile(
    r"\s+[০-৯0-9][০-৯0-9,]*\s*[-–—]\s*[০-৯0-9][০-৯0-9,]*"
)
_GRADE_RE = re.compile(
    # ``শ্রেড`` is a common OCR corruption of ``গ্রেড`` in Bangla pay cells.
    r"(?:গ্রেড|শ্রেড|grade)\s*[-–—:]?\s*(\d{1,2})", re.IGNORECASE
)
_SALARY_RANGE_RE = re.compile(
    r"(?<![\d,])(\d{1,3}(?:,\d{2,3})+|\d{4,})\s*[-–—]\s*"
    r"(\d{1,3}(?:,\d{2,3})+|\d{4,})"
)
_SALARY_NUMBER_RE = re.compile(r"(?<![\d,])(\d{1,3}(?:,\d{2,3})+|\d{4,})(?![\d,])")
_SINGLE_SALARY_RE = re.compile(
    r"(?:basic\s+salary|salary|বেতন(?:\s*(?:ক্রম|স্কেল))?|pay\s*scale|"
    r"পে\s*স্কেল)[^0-9]{0,30}?(?:টাকা|tk\.?|৳)?\s*"
    r"(\d{1,3}(?:,\d{2,3})+|\d{4,})",
    re.IGNORECASE,
)
_TK_SALARY_RE = re.compile(
    r"(?:টাকা|tk\.?|৳)\s*[:\-]?\s*(\d{1,3}(?:,\d{2,3})+|\d{4,})",
    re.IGNORECASE,
)
_VACANCY_FALLBACK_RE = re.compile(
    r"(?:no\.?\s*of\s+posts?|number\s+of\s+posts?|vacanc(?:y|ies)|"
    r"openings?|পদ\s*সংখ্যা|পদের\s*সংখ্যা|শূন্য\s*পদ(?:ের)?\s*সংখ্যা)"
    r"[^0-9\n]{0,12}?(\d+)",
    re.IGNORECASE,
)
_AGE_MAX_RE = re.compile(
    r"(?:সর্বোচ্চ|অনুর্ধ্ব|অনূর্ধ্ব|max(?:imum)?|up\s+to|at\s+most)"
    r"\D{0,30}?(\d{1,3})",
    re.IGNORECASE,
)
_AGE_RANGE_RE = re.compile(r"(\d{1,3})\s*(?:-|–|—|to|থেকে)\s*(\d{1,3})")
_AGE_YEARS_RE = re.compile(r"(\d{1,3})\s*(?:বছর|বৎসর|বর্ষ|years?)")


def _clean_post_name(raw: str) -> str:
    """Strip grade/salary suffixes that OCR packs into the post-name cell."""
    value = " ".join(str(raw or "").split())
    cuts = [
        match.start()
        for match in (_POST_SUFFIX_RE.search(value), _POST_SALARY_RANGE_RE.search(value))
        if match is not None and match.start() > 0
    ]
    if cuts:
        value = value[: min(cuts)]
    value = re.sub(r"[\s,،:;/\-–—]+$", "", value)
    return value.strip()


def _parse_int(value: str) -> Optional[int]:
    cleaned = str(value or "").replace(",", "")
    try:
        return int(cleaned)
    except ValueError:
        return None


def _extract_salary(
    fields: Dict[str, str],
    families: Dict[str, Optional[str]],
) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """Extract a monthly salary range (``start``, ``end``, raw text)."""
    candidates: List[str] = []
    pay_label = families.get("pay")
    post_label = families.get("post")
    if pay_label and fields.get(pay_label):
        candidates.append(fields[pay_label])
    if post_label and fields.get(post_label):
        candidates.append(fields[post_label])
    # A few English circulars fold the salary into the post-name cell
    # ("Name, No. of the Post, Salary & Benefits").  Scan only pay/post cells
    # so years or serial numbers in other columns can never look like pay.
    for raw in candidates:
        text = to_ascii_digits(raw)
        for match in _SALARY_RANGE_RE.finditer(text):
            low = _parse_int(match.group(1))
            high = _parse_int(match.group(2))
            if (
                low is not None and high is not None
                and 1000 <= low <= high <= 10_000_000
            ):
                return low, high, raw

    # Single figure, e.g. "Basic Salary: Tk. 70,000/-" or "বেতন: ২০০০০".
    for raw in candidates:
        text = to_ascii_digits(raw)
        match = _SINGLE_SALARY_RE.search(text)
        if match:
            value = _parse_int(match.group(1))
            if value is not None and 5000 <= value <= 10_000_000:
                snippet = " ".join(match.group(0).split())
                return value, value, snippet
        match = _TK_SALARY_RE.search(text)
        if match:
            value = _parse_int(match.group(1))
            if value is not None and 5000 <= value <= 10_000_000:
                snippet = " ".join(match.group(0).split())
                return value, value, snippet

    # Last resort: a pay cell consisting only of a bare number.
    if pay_label and fields.get(pay_label):
        text = to_ascii_digits(fields[pay_label])
        values = [
            _parse_int(match.group(1))
            for match in _SALARY_NUMBER_RE.finditer(text)
        ]
        values = [v for v in values if v is not None and 5000 <= v <= 10_000_000]
        if values:
            return min(values), max(values), fields[pay_label]
    return None, None, None


def _extract_grade(
    text: str,
    fields: Optional[Dict[str, str]] = None,
    families: Optional[Dict[str, Optional[str]]] = None,
) -> Optional[int]:
    sources: List[str] = []
    if fields and families:
        for family in ("pay", "post"):
            label = families.get(family)
            if label and fields.get(label):
                sources.append(fields[label])
    sources.append(text)
    for raw in sources:
        match = _GRADE_RE.search(to_ascii_digits(raw))
        if match:
            value = int(match.group(1))
            if 1 <= value <= 40:
                return value
    return None


def _extract_vacancies(
    text: str,
    fields: Dict[str, str],
    families: Dict[str, Optional[str]],
) -> Optional[int]:
    vacancy_label = families.get("vacancy")
    vacancy_raw = fields.get(vacancy_label, "") if vacancy_label else ""
    vacancies = first_int(vacancy_raw) if vacancy_raw else None
    if vacancies is None:
        match = _VACANCY_FALLBACK_RE.search(to_ascii_digits(text))
        if match:
            vacancies = int(match.group(1))
    if vacancies is not None and not (0 <= vacancies <= 1_000_000):
        return None
    return vacancies


def extract_age_max(raw: str) -> Optional[int]:
    """Pull the upper age limit from a value such as ``১৮-৩২ বছর``."""
    if not raw:
        return None
    text = to_ascii_digits(raw)

    match = _AGE_MAX_RE.search(text)
    if match:
        value = int(match.group(1))
        if 14 <= value <= 100:
            return value

    for match in _AGE_RANGE_RE.finditer(text):
        low, high = int(match.group(1)), int(match.group(2))
        if 14 <= low <= high <= 100:
            return high

    candidates: List[int] = []
    for match in _AGE_YEARS_RE.finditer(text):
        value = int(match.group(1))
        if 14 <= value <= 100:
            candidates.append(value)
    if candidates:
        return max(candidates)

    # Bare number, e.g. "৩৫" in an age column: only accept a plausible age.
    numbers = [int(n) for n in re.findall(r"\d{1,3}", text)]
    plausible = [n for n in numbers if 14 <= n <= 100]
    return plausible[-1] if plausible else None


def extract_record(
    chunk_id: str,
    text: str,
    meta: Dict[str, Any],
    circular: Optional[Dict[str, Any]] = None,
    updated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Turn one ``record`` chunk into a flat SQLite row dictionary."""
    fields = parse_record_fields(text)
    families = classify_labels(list(fields))

    post_label = families.get("post")
    raw_post = fields.get(post_label, "") if post_label else ""
    post_name = _clean_post_name(raw_post) or " ".join(raw_post.split())

    vacancies = _extract_vacancies(text, fields, families)

    age_label = families.get("age")
    age_raw = fields.get(age_label, "") if age_label else ""
    age_max = extract_age_max(age_raw) if age_raw else None

    qual_label = families.get("qualification")
    qualification = fields.get(qual_label, "") if qual_label else ""
    qualification = qualification.strip() or None

    salary_min, salary_max, salary_raw = _extract_salary(fields, families)
    grade = _extract_grade(text, fields, families)
    if age_max is None and circular:
        # Many circulars state one age rule for all posts in the narrative
        # ("সকল পদের প্রার্থীর বয়স ১৮-৩২ বছর") rather than in the table.
        age_max = circular.get("age_max")

    has_fields = bool(
        post_name and any(ch.isalpha() for ch in post_name)
        and vacancies is not None
        and qualification and any(ch.isalpha() for ch in qualification)
    )

    source_pdf = str(meta.get("source_pdf") or "unknown")
    page = int(meta.get("page") or 0)
    fingerprint = str(meta.get("fingerprint") or "")
    stamp = updated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")

    return {
        "id": chunk_id,
        "chunk_id": chunk_id,
        "source_pdf": source_pdf,
        "page": page,
        "post_name": post_name,
        "post_name_raw": " ".join(raw_post.split()) or None,
        "vacancies": vacancies,
        "age_max": age_max,
        "age_raw": " ".join(age_raw.split()) or None,
        "qualification": qualification,
        "qualification_label": qual_label,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_raw": " ".join(salary_raw.split()) if salary_raw else None,
        "grade": grade,
        "deadline": (circular or {}).get("deadline"),
        "deadline_raw": (circular or {}).get("deadline_raw"),
        "raw_text": text,
        "has_fields": 1 if has_fields else 0,
        "fingerprint": fingerprint or None,
        "updated_at": stamp,
    }


# ---------------------------------------------------------------------
# Circular-level facts (deadline / start date / fee) from paragraphs
# ---------------------------------------------------------------------

_DEADLINE_RE = re.compile(
    r"(শেষ\s*তারিখ|শেষ\s*দিন|শেষ\s*সময়|শেষ\s*সময়|"
    r"শেষ\s*করতে\s*হবে|শেষ\s*হবে|অন্তিম\s*তারিখ|"
    r"আবেদনের\s*সময়সীমা|আবেদনের\s*সময়সীমা|"
    # OCR-corrupted forms of "শেষ তারিখ" seen in real Bangla scans.
    r"বশষ\s*তাশরখ|রশষ\s*তাত্ত্বরখ|শশষ\s*তাত্ত্বরখ|"
    r"last\s*date|last\s*day|deadline|closing\s*date|apply\s*by|"
    r"closing\s*time)",
    re.IGNORECASE,
)
_START_RE = re.compile(
    r"(শুরুর\s*তারিখ|শুরু\s*তারিখ|শুরুর\s*দিন|শুরু\s*হবে|"
    r"গ্রহণ\s*শুরু|start\s*date|application\s*start)",
    re.IGNORECASE,
)
_FEE_RE = re.compile(
    r"(পরীক্ষার\s*ফি|আবেদন\s*ফি|আবেদনের\s*ফি|exam(?:ination)?\s*fee|"
    r"application\s*fee)",
    re.IGNORECASE,
)

_NUM_DATE_RE = re.compile(
    r"(?<!\d)([০-৯0-9]{1,2})\s*[./-]\s*([০-৯0-9]{1,2})\s*[./-]\s*"
    r"([০-৯0-9]{2,4})(?!\d)"
)
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")

_MONTHS: Dict[str, int] = {
    "জানুয়ারি": 1, "জানুয়ারি": 1, "january": 1, "jan": 1,
    "ফেব্রুয়ারি": 2, "ফেব্রুয়ারি": 2, "ফেব্রুয়ারী": 2, "february": 2, "feb": 2,
    "মার্চ": 3, "march": 3, "mar": 3,
    "এপ্রিল": 4, "april": 4, "apr": 4,
    "মে": 5, "may": 5,
    "জুন": 6, "june": 6, "jun": 6,
    "জুলাই": 7, "july": 7, "jul": 7,
    "আগস্ট": 8, "অগাস্ট": 8, "আগষ্ট": 8, "august": 8, "aug": 8,
    "সেপ্টেম্বর": 9, "september": 9, "sep": 9, "sept": 9,
    "অক্টোবর": 10, "october": 10, "oct": 10,
    "নভেম্বর": 11, "november": 11, "nov": 11,
    "ডিসেম্বর": 12, "december": 12, "dec": 12,
}
_EN_MONTH_RE = re.compile(
    r"\b(\d{1,2})\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\s*,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_EN_MONTH_DAY_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})\s*,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_BN_MONTH_RE = re.compile(
    r"([০-৯0-9]{1,2})\s+(জানুয়ারি|জানুয়ারি|ফেব্রুয়ারি|ফেব্রুয়ারি|ফেব্রুয়ারী|"
    r"মার্চ|এপ্রিল|মে|জুন|জুলাই|আগস্ট|অগাস্ট|সেপ্টেম্বর|অক্টোবর|নভেম্বর|"
    r"ডিসেম্বর)\s*,?\s+([০-৯0-9]{4})"
)


def _iso_date(day: int, month: int, year: int) -> Optional[str]:
    if year < 100:
        year += 2000 if year < 70 else 1900
    if not (2000 <= year <= 2100):
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def find_dates(text: str) -> List[Tuple[int, int, str]]:
    """Return ``(start, end, iso)`` for every parseable date in *text*."""
    found: List[Tuple[int, int, str]] = []
    ascii_text = to_ascii_digits(text)

    for match in _ISO_DATE_RE.finditer(ascii_text):
        iso = _iso_date(
            int(match.group(3)), int(match.group(2)), int(match.group(1))
        )
        if iso:
            found.append((match.start(), match.end(), iso))

    for match in _NUM_DATE_RE.finditer(ascii_text):
        iso = _iso_date(
            int(match.group(1)), int(match.group(2)), int(match.group(3))
        )
        if iso:
            found.append((match.start(), match.end(), iso))

    for match in _EN_MONTH_RE.finditer(ascii_text):
        month = _MONTHS.get(match.group(2).casefold())
        if month:
            iso = _iso_date(int(match.group(1)), month, int(match.group(3)))
            if iso:
                found.append((match.start(), match.end(), iso))

    for match in _EN_MONTH_DAY_RE.finditer(ascii_text):
        month = _MONTHS.get(match.group(1).casefold())
        if month:
            iso = _iso_date(int(match.group(2)), month, int(match.group(3)))
            if iso:
                found.append((match.start(), match.end(), iso))

    for match in _BN_MONTH_RE.finditer(text):
        month = _MONTHS.get(match.group(2))
        if month:
            day = int(to_ascii_digits(match.group(1)))
            year = int(to_ascii_digits(match.group(3)))
            iso = _iso_date(day, month, year)
            if iso:
                found.append((match.start(), match.end(), iso))

    found.sort(key=lambda item: item[0])
    deduped: List[Tuple[int, int, str]] = []
    last_end = -1
    for item in found:
        if item[0] >= last_end:
            deduped.append(item)
            last_end = item[1]
    return deduped


def _date_near_keyword(text: str, start: int, end: int) -> Optional[Tuple[str, str]]:
    """The date closest to a keyword span, preferring one that follows it."""
    dates = find_dates(text)
    if not dates:
        return None
    after = [item for item in dates if item[0] >= end and item[0] - end <= 220]
    if after:
        chosen = after[0]
    else:
        before = [item for item in dates if item[1] <= start and start - item[1] <= 80]
        if not before:
            return None
        chosen = before[-1]
    snippet_start = max(0, min(start, chosen[0]) - 55)
    snippet_end = min(len(text), max(end, chosen[1]) + 35)
    snippet = " ".join(text[snippet_start:snippet_end].split())
    return chosen[2], snippet[:240]


def _best_fact(
    texts: Sequence[str],
    pattern: re.Pattern[str],
    high_priority: Sequence[str] = (),
) -> Optional[Tuple[str, str]]:
    best: Optional[Tuple[int, str, str]] = None
    for text in texts:
        for match in pattern.finditer(text):
            value = _date_near_keyword(text, match.start(), match.end())
            if value is None:
                continue
            matched = match.group(0).casefold()
            score = 2 if any(h in matched for h in high_priority) else 1
            if best is None or score > best[0]:
                best = (score, value[0], value[1])
    if best is None:
        return None
    return best[1], best[2]


def _extract_fee(texts: Sequence[str]) -> Optional[int]:
    for text in texts:
        for match in _FEE_RE.finditer(text):
            window = to_ascii_digits(text[match.end(): match.end() + 160])
            amount = re.search(
                r"(?<![\d.])(\d{1,5})(?:\.\d+)?\s*"
                r"(?:/[-–]|টাকা|tk\b|taka\b)",
                window,
                re.IGNORECASE,
            )
            if amount:
                value = int(amount.group(1))
                if 1 <= value <= 100_000:
                    return value
    return None


def _deadline_by_porjonto(texts: Sequence[str]) -> Optional[Tuple[str, str]]:
    """Find "... ৩১/১২/২০২৬ ... পর্যন্ত" deadline phrasing.

    Some circulars never write the word "শেষ তারিখ" on the closing line;
    they say applications will be accepted from X "পর্যন্ত" (until) Y.
    The date immediately before পর্যন্ত in an application sentence is the
    deadline.  The date nearest the keyword is preferred over other dates.
    """
    best: Optional[Tuple[int, str, str]] = None
    for text in texts:
        for match in re.finditer("পর্যন্ত", text):
            window_start = max(0, match.start() - 220)
            window = text[window_start: match.start()]
            if not any(
                word in window
                for word in ("আবেদন", "জমাদান", "গ্রহণ", "শেষ")
            ):
                continue
            dates = find_dates(window)
            if not dates:
                continue
            _, _, iso = dates[-1]
            snippet_start = max(0, match.start() - 120)
            snippet = " ".join(text[snippet_start: match.end()].split())
            score = 2 if "আবেদন" in window else 1
            if best is None or score > best[0]:
                best = (score, iso, snippet[:240])
    if best is None:
        return None
    return best[1], best[2]


_PERIOD_RE = re.compile(
    r"(?:application\s+period|applications?\s+(?:will\s+be\s+)?"
    r"(?:accepted|received)|apply\s+(?:online\s+)?(?:from|between)|"
    r"আবেদন(?:পত্র)?\s*(?:গ্রহণ|জমাদান)?\s*(?:শুরু|চলবে))",
    re.IGNORECASE,
)

#: Age-limit expressions used at circular level when the table has no age
#: column (very common -- many circulars state one rule for every post).
_AGE_KEYWORD_RE = re.compile(
    r"(?:বয়স|বয়স|\bage(?:\s+limit)?\b)", re.IGNORECASE
)
_AGE_BOUND_RE = re.compile(
    r"(?:সর্বোচ্চ|অনুর্ধ্ব|অনূর্ধ্ব|সর্বাধিক|max(?:imum)?|up\s+to|at\s+most)"
    r"[^0-9\n]{0,40}?(\d{1,3})\s*(?:\([^)]*\)\s*)?"
    r"(?:বছর|বৎসর|বর্ষ|years?)",
    re.IGNORECASE,
)
_AGE_RANGE_YEARS_RE = re.compile(
    r"(\d{1,3})\s*(?:\([^)]*\)\s*)?(?:[-–—]|থেকে|হতে|to)\s*"
    r"(?:সর্বোচ্চ\s*)?(\d{1,3})\s*(?:\([^)]*\)\s*)?"
    r"(?:বছর|বৎসর|বর্ষ|years?)",
    re.IGNORECASE,
)
_AGE_SINGLE_YEARS_RE = re.compile(
    r"(\d{1,3})\s*(?:\([^)]*\)\s*)?(?:বছর|বৎসর|বর্ষ|years?)",
    re.IGNORECASE,
)


def extract_circular_age_max(texts: Sequence[str]) -> Optional[int]:
    """Infer the general upper age limit from narrative circular text.

    Only expressions inside a window around an age keyword (``বয়স`` /
    ``age``) count, so experience requirements like "৩ বছরের অভিজ্ঞতা" never
    masquerade as an age limit.  An explicit range ("১৮-৩২ বছর", "18 to 32
    years") wins over a single bound ("সর্বোচ্চ ৩২ বছর"), which in turn wins
    over a lone number ("৩৫ বছরের কম").
    """
    best: Optional[Tuple[int, int]] = None
    for text in texts:
        for keyword in _AGE_KEYWORD_RE.finditer(text):
            start = max(0, keyword.start() - 30)
            end = min(len(text), keyword.end() + 220)
            window = to_ascii_digits(text[start:end])
            candidates: List[Tuple[int, int, int]] = []
            for match in _AGE_RANGE_YEARS_RE.finditer(window):
                low, high = int(match.group(1)), int(match.group(2))
                if 14 <= low <= high <= 80:
                    candidates.append((3, high, match.start()))
            for match in _AGE_BOUND_RE.finditer(window):
                value = int(match.group(1))
                if 14 <= value <= 80:
                    candidates.append((2, value, match.start()))
            if not candidates:
                for match in _AGE_SINGLE_YEARS_RE.finditer(window):
                    value = int(match.group(1))
                    if 14 <= value <= 80:
                        candidates.append((1, value, match.start()))
            if not candidates:
                continue
            # Best score first, then the earliest mention in this window.
            score, value, _ = min(candidates, key=lambda item: (-item[0], item[2]))
            if best is None or score > best[0]:
                best = (score, value)
    return best[1] if best else None


def _deadline_by_period(texts: Sequence[str]) -> Optional[Tuple[str, str]]:
    """Find English "application period from X to Y" / Bangla range phrasing.

    The *last* date in the window is the closing date; the earlier one is the
    opening date.  Only accepted when the window looks like a range (has a
    "to"/"until"/"পর্যন্ত" connector and at least two dates, or a single date
    explicitly marked "until"/"by").
    """
    for text in texts:
        for match in _PERIOD_RE.finditer(text):
            window = text[match.start(): match.end() + 220]
            dates = find_dates(window)
            if not dates:
                continue
            if len(dates) >= 2:
                chosen = dates[-1]
                snippet = " ".join(window[: chosen[1] + 20].split())
                return chosen[2], snippet[:240]
            has_until = any(
                word in window.casefold()
                for word in ("to ", "until", "by ", "পর্যন্ত", "শেষ")
            )
            if has_until:
                chosen = dates[-1]
                snippet = " ".join(window[: chosen[1] + 20].split())
                return chosen[2], snippet[:240]
    return None


def _align_deadline(deadline: Optional[str], start: Optional[str]) -> Optional[str]:
    """Repair obvious OCR year slips when the deadline predates the start date.

    Circulars often close in January after a December opening; OCR can misread
    the deadline year (``২০১৭`` for ``২০২৭``).  If the parsed deadline falls
    before the application start date, reuse its month/day with the start's
    year (or the following year when the date crosses New Year).
    """
    if not deadline or not start or deadline >= start:
        return deadline
    try:
        dl = date.fromisoformat(deadline)
        st = date.fromisoformat(start)
    except ValueError:
        return deadline
    for year in (st.year, st.year + 1):
        try:
            candidate = dl.replace(year=year)
        except ValueError:  # 29 Feb
            continue
        if candidate.isoformat() >= start:
            return candidate.isoformat()
    return deadline


def extract_circular_facts(texts: Sequence[str]) -> Dict[str, Any]:
    """Extract per-circular facts from all chunk texts of one PDF."""
    deadline = _best_fact(
        texts, _DEADLINE_RE, high_priority=("শেষ তারিখ", "last date", "deadline")
    )
    if deadline is None:
        deadline = _deadline_by_porjonto(texts)
    if deadline is None:
        deadline = _deadline_by_period(texts)
    start = _best_fact(texts, _START_RE, high_priority=("শুরুর তারিখ", "start date"))
    start_iso = start[0] if start else None
    deadline_iso = _align_deadline(deadline[0] if deadline else None, start_iso)
    return {
        "deadline": deadline_iso,
        "deadline_raw": deadline[1] if deadline else None,
        "application_start": start_iso,
        "fee": _extract_fee(texts),
        "age_max": extract_circular_age_max(texts),
    }


# ---------------------------------------------------------------------
# Syncing derived DB from chunks
# ---------------------------------------------------------------------

def _normalise_chunk(
    chunk: Dict[str, Any], index: int
) -> Tuple[str, str, Dict[str, Any]]:
    """Accept either a Chroma row or a ``chunk_blocks`` dictionary."""
    if "document" in chunk and "metadata" in chunk:
        meta = dict(chunk.get("metadata") or {})
        text = str(chunk.get("document") or "")
    else:
        meta = dict(chunk.get("meta") or {})
        text = str(chunk.get("text") or "")
    chunk_id = chunk.get("id")
    if not chunk_id:
        from .vector_store import default_chunk_id

        chunk_id = default_chunk_id(index, {"text": text, "meta": meta})
    return str(chunk_id), text, meta


def sync_jobs_db(
    chunks: Optional[Iterable[Dict[str, Any]]] = None,
    db_path: Optional[str | Path] = None,
) -> Dict[str, int]:
    """Rebuild the structured DB from indexed chunks (all sources).

    With no *chunks* argument the rows are read from ChromaDB through
    ``vector_store.load_chunks``, so the DB is always a deterministic
    projection of the retrieval index.  The replace happens in one SQLite
    transaction: a deleted/re-indexed circular updates both stores together.
    """
    if chunks is None:
        from .vector_store import load_chunks

        chunks = load_chunks()

    grouped: Dict[str, List[Tuple[str, str, Dict[str, Any]]]] = {}
    for index, raw in enumerate(chunks):
        chunk_id, text, meta = _normalise_chunk(raw, index)
        source = str(meta.get("source_pdf") or "unknown")
        grouped.setdefault(source, []).append((chunk_id, text, meta))

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records: List[Dict[str, Any]] = []
    circulars: List[Dict[str, Any]] = []

    for source, items in sorted(grouped.items()):
        fingerprint = next(
            (str(m.get("fingerprint")) for _, _, m in items if m.get("fingerprint")),
            "",
        )
        facts = extract_circular_facts([text for _, text, _ in items])
        circulars.append({
            "source_pdf": source,
            "deadline": facts["deadline"],
            "deadline_raw": facts["deadline_raw"],
            "application_start": facts["application_start"],
            "fee": facts["fee"],
            "age_max": facts["age_max"],
            "fingerprint": fingerprint or None,
            "record_count": 0,
            "updated_at": stamp,
        })
        source_records: List[Dict[str, Any]] = []
        for chunk_id, text, meta in items:
            if meta.get("kind") != "record":
                continue
            source_records.append(
                extract_record(chunk_id, text, meta, circular=facts, updated_at=stamp)
            )
        circulars[-1]["record_count"] = len(source_records)
        records.extend(source_records)

    conn = _connect(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM job_records")
            conn.execute("DELETE FROM circulars")
            conn.executemany(_INSERT_CIRCULAR, circulars)
            if records:
                conn.executemany(_INSERT_RECORD, records)
    finally:
        conn.close()

    stats = {
        "sources": len(grouped),
        "circulars": len(circulars),
        "records": len(records),
        "with_fields": sum(1 for row in records if row["has_fields"]),
    }
    logger.info(
        "Structured job DB refreshed: %d complete job records from %d circular(s)",
        stats["with_fields"],
        stats["sources"],
    )
    return stats


def sync_document_jobs_db(
    source_pdf: str,
    chunks: Iterable[Dict[str, Any]],
    db_path: Optional[str | Path] = None,
) -> Dict[str, int]:
    """Replace the structured rows for one document from its in-memory chunks.

    Called by ``retriever.index_document`` right after ChromaDB stores a
    document (and on idempotent passes when the SQLite projection is missing
    or stale), so indexing never has to re-read the whole vector store.
    """
    items: List[Tuple[str, str, Dict[str, Any]]] = []
    for index, raw in enumerate(chunks):
        chunk_id, text, meta = _normalise_chunk(raw, index)
        if not meta.get("source_pdf"):
            meta["source_pdf"] = source_pdf
        items.append((chunk_id, text, meta))

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fingerprint = next(
        (str(m.get("fingerprint")) for _, _, m in items if m.get("fingerprint")),
        "",
    )
    facts = extract_circular_facts([text for _, text, _ in items])
    records: List[Dict[str, Any]] = []
    for chunk_id, text, meta in items:
        if meta.get("kind") != "record":
            continue
        records.append(
            extract_record(chunk_id, text, meta, circular=facts, updated_at=stamp)
        )

    circular = {
        "source_pdf": source_pdf,
        "deadline": facts["deadline"],
        "deadline_raw": facts["deadline_raw"],
        "application_start": facts["application_start"],
        "fee": facts["fee"],
        "age_max": facts["age_max"],
        "fingerprint": fingerprint or None,
        "record_count": len(records),
        "updated_at": stamp,
    }

    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                "DELETE FROM job_records WHERE source_pdf = ?", (source_pdf,)
            )
            conn.execute(
                "DELETE FROM circulars WHERE source_pdf = ?", (source_pdf,)
            )
            conn.execute(_INSERT_CIRCULAR, circular)
            if records:
                conn.executemany(_INSERT_RECORD, records)
    finally:
        conn.close()
    return {
        "records": len(records),
        "with_fields": sum(1 for row in records if row["has_fields"]),
    }


def source_status(
    source_pdf: str,
    db_path: Optional[str | Path] = None,
) -> Tuple[int, str, bool]:
    """Return ``(record_count, fingerprint, populated)`` for *source_pdf*.

    ``populated`` is False when the DB file or the circular row does not
    exist, which tells the indexer to (back)fill the structured rows.
    Never creates the DB file.
    """
    path = Path(db_path) if db_path is not None else default_db_path()
    if not path.exists():
        return 0, "", False
    try:
        conn = sqlite3.connect(str(path), timeout=5.0)
        try:
            row = conn.execute(
                "SELECT record_count, fingerprint FROM circulars WHERE source_pdf = ?",
                (source_pdf,),
            ).fetchone()
            if row is None:
                return 0, "", False
            actual = conn.execute(
                "SELECT COUNT(*) FROM job_records WHERE source_pdf = ?",
                (source_pdf,),
            ).fetchone()[0]
            stored_count = row[0] if row[0] is not None else actual
        finally:
            conn.close()
    except sqlite3.Error:
        return 0, "", False
    return int(stored_count or 0), str(row[1] or ""), True


def delete_source(
    source_pdf: str,
    db_path: Optional[str | Path] = None,
) -> int:
    """Delete every structured row belonging to *source_pdf*.

    No-op when the DB does not exist yet.  Returns the number of job-record
    rows removed.  Called from ``vector_store.delete_document`` so pruning a
    circular updates both the vector store and the structured database.
    """
    path = Path(db_path) if db_path is not None else default_db_path()
    if not path.exists():
        return 0
    conn = sqlite3.connect(str(path), timeout=10.0)
    try:
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM job_records WHERE source_pdf = ?", (source_pdf,)
                )
                removed = cursor.rowcount if cursor.rowcount is not None else 0
                conn.execute(
                    "DELETE FROM circulars WHERE source_pdf = ?", (source_pdf,)
                )
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return 0
            raise
    finally:
        conn.close()
    return int(removed)


# ---------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------

def _like(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    return f"%{escaped}%"


def _build_sql(spec: JobQuery) -> Tuple[str, List[Any]]:
    clauses = ["has_fields = 1"]
    params: List[Any] = []

    post_terms = list(spec.extra_post_contains or [])
    if spec.post_contains:
        post_terms.insert(0, spec.post_contains)
    for post_term in post_terms:
        like = _like(" ".join(post_term.split()).casefold())
        clauses.append(
            "(LOWER(post_name) LIKE ? ESCAPE '\\' OR "
            "LOWER(post_name_raw) LIKE ? ESCAPE '\\')"
        )
        params.extend([like, like])
    qualification_terms = list(spec.qualification_terms or [])
    if spec.qualification_contains and not qualification_terms:
        qualification_terms = [spec.qualification_contains]
    if qualification_terms:
        likes = []
        for term in qualification_terms:
            likes.append("LOWER(qualification) LIKE ? ESCAPE '\\'")
            params.append(_like(term.casefold()))
        clauses.append("(" + " OR ".join(likes) + ")")
    if spec.source_pdf:
        clauses.append("source_pdf = ?")
        params.append(spec.source_pdf)
    if spec.max_age is not None:
        clauses.append("age_max IS NOT NULL AND age_max <= ?")
        params.append(int(spec.max_age))
    if spec.min_age is not None:
        clauses.append("age_max IS NOT NULL AND age_max >= ?")
        params.append(int(spec.min_age))
    if spec.min_vacancies is not None:
        clauses.append("vacancies IS NOT NULL AND vacancies >= ?")
        params.append(int(spec.min_vacancies))
    if spec.max_vacancies is not None:
        clauses.append("vacancies IS NOT NULL AND vacancies <= ?")
        params.append(int(spec.max_vacancies))
    if spec.min_salary is not None:
        clauses.append("salary_min IS NOT NULL AND salary_min >= ?")
        params.append(int(spec.min_salary))
    if spec.max_salary is not None:
        clauses.append("salary_max IS NOT NULL AND salary_max <= ?")
        params.append(int(spec.max_salary))
    if spec.deadline_before:
        clauses.append("deadline IS NOT NULL AND deadline <= ?")
        params.append(spec.deadline_before)
    if spec.deadline_after:
        clauses.append("deadline IS NOT NULL AND deadline >= ?")
        params.append(spec.deadline_after)

    orders = {
        "post": "post_name, source_pdf, page, id",
        "salary_desc": "salary_max IS NULL, salary_max DESC, post_name",
        "salary_asc": "salary_min IS NULL, salary_min ASC, post_name",
        "vacancies_desc": "vacancies IS NULL, vacancies DESC, post_name",
        "age_asc": "age_max IS NULL, age_max ASC, post_name",
        "deadline": "deadline IS NULL, deadline, post_name",
    }
    order = orders.get(spec.order, orders["post"])
    sql = (
        "SELECT * FROM job_records WHERE "
        + " AND ".join(clauses)
        + f" ORDER BY {order}"
    )
    if spec.limit is not None and spec.limit > 0:
        sql += " LIMIT ?"
        params.append(int(spec.limit))
    return sql, params


def query_jobs(
    spec: Optional[JobQuery] = None,
    aggregate: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> StructuredResult:
    """Run *spec* against the SQLite store and return all matching rows."""
    spec = spec or JobQuery()
    result = StructuredResult(query=spec, aggregate=aggregate)
    path = Path(db_path) if db_path is not None else default_db_path()
    if not path.exists():
        result.db_ready = False
        return result

    try:
        conn = sqlite3.connect(str(path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            ready = conn.execute(
                "SELECT 1 FROM job_records WHERE has_fields = 1 LIMIT 1"
            ).fetchone()
            if ready is None:
                result.db_ready = False
                return result
            # Aggregates must always reflect every matching row; a limit is
            # only for rendering a bounded list.
            sql_spec = spec
            if aggregate and spec.limit:
                from dataclasses import replace as _replace

                sql_spec = _replace(spec, limit=None)
            sql, params = _build_sql(sql_spec)
            rows = [dict(row) for row in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("Structured query failed: %s", exc)
        result.db_ready = False
        return result

    result.rows = rows
    result.total_vacancies = sum(
        int(row.get("vacancies") or 0) for row in rows
    )
    result.missing_vacancies = sum(
        1 for row in rows if row.get("vacancies") is None
    )
    result.source_count = len({row["source_pdf"] for row in rows})
    if aggregate == "sum_vacancies":
        result.aggregate = "sum_vacancies"
    elif aggregate == "count":
        result.aggregate = "count"
    return result


def db_stats(db_path: Optional[str | Path] = None) -> Dict[str, int]:
    """Small summary used by the UI/CLI (never creates the DB file)."""
    path = Path(db_path) if db_path is not None else default_db_path()
    empty = {"records": 0, "complete": 0, "circulars": 0, "with_deadline": 0}
    if not path.exists():
        return empty
    try:
        conn = sqlite3.connect(str(path), timeout=5.0)
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS records, "
                "SUM(CASE WHEN has_fields = 1 THEN 1 ELSE 0 END) AS complete, "
                "SUM(CASE WHEN has_fields = 1 AND deadline IS NOT NULL THEN 1 ELSE 0 END) "
                "AS with_deadline FROM job_records"
            ).fetchone()
            circulars = conn.execute("SELECT COUNT(*) FROM circulars").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return empty
    return {
        "records": int(row[0] or 0),
        "complete": int(row[1] or 0),
        "circulars": int(circulars or 0),
        "with_deadline": int(row[2] or 0),
    }


# ---------------------------------------------------------------------
# Hits / deterministic answer formatting
# ---------------------------------------------------------------------

def result_to_hits(result: StructuredResult) -> List[Dict[str, Any]]:
    """Convert query rows into citation-compatible hit dictionaries.

    The citation label/number still comes from ``answer.hit_label`` over this
    list, and ``document`` is the original chunk text, so the Streamlit source
    panel and ``build_context`` behave exactly as for RAG hits.
    """
    hits: List[Dict[str, Any]] = []
    for row in result.rows:
        meta: Dict[str, Any] = {
            "source_pdf": row.get("source_pdf", "?"),
            "page": int(row.get("page") or 0),
            "kind": "record",
            "post_name": row.get("post_name") or "",
            "retrieval": "structured",
        }
        for key in (
            "vacancies", "age_max", "salary_min", "salary_max",
            "grade", "deadline",
        ):
            if row.get(key) is not None:
                meta[key] = row[key]
        hits.append({
            "id": row.get("chunk_id") or row.get("id") or "",
            "document": row.get("raw_text") or "",
            "metadata": meta,
            "match": "structured",
            "structured": True,
        })
    return hits


def _is_bangla(text: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in text)


def _salary_text(row: Dict[str, Any]) -> Optional[str]:
    low, high = row.get("salary_min"), row.get("salary_max")
    if low is not None and high is not None:
        if low == high:
            return f"{low:,}"
        return f"{low:,}–{high:,}"
    if low is not None:
        return f"{low:,}+"
    if high is not None:
        return f"≤ {high:,}"
    return None


def _filter_note(spec: JobQuery) -> str:
    parts: List[str] = []
    if spec.post_contains:
        parts.append(f"post ~ {spec.post_contains}")
    if spec.qualification_contains:
        parts.append(f"qualification ~ {spec.qualification_contains}")
    if spec.source_pdf:
        parts.append(f"source={spec.source_pdf}")
    if spec.max_age is not None:
        parts.append(f"age ≤ {spec.max_age}")
    if spec.min_age is not None:
        parts.append(f"age limit ≥ {spec.min_age}")
    if spec.min_vacancies is not None:
        parts.append(f"vacancies ≥ {spec.min_vacancies}")
    if spec.max_vacancies is not None:
        parts.append(f"vacancies ≤ {spec.max_vacancies}")
    if spec.min_salary is not None:
        parts.append(f"salary ≥ {spec.min_salary:,}")
    if spec.max_salary is not None:
        parts.append(f"salary ≤ {spec.max_salary:,}")
    if spec.deadline_before:
        parts.append(f"deadline ≤ {spec.deadline_before}")
    if spec.deadline_after:
        parts.append(f"deadline ≥ {spec.deadline_after}")
    return ", ".join(parts)


def format_structured_answer(query: str, result: StructuredResult) -> str:
    """Format the exhaustive database result deterministically.

    No LLM is involved: exhaustive lists and totals must never be silently
    shortened by a context window or paraphrased into a wrong number.  Every
    listed row carries a ``[n]`` citation matching ``result_to_hits`` order.
    """
    bangla = _is_bangla(query)
    rows = result.rows
    source_count = result.source_count

    if not result.db_ready:
        if bangla:
            return (
                "স্ট্রাকচার্ড জব ডেটাবেজ এখনো তৈরি হয়নি বা খালি। "
                "`jobrag retriever build-index` অথবা `jobrag jobs sync` চালান।"
            )
        return (
            "The structured job database is not built yet. Run "
            "`jobrag retriever build-index` or `jobrag jobs sync`."
        )

    if not rows:
        note = _filter_note(result.query)
        if bangla:
            message = "ডেটাবেজে এই শর্তে কোনো সম্পূর্ণ জব রেকর্ড পাওয়া যায়নি।"
            if note:
                message += f" (ফিল্টার: {note})"
            return message + " অন্যভাবে জিজ্ঞাসা করুন অথবা স্বাভাবিক প্রশ্ন করুন।"
        message = "No complete job records matched this structured query."
        if note:
            message += f" (filters: {note})"
        return message + " Try rephrasing, or ask a natural-language question."

    if result.aggregate == "sum_vacancies":
        total = result.total_vacancies
        if bangla:
            message = (
                f"মোট শূন্যপদ: **{total:,}** "
                f"({len(rows)}টি মিলে যাওয়া জব রেকর্ড, {source_count}টি বিজ্ঞপ্তি)।"
            )
            if result.missing_vacancies:
                message += (
                    f" এর মধ্যে {result.missing_vacancies}টি রেকর্ডে পদসংখ্যা "
                    "পাওয়া যায়নি।"
                )
            return message
        message = (
            f"Total vacancies: **{total:,}** across **{len(rows)}** matching "
            f"job record(s) in **{source_count}** circular(s)."
        )
        if result.missing_vacancies:
            message += (
                f" ({result.missing_vacancies} record(s) had no parsed "
                "vacancy count.)"
            )
        return message

    if result.aggregate == "count":
        if bangla:
            return (
                f"মোট **{len(rows)}**টি মিলে যাওয়া জব রেকর্ড "
                f"({source_count}টি বিজ্ঞপ্তি)।"
            )
        return (
            f"Matched **{len(rows)}** job record(s) across "
            f"**{source_count}** circular(s)."
        )

    if bangla:
        lines = [
            f"ডেটাবেজ থেকে **{len(rows)}**টি মিলে যাওয়া জব রেকর্ড "
            f"({source_count}টি বিজ্ঞপ্তি) পাওয়া গেছে:"
        ]
    else:
        lines = [
            f"Found **{len(rows)}** matching job record(s) across "
            f"**{source_count}** circular(s):"
        ]

    for index, row in enumerate(rows, 1):
        post = row.get("post_name") or "(untitled)"
        bits: List[str] = []
        vacancies = row.get("vacancies")
        if vacancies is not None:
            if bangla:
                bits.append(f"{vacancies:,}টি পদ")
            else:
                bits.append(
                    f"{vacancies:,} post{'s' if vacancies != 1 else ''}"
                )
        if row.get("age_max") is not None:
            bits.append(
                f"বয়সসীমা ≤ {row['age_max']}" if bangla
                else f"age ≤ {row['age_max']}"
            )
        salary = _salary_text(row)
        if salary:
            bits.append(f"বেতন {salary}" if bangla else f"salary {salary}")
        if row.get("deadline"):
            bits.append(
                f"শেষ তারিখ {row['deadline']}" if bangla
                else f"deadline {row['deadline']}"
            )
        bits.append(f"[{index}]")
        if bangla:
            lines.append(f"{index}. **{post}** — " + " · ".join(bits))
        else:
            lines.append(f"{index}. **{post}** — " + " · ".join(bits))

    if any(row.get("vacancies") is not None for row in rows):
        if bangla:
            lines.append(f"\nমোট শূন্যপদ (তালিকাভুক্ত): **{result.total_vacancies:,}**")
        else:
            lines.append(
                f"\nTotal vacancies (listed): **{result.total_vacancies:,}**"
            )
    return "\n".join(lines)


__all__ = [
    "JobQuery",
    "StructuredResult",
    "db_stats",
    "default_db_path",
    "delete_source",
    "extract_age_max",
    "extract_circular_age_max",
    "extract_circular_facts",
    "extract_record",
    "find_dates",
    "format_structured_answer",
    "query_jobs",
    "result_to_hits",
    "source_status",
    "sync_document_jobs_db",
    "sync_jobs_db",
]
