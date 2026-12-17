"""Deterministic query router between the structured job DB and hybrid RAG.

Exhaustive questions ("list all posts", "how many vacancies", "which jobs pay
more than 50,000", "age limit below 30") cannot be answered reliably from a
top-K retrieval window: the relevant row can easily sit at rank 200.  This
module recognises those shapes deterministically and turns them into a
:class:`jobrag.jobs_db.JobQuery` plus an optional aggregate.  Anything else
(conceptual / fact questions such as "কম্পিউটার অপারেটর পদের বয়সসীমা কত?")
falls through to hybrid retrieval unchanged.

The router is deliberately conservative: a query only takes the structured
path when it shows an explicit count/total marker, an explicit exhaustive-list
marker, or a concrete numeric/date filter.  A lone mention of ``পদ`` / ``বয়স``
or ``deadline`` never reroutes a fact question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Pattern, Tuple

from .chunking import to_ascii_digits
from .jobs_db import JobQuery, find_dates

#: Bangla + Latin word-boundary helpers.  Python's ``\b`` behaves poorly for
#: Bangla combining marks, so comparators use explicit letter-class guards
#: (``কম`` must not match inside ``কম্পিউটার``).
_BN_L = r"(?<![\u0980-\u09ffA-Za-z])"
_BN_R = r"(?![\u0980-\u09ffA-Za-z])"

_DOMAIN = re.compile(
    r"(?:পদ|পদসমূহ|পদসমূহের|পদে|পদের|শূন্যপদ|পদসংখ্যা|পদসমূহের|চাকরি|চাকরির|"
    r"জব|জবস|বিজ্ঞপ্তি|সার্কুলার|রেকর্ড|পোস্ট|"
    r"\b(?:posts?|positions?|jobs?|vacanc\w*|openings?|records?|"
    r"circulars?|listings?)\b)"
)

_COUNT_WORD = re.compile(
    r"(?:কতটি|কত\s*টি|কতগুলো|কতগুলি|কয়টি|কয়টা|কয়\s*টি|কত\s*সংখ্যক|"
    r"মোট|সর্বমোট|"
    r"(?:শূন্যপদ|শূন্য\s*পদ|পদসংখ্যা|খালি\s*পদ)\s*(?:কত|কয়টি|কয়টা)|"
    r"\bhow\s+many\b|\bnumber\s+of\b|\bcount\b|\btotal\b)"
)

#: Count questions about *positions/vacancies* (as opposed to job records or
#: circulars).  "how many posts for computer operator?" / "কতটি পদ আছে?" sum
#: the vacancy column; "how many job records?" counts matching rows.
_POST_QUANTITY_RE = re.compile(
    r"(?:কতটি|কতগুলো|কতগুলি|কয়টি|কয়টা|কত\s*সংখ্যক|মোট|সর্বমোট)"
    r"(?:\s+(?:কতটি|কতগুলো|কয়টি|টি))?\s*পদ(?!ে|ের|গুল|সমূহ)"
    r"|\b(?:how\s+many|number\s+of|total|count(?:\s+of)?)\s+"
    r"(?:the\s+)?(?:posts?|positions?|openings?)\b"
    r"|(?:শূন্যপদ|পদসংখ্যা|খালি\s*পদ)\s*(?:কত|কয়টি|কয়টা)",
    re.IGNORECASE,
)

_LIST_WORD = re.compile(
    r"(?:" + _BN_L + r"(?:সব|সমস্ত|সকল|তালিকা|লিস্ট|সবগুলো|সবগুলি|"
    r"কোনগুলো|কোনগুলি)" + _BN_R + r"|"
    r"কোন\s*কোন|\bকোন\s+(?:পদগুলো|পদগুলি|পদসমূহ|চাকরিগুলো)\b|"
    r"কোন\s+পদ(?:ে|গুলো|গুলি|সমূহ)?\b|"
    r"\blist\b|\ball\b|\benumerate\b|"
    r"\bwhich\s+(?:posts?|jobs?|positions?|vacancies)\b|"
    r"\bshow\s+(?:me\s+)?(?:all|every)\b|\bfull\s+list\b)",
    re.IGNORECASE,
)

_SALARY_ATTR = re.compile(
    r"(?:বেতন(?:\s*(?:ক্রম|স্কেল))?|পে\s*স্কেল|"
    r"\b(?:basic\s+salary|salary|pay\s*scale|pay)\b|টাকা)",
    re.IGNORECASE,
)
_AGE_ATTR = re.compile(
    r"(?:বয়স(?:সীমা)?|বয়স(?:সীমা)?|\bage(?:\s+limit)?\b)", re.IGNORECASE
)
_VACANCY_ATTR = re.compile(
    r"(?:শূন্য\s*পদ|পদ(?:ের)?\s*সংখ্যা|খালি\s*পদ|"
    r"\bvacanc(?:y|ies)\b|\bopenings?\b|\bno\.?\s*of\s+posts?\b)",
    re.IGNORECASE,
)
_DEADLINE_ATTR = re.compile(
    r"(?:শেষ\s*তারিখ|শেষ\s*দিন|ডেডলাইন|আবেদনের\s*শেষ|"
    r"\bdeadline\b|\blast\s+(?:date|day)\b|\bclosing\s+(?:date|time)\b|"
    r"\bapply\s+by\b)",
    re.IGNORECASE,
)

_HIGH_RE = re.compile(
    _BN_L
    + r"(?:বেশি|বেশী|উপরে|উপর|অধিক|ঊর্ধ্ব|বড়|বড়ো|সর্বনিম্ন|"
    r"কমপক্ষে|অন্তত|অন্ততপক্ষে)"
    + _BN_R
    + r"|\b(?:above|over|more\s+than|greater\s+than|at\s+least|"
    r"minimum|min)\b|>=|≥|>",
    re.IGNORECASE,
)
_LOW_RE = re.compile(
    _BN_L
    + r"(?:কম|কমে|নিচে|নীচে|ছোট|নিম্ন|সর্বোচ্চ|সর্বাধিক)"
    + _BN_R
    + r"|\b(?:below|under|less\s+than|at\s+most|maximum|max)\b|<=|≤|<",
    re.IGNORECASE,
)

_BEFORE_RE = re.compile(
    _BN_L + r"(?:আগে|পূর্বে|মধ্যে)" + _BN_R
    + r"|\b(?:before|by|within|until)\b",
    re.IGNORECASE,
)
_AFTER_RE = re.compile(
    _BN_L + r"(?:পরে|পর|থেকে)" + _BN_R
    + r"|\b(?:after|from|since)\b",
    re.IGNORECASE,
)

_AMOUNT_RE = re.compile(r"(?<![\d,])(\d[\d,]*)")
_AMOUNT_MULT_RE = re.compile(
    r"\s*(হাজার|হাযার|থousand|thousand|k\b|লাখ|lakh|lac|কোটি|crore)",
    re.IGNORECASE,
)
_MULTIPLIERS = {
    "হাজার": 1_000, "হাযার": 1_000, "thousand": 1_000, "k": 1_000,
    "লাখ": 100_000, "lakh": 100_000, "lac": 100_000,
    "কোটি": 10_000_000, "crore": 10_000_000,
}

#: Known degree / experience phrases -> canonical label + SQL search terms.
_QUALIFICATIONS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("স্নাতকোত্তর", ("স্নাতকোত্তর", "মাস্টার্স", "master", "postgraduate", "post graduate")),
    ("স্নাতক", ("স্নাতক", "graduate", "graduation", "bachelor")),
    ("এইচএসসি", ("এইচএসসি", "উচ্চ মাধ্যমিক", "hsc", "higher secondary")),
    ("এসএসসি", ("এসএসসি", "মাধ্যমিক", "ssc", "secondary school")),
    ("ডিপ্লোমা", ("ডিপ্লোমা", "diploma")),
    ("বিএড", ("বিএড", "b.ed", "b ed")),
    ("অভিজ্ঞতা", ("অভিজ্ঞতা", "experience")),
)

_POST_QUOTED_RE = re.compile(
    r"[\"'“”‘’]([^\"'“”‘’]{2,80})[\"'“”‘’]\s*(?:পদে|পদের|পদ|পোস্ট|posts?|positions?)",
    re.IGNORECASE,
)
_POST_PHRASE_RE = re.compile(
    r"([\u0980-\u09ffA-Za-z0-9][\u0980-\u09ffA-Za-z0-9()/,.'+\-&\s]{1,60}?)"
    r"\s+(?:পদে|পদের|পদসমূহের|পদগুলোর|পদগুলির|পদ|পোস্টে|পোস্টের|পোস্ট|"
    r"posts?|positions?)(?=$|[\s,।?;:.!])",
    re.IGNORECASE,
)
_POST_AFTER_EN_RE = re.compile(
    r"\b(?:posts?|jobs?|positions?|vacancies|openings?)\s+"
    r"(?:for|in|of|under)\s+"
    r"([\u0980-\u09ffA-Za-z0-9][\u0980-\u09ffA-Za-z0-9()/,.'+\-&\s]{1,60}?)"
    r"(?=$|[?.,;:]|\s+(?:are|is|exist|available|with|having|that|which|"
    r"in|at|paying|salary|age)\b)",
    re.IGNORECASE,
)
_POST_AFTER_BN_RE = re.compile(
    r"পদে\s+([\u0980-\u09ffA-Za-z0-9][^?।\n]{1,60}?)\s*"
    r"(?:আছে|রয়েছে|পাওয়া|দরকার|চাই)?\s*(?:[?।]|$)"
)

_POST_FILLER = frozenset({
    "সব", "সমস্ত", "সকল", "মোট", "সর্বমোট", "কতটি", "কতগুলো", "কতগুলি",
    "কয়টি", "কয়টা", "কোন", "কোনগুলো", "কোনগুলি", "তালিকা", "লিস্ট",
    "দেখাও", "দেখান", "বলুন", "দিন", "দাও", "করুন", "আমাকে", "একটা",
    "একটি", "এর", "এবং", "ও", "বা", "যে", "যাদের", "যাতে", "জন্য",
    "কি", "কী", "কত", "আছে", "রয়েছে", "খুঁজে", "খুঁজুন", "চাই",
    "বেতন", "বেতনের", "বেতনক্রম", "বেতনস্কেল", "বয়স", "বয়সের",
    "বয়সসীমা", "বয়সী", "বয়সীদের", "শূন্যপদ", "শূন্য", "পদসংখ্যা",
    "টাকা", "টাকার", "হাজার", "লাখ", "বছর", "শেষ", "তারিখ",
    "যোগ্যতা", "যোগ্যতাসম্পন্ন", "শিক্ষাগত", "অভিজ্ঞতা", "পাশ",
    "পাশদের", "পাশধারী", "স্নাতক", "স্নাতকোত্তর", "মাস্টার্স",
    "মাধ্যমিক", "উচ্চমাধ্যমিক", "এইচএসসি", "এসএসসি", "ডিপ্লোমা",
    "সরকারি", "সরকার", "সরকারের", "বাংলাদেশ", "চাকরি", "চাকরির",
    "বিজ্ঞপ্তি", "সার্কুলার", "পদগুলো", "পদগুলি", "পদসমূহ",
    "পদসমূহের", "পদগুলোর", "পদগুলির", "এমন", "যেসব", "বেশি",
    "বেশী", "কম", "কমে", "কমপক্ষে", "অন্তত", "সর্বোচ্চ",
    "সর্বনিম্ন", "সর্বাধিক", "উপরে", "উপর", "নিচে", "নীচে",
    "অধিক", "ঊর্ধ্ব", "নিম্ন", "বড়", "বড়ো", "ছোট",
    "please", "list", "show", "all", "every", "total", "which", "what",
    "how", "many", "me", "give", "tell", "find", "get", "the", "of",
    "with", "having", "whose", "are", "there", "any", "a", "an",
    "salary", "pay", "age", "vacancy", "vacancies", "vacancies",
    "deadline", "above", "below", "more", "less", "than", "over",
    "under", "at", "least", "most", "experience", "qualification",
    "graduate", "graduation", "ssc", "hsc", "diploma",
    "job", "jobs", "circular", "circulars", "government", "bangladesh",
    "govt", "opening", "openings", "record", "records", "position",
    "positions", "post", "posts",
})

_TOTAL_POSTS_RE = re.compile(
    r"(?:(?:মোট|সর্বমোট|total|how\s+many)\s+"
    r"(?:কতটি\s+|কতগুলো\s+|কয়টি\s+)?(?:পদ|posts?)"
    r"(?:\s*(?:আছে|রয়েছে|are\s+there))?\s*[?।.]?\s*$)"
    r"|(?:(?:মোট|সর্বমোট|total)\s+(?:পদ|posts?)\s+"
    r"(?:কত|আছে|রয়েছে|are\s+there))",
    re.IGNORECASE,
)


@dataclass
class RouteDecision:
    """Result of routing one user query."""

    structured: bool = False
    query: JobQuery = field(default_factory=JobQuery)
    aggregate: Optional[str] = None
    reason: str = ""


@dataclass(frozen=True)
class _Amount:
    value: int
    start: int
    end: int


def _amounts(text: str, date_spans: List[Tuple[int, int, str]]) -> List[_Amount]:
    """Numeric amounts in *text*, with Bangla digits/hazar/lakh units."""
    amounts: List[_Amount] = []
    for match in _AMOUNT_RE.finditer(text):
        start, end = match.span()
        if any(start < d_end and end > d_start for d_start, d_end, _ in date_spans):
            continue
        raw = match.group(1).rstrip(",")
        if not raw:
            continue
        try:
            value = int(raw.replace(",", ""))
        except ValueError:
            continue
        tail = text[end: end + 20]
        unit = _AMOUNT_MULT_RE.match(tail)
        if unit:
            word = unit.group(1).casefold()
            # Normalise the occasional OCR-ish spelling before lookup.
            multiplier = _MULTIPLIERS.get(word)
            if multiplier:
                value *= multiplier
        amounts.append(_Amount(value=value, start=start, end=end))
    return amounts


def _nearest_amount(
    amounts: List[_Amount],
    attrs: List[re.Match],
    max_distance: int = 45,
) -> Optional[_Amount]:
    """Pick the amount closest to one of the attribute mentions."""
    if not amounts or not attrs:
        return None
    best: Optional[Tuple[int, _Amount]] = None
    for amount in amounts:
        distance = min(
            max(0, max(amount.start - attr.end(), attr.start() - amount.end))
            for attr in attrs
        )
        if distance > max_distance:
            continue
        if best is None or distance < best[0]:
            best = (distance, amount)
    return best[1] if best else None


def _comparator(text: str, amount: _Amount) -> Optional[str]:
    """Return ``"high"`` / ``"low"`` for the comparator nearest *amount*."""
    start = max(0, amount.start - 30)
    end = min(len(text), amount.end + 34)
    window = text[start:end]
    centre = (amount.start + amount.end) / 2 - start
    candidates: List[Tuple[float, str]] = []
    for direction, pattern in (("high", _HIGH_RE), ("low", _LOW_RE)):
        for match in pattern.finditer(window):
            mid = (match.start() + match.end()) / 2
            candidates.append((abs(mid - centre), direction))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _direction_near(text: str, start: int, end: int, before: Pattern[str], after: Pattern[str]) -> Optional[str]:
    window = text[max(0, start - 40): min(len(text), end + 40)]
    before_match = before.search(window)
    after_match = after.search(window)
    if before_match and after_match:
        # Prefer whichever is closer to the date span.
        shift = max(0, start - 40)
        bdist = abs(before_match.start() - ((start + end) / 2 - shift))
        adist = abs(after_match.start() - ((start + end) / 2 - shift))
        return "before" if bdist <= adist else "after"
    if before_match:
        return "before"
    if after_match:
        return "after"
    return None


def _clean_post_phrase(candidate: str) -> Optional[str]:
    value = " ".join(candidate.split())
    if not value:
        return None
    # Drop leading filler words one by one ("আমাকে সব সহকারী শিক্ষক" -> ...).
    words = value.split()
    while words and words[0].casefold() in _POST_FILLER:
        words.pop(0)
    while words and words[-1].casefold() in _POST_FILLER:
        words.pop()
    if not words:
        return None
    cleaned = " ".join(words)
    # Reject phrases that contain comparison/filter vocabulary or digits: they
    # are sentence fragments before "পদ", not a post name.
    lowered = cleaned.casefold()
    tokens = re.findall(r"[\w\u0980-\u09ff]+", lowered)
    if any(token in _POST_FILLER for token in tokens):
        return None
    if any(ch.isdigit() for ch in cleaned):
        return None
    if not any(ch.isalpha() for ch in cleaned):
        return None
    return cleaned


def _extract_post(text: str) -> Optional[str]:
    quoted = _POST_QUOTED_RE.search(text)
    if quoted:
        cleaned = _clean_post_phrase(quoted.group(1))
        if cleaned:
            return cleaned
    for match in _POST_PHRASE_RE.finditer(text):
        cleaned = _clean_post_phrase(match.group(1))
        if cleaned:
            return cleaned
    for pattern in (_POST_AFTER_EN_RE, _POST_AFTER_BN_RE):
        for match in pattern.finditer(text):
            cleaned = _clean_post_phrase(match.group(1))
            if cleaned:
                return cleaned
    return None


def _extract_qualification(text: str) -> Tuple[Optional[str], Optional[List[str]]]:
    lowered = text.casefold()
    for canonical, terms in _QUALIFICATIONS:
        if any(term.casefold() in lowered for term in terms):
            return canonical, list(terms)
    return None, None


def route_query(query: str) -> RouteDecision:
    """Classify *query* and build a structured :class:`JobQuery` if exhaustive."""
    text = (query or "").strip()
    if not text:
        return RouteDecision()

    folded = to_ascii_digits(text).casefold()
    date_spans = find_dates(text)
    amounts = _amounts(folded, date_spans)

    domain = bool(_DOMAIN.search(folded))
    count_word = bool(_COUNT_WORD.search(folded))
    list_word = bool(_LIST_WORD.search(folded))
    post_quantity = bool(_POST_QUANTITY_RE.search(folded))
    vacancy_context = (
        bool(_VACANCY_ATTR.search(folded))
        or post_quantity
        or bool(_TOTAL_POSTS_RE.search(folded))
    )

    spec = JobQuery()
    reasons: List[str] = []
    filters_found = False

    # --- numeric salary filter ----------------------------------------
    salary_attrs = list(_SALARY_ATTR.finditer(folded))
    if salary_attrs:
        amount = _nearest_amount(amounts, salary_attrs)
        if amount is not None and amount.value >= 1_000:
            direction = _comparator(folded, amount)
            if direction == "high":
                spec.min_salary = amount.value
                reasons.append(f"salary>={amount.value}")
                filters_found = True
            elif direction == "low":
                spec.max_salary = amount.value
                reasons.append(f"salary<={amount.value}")
                filters_found = True
            elif list_word or count_word:
                # "৫০ হাজার টাকা বেতনের সব পদ" -> at least that salary.
                # A bare fact question with a number ("বেতন ৫০০০০ টাকা?")
                # has no exhaustive marker and stays on RAG.
                spec.min_salary = amount.value
                reasons.append(f"salary>={amount.value}")
                filters_found = True

    # --- numeric age-limit filter --------------------------------------
    age_attrs = list(_AGE_ATTR.finditer(folded))
    if age_attrs:
        amount = _nearest_amount(amounts, age_attrs)
        if amount is not None and 14 <= amount.value <= 100:
            direction = _comparator(folded, amount)
            if direction == "high":
                spec.min_age = amount.value
                reasons.append(f"age_limit>={amount.value}")
                filters_found = True
            elif direction == "low":
                spec.max_age = amount.value
                reasons.append(f"age_limit<={amount.value}")
                filters_found = True
            elif list_word or count_word:
                spec.max_age = amount.value
                spec.min_age = amount.value
                reasons.append(f"age_limit={amount.value}")
                filters_found = True

    # --- numeric vacancy filter ----------------------------------------
    vacancy_attrs = list(_VACANCY_ATTR.finditer(folded))
    if vacancy_attrs:
        amount = _nearest_amount(amounts, vacancy_attrs)
        if amount is not None and amount.value >= 1:
            direction = _comparator(folded, amount)
            if direction == "high":
                spec.min_vacancies = amount.value
                reasons.append(f"vacancies>={amount.value}")
                filters_found = True
            elif direction == "low":
                spec.max_vacancies = amount.value
                reasons.append(f"vacancies<={amount.value}")
                filters_found = True
            elif list_word or count_word:
                spec.min_vacancies = amount.value
                spec.max_vacancies = amount.value
                reasons.append(f"vacancies={amount.value}")
                filters_found = True

    # --- deadline filter -----------------------------------------------
    deadline_attrs = list(_DEADLINE_ATTR.finditer(folded))
    if deadline_attrs and date_spans:
        def _span_gap(date_span: Tuple[int, int, str]) -> int:
            d_start, d_end, _ = date_span
            return min(
                max(0, max(d_start - attr.end(), attr.start() - d_end))
                for attr in deadline_attrs
            )

        chosen_date = min(date_spans, key=_span_gap)
        first_start, first_end, iso = chosen_date
        direction = _direction_near(
            folded, first_start, first_end, _BEFORE_RE, _AFTER_RE
        )
        if direction == "before":
            spec.deadline_before = iso
            reasons.append(f"deadline<={iso}")
            filters_found = True
        elif direction == "after":
            spec.deadline_after = iso
            reasons.append(f"deadline>={iso}")
            filters_found = True
        elif list_word or count_word:
            spec.deadline_before = iso
            spec.deadline_after = iso
            reasons.append(f"deadline={iso}")
            filters_found = True

    # --- post / qualification substring filters ------------------------
    post = _extract_post(text)
    if post:
        spec.post_contains = post
        reasons.append(f"post~{post}")

    qualification, qualification_terms = _extract_qualification(text)
    if qualification and (list_word or count_word or filters_found):
        spec.qualification_contains = qualification
        spec.qualification_terms = qualification_terms
        reasons.append(f"qualification~{qualification}")

    # --- intent / aggregate --------------------------------------------
    structured = False
    aggregate: Optional[str] = None
    if count_word and (vacancy_context or domain):
        structured = True
        if vacancy_context or _TOTAL_POSTS_RE.search(folded):
            aggregate = "sum_vacancies"
            reasons.append("total_vacancies")
        else:
            aggregate = "count"
            reasons.append("count")

    if list_word and domain:
        structured = True
        reasons.append("list")

    if filters_found:
        structured = True

    if not structured:
        return RouteDecision(reason="not exhaustive/filter-shaped")

    # A query with no post/vacancy/qualification mention is still routed when
    # it carries an explicit numeric filter ("salary above 50,000").
    return RouteDecision(
        structured=True,
        query=spec,
        aggregate=aggregate,
        reason=", ".join(reasons),
    )


__all__ = ["RouteDecision", "route_query"]
