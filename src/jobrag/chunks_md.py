"""Render one document's chunks as a readable ``chunks.md`` file.

The file is generated from the same chunk dictionaries that are embedded into
ChromaDB, so it needs no OCR, no embedding model and no database read.  Each
record chunk becomes a field/value table; paragraphs become blockquotes.  The
chunk ids match the deterministic ids stored in ChromaDB.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from .vector_store import default_chunk_id

_FIELD_RE = re.compile(r"^\*\*(.+?):\*\*\s*(.*)$")


def _esc(text: str) -> str:
    return text.replace("|", "\\|")


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _sections(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group contiguous runs of the same kind into readable sections."""
    if not chunks:
        return []
    runs: List[tuple[str, int, int]] = []
    start = 0
    current = chunks[0].get("meta", {}).get("kind", "unknown")
    for index in range(1, len(chunks)):
        kind = chunks[index].get("meta", {}).get("kind", "unknown")
        if kind != current:
            runs.append((current, start, index))
            start = index
            current = kind
    runs.append((current, start, len(chunks)))

    has_records = any(kind == "record" for kind, _, _ in runs)
    sections: List[Dict[str, Any]] = []
    record_count = 0
    for kind, begin, end in runs:
        if kind == "record":
            record_count += 1
            title = "Job records" if record_count == 1 else "Job records (continued)"
            desc = "One chunk per job posting (table row)."
        elif kind == "paragraph":
            if has_records and begin == 0:
                title = "Front matter"
                desc = "Circular reference and introductory text."
            elif has_records and end == len(chunks):
                title = "Instructions and footer"
                desc = "Application rules, notes and sign-off."
            else:
                title = "Paragraphs"
                desc = "Narrative text and notes."
        else:
            title = f"{kind.capitalize()} chunks"
            desc = "Other indexed chunks."
        sections.append(
            {"title": title, "begin": begin, "end": end, "desc": desc,
             "anchor": _slug(title)}
        )
    return sections


def render_chunks_md(
    chunks: List[Dict[str, Any]],
    source_pdf: str,
) -> str:
    """Return the Markdown body for *chunks*."""
    out: List[str] = []
    out.append(f"# Chunks — `{source_pdf}`\n")
    out.append(
        "Exported from the ChromaDB collection `jobcirculars` "
        "(`~/.cache/jobrag/vectorstore/chroma/chroma.sqlite3`).\n"
    )

    kinds = Counter(
        chunk.get("meta", {}).get("kind", "unknown") for chunk in chunks
    )
    pages = sorted(
        chunk.get("meta", {}).get("page", 0)
        for chunk in chunks
        if chunk.get("meta", {}).get("page") is not None
    )
    fingerprint = next(
        (
            chunk.get("meta", {}).get("fingerprint")
            for chunk in chunks
            if chunk.get("meta", {}).get("fingerprint")
        ),
        None,
    )

    out.append("## Summary\n")
    out.append(f"- **Source PDF:** `{source_pdf}`")
    out.append(f"- **Total chunks:** {len(chunks)}")
    if kinds:
        out.append("- **Breakdown:** " + ", ".join(
            f"{count} {kind}{'s' if count != 1 else ''}"
            for kind, count in kinds.items()
        ))
    if pages:
        out.append(f"- **Pages:** {pages[0] + 1}–{pages[-1] + 1} (1-based)")
    if fingerprint:
        out.append(f"- **Source fingerprint:** `{fingerprint}`")
    out.append("- **Embedding model:** `intfloat/multilingual-e5-small` (384-dimensional)\n")

    sections = _sections(chunks)
    if sections:
        out.append("## Contents\n")
        for section in sections:
            begin = section["begin"] + 1
            end = section["end"]
            range_text = f"chunk {begin}" if begin == end else f"chunks {begin}–{end}"
            out.append(
                f"- [**{section['title']}** — {range_text}]"
                f"(#{section['anchor']}) — {section['desc']}"
            )
        out.append("")

    if not chunks:
        out.append("_No chunks were produced for this output._\n")
        return "\n".join(out).rstrip() + "\n"

    for section in sections:
        out.append(f"## {section['title']}\n")
        count = section["end"] - section["begin"]
        out.append(
            f"{section['desc']} ({count} chunk{'s' if count != 1 else ''})\n"
        )
        for index in range(section["begin"], section["end"]):
            chunk = chunks[index]
            meta = chunk.get("meta", {})
            page = meta.get("page", 0) + 1
            kind = meta.get("kind", "unknown")
            chunk_id = default_chunk_id(index, chunk)
            text = chunk.get("text", "")

            if kind == "record":
                heading = f"### Chunk {index + 1} · Record"
                post = str(meta.get("post_name", "")).strip()
                if post:
                    heading += f" — {post}"
                out.append(heading + "\n")
                badges = [f"Page {page}", f"`{kind}`", f"`{chunk_id}`"]
                if meta.get("age_max") is not None:
                    badges.append(f"Age max: **{meta['age_max']}**")
                if meta.get("vacancies") is not None:
                    badges.append(f"Vacancies: **{meta['vacancies']}**")
                if meta.get("n_fields") is not None:
                    badges.append(f"Fields: **{meta['n_fields']}**")
                out.append(" · ".join(badges) + "\n")
                out.append("| Field | Value |")
                out.append("| --- | --- |")
                for line in text.splitlines():
                    match = _FIELD_RE.match(line)
                    if match:
                        out.append(
                            f"| **{_esc(match.group(1))}** | {_esc(match.group(2))} |"
                        )
                    else:
                        out.append(f"| {_esc(line)} | |")
                out.append("")
            else:
                out.append(f"### Chunk {index + 1} · {kind.capitalize()}\n")
                out.append(" · ".join([f"Page {page}", f"`{kind}`", f"`{chunk_id}`"]) + "\n")
                for line in text.splitlines():
                    out.append(f"> {line}")
                out.append("")
            out.append("---\n")

    return "\n".join(out).rstrip() + "\n"


def write_chunks_md(
    out_dir: str | Path,
    chunks: List[Dict[str, Any]],
    source_pdf: str | None = None,
) -> Path:
    """Write ``chunks.md`` into *out_dir* atomically and return its path."""
    out_dir = Path(out_dir)
    source = source_pdf or (
        chunks[0].get("meta", {}).get("source_pdf") if chunks else None
    ) or out_dir.name
    content = render_chunks_md(chunks, source)
    target = out_dir / "chunks.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if target.exists() and target.read_text(encoding="utf-8") == content:
            return target
    except OSError:
        pass
    tmp = out_dir / "chunks.md.tmp"
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)
    return target
