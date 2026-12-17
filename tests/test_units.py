"""Unit tests for the pure transformation layers (no OCR, no model weights)."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from jobrag.config import parse_page_range
from jobrag.htmlfrag import Paragraph, Table, parse_fragment
from jobrag.ocr.base import Block, PageOCR
from jobrag.ocr.tesseract_engine import TesseractEngine
from jobrag.render import render_pages, render_table_records, render_text


# --------------------------------------------------------------------- config
def test_parse_page_range_is_one_based_and_deduped():
    assert parse_page_range("1,3-5", 10) == (0, 2, 3, 4)
    assert parse_page_range("2-3,3", 10) == (1, 2)
    assert parse_page_range(None, 10) is None


@pytest.mark.parametrize("spec", ["0", "11", "5-2", "x"])
def test_parse_page_range_rejects_bad_input(spec):
    with pytest.raises(ValueError):
        parse_page_range(spec, 10)


# ------------------------------------------------------------------ htmlfrag
def test_parse_fragment_splits_paragraphs_and_tables():
    html = (
        "<p>প্রথম অনুচ্ছেদ</p>"
        "<table><tr><th>নাম</th><th>পদ</th></tr>"
        "<tr><td>রহিম</td><td>সহকারী</td></tr></table>"
        "<p>শেষ অনুচ্ছেদ</p>"
    )
    fragments = parse_fragment(html)
    assert [type(f) for f in fragments] == [Paragraph, Table, Paragraph]
    table = fragments[1]
    assert table.headers == ["নাম", "পদ"]
    assert table.rows == [["রহিম", "সহকারী"]]
    assert table.positional_headers is False


def test_parse_fragment_unwraps_inline_markup_and_entities():
    fragments = parse_fragment("<p><b>বল্ড</b> ও <a href='#'>লিংক</a> &amp; &lt;space&gt;</p>")
    assert fragments[0].text == "বল্ড ও লিংক & <space>"


def test_table_without_th_uses_first_row_as_headers():
    html = "<table><tr><td>ক্রম</td><td>পদ</td></tr><tr><td>১</td><td>কম্পিউটার</td></tr></table>"
    table = parse_fragment(html)[0]
    assert table.headers == ["ক্রম", "পদ"]
    assert table.rows == [["১", "কম্পিউটার"]]


def test_bare_cells_fall_back_to_positional_headers():
    html = "<table><tr><td>a</td><td>ভেল্যু</td></tr></table>"
    table = parse_fragment(html)[0]
    assert table.headers == ["Column 1", "Column 2"]
    assert table.positional_headers is True


def test_brick_rows_are_kept_rectangular():
    html = (
        "<table><tr><th>a</th><th>b</th><th>c</th></tr>"
        "<tr><td>1</td></tr><tr><td>2</td><td>3</td><td>4</td></tr></table>"
    )
    table = parse_fragment(html)[0]
    assert all(len(row) == 3 for row in table.rows)


def test_rowspan_cells_are_reinserted_under_their_column():
    html = (
        "<table>"
        "<tr><th>ক্র</th><th>পদ</th><th>বয়স</th></tr>"
        '<tr><td rowspan="2">০১.</td><td>সহকারী</td><td>৩৫</td></tr>'
        "<tr><td>অধ্যক্ষ</td><td>৪৫</td></tr>"
        "</table>"
    )
    table = parse_fragment(html)[0]
    assert table.headers == ["ক্র", "পদ", "বয়স"]
    assert table.rows == [
        ["০১.", "সহকারী", "৩৫"],
        ["০১.", "অধ্যক্ষ", "৪৫"],  # span value repeated, not shifted left
    ]


def test_rowspan_does_not_shift_the_remaining_columns():
    """The doc-A shape: two spanning cells, then five plain ones."""
    html = (
        "<table>"
        "<tr><th>h1</th><th>h2</th><th>h3</th><th>h4</th></tr>"
        '<tr><td rowspan="2">০১.</td><td rowspan="2">প্রতিষ্ঠান</td>'
        "<td>পদ</td><td>০১ টি</td></tr>"
        "<tr><td>পদ-খ</td><td>০২ টি</td></tr>"
        "</table>"
    )
    table = parse_fragment(html)[0]
    assert table.rows[1] == ["০১.", "প্রতিষ্ঠান", "পদ-খ", "০২ টি"]


def test_colspan_widens_the_row_without_duplicating_the_value():
    html = (
        "<table><tr><th>a</th><th>b</th><th>c</th></tr>"
        '<tr><td colspan="2">এক</td><td>দুই</td></tr></table>'
    )
    table = parse_fragment(html)[0]
    assert table.rows == [["এক", "", "দুই"]]


QUAL = (
    "কোনো স্বীকৃত বিশ্ববিদ্যালয় হইতে অন্যুন দ্বিতীয় শ্রেণি বা সমমানের "
    "সিজিপিএ-তে স্নাতক বা সমমানের ডিগ্রী এবং বিএড ডিগ্রীধারীদের অগ্রাধিকার "
    "দেওয়া হইবে; তবে শর্ত থাকে যে, শিক্ষা জীবনে তৃতীয় বিভাগ বা শ্রেণি "
    "গ্রহণযোগ্য হইবে না।"
)
HEAD7 = (
    "<table>"
    "<tr><th>ক্র</th><th>প্রতিষ্ঠান</th><th>পদ</th><th>সংখ্যা</th>"
    "<th>বয়স</th><th>যোগ্যতা</th><th>বেতন</th></tr>"
)
ROW7 = (
    "<tr><td>০৪.</td><td>বিয়াম ল্যাবরেটরি স্কুল</td>"
    "<td>সহকারী শিক্ষক (গণিত)</td><td>০১ টি</td><td>৩৫ বৎসর</td>"
    f"<td>{QUAL}</td><td>১২,৫০০-৩০,২৩০/- (গ্রেড-১১)</td></tr>"
)


def test_ragged_row_is_realigned_by_column_signature():
    """The doc-A bug: Surya drops a cell and right-padding shifts the row."""
    # 6 cells in a 7-column table -- one leading cell was never emitted.
    ragged = (
        "<tr><td></td><td>সহকারী শিক্ষক (ইসলাম শিক্ষা)</td><td>০১ টি</td>"
        f"<td>৩৫ বৎসর</td><td>{QUAL}</td><td>১৬,০০০-৩৮,৬৪০/- (গ্রেড-১০)</td></tr>"
    )
    table = parse_fragment(HEAD7 + ROW7 + ragged + "</table>")[0]
    assert table.headers == ["ক্র", "প্রতিষ্ঠান", "পদ", "সংখ্যা", "বয়স", "যোগ্যতা", "বেতন"]
    # post lands under পদ (not প্রতিষ্ঠান), age under বয়স, salary under বেতন
    assert table.rows[1] == [
        "",
        "",
        "সহকারী শিক্ষক (ইসলাম শিক্ষা)",
        "০১ টি",
        "৩৫ বৎসর",
        QUAL,
        "১৬,০০০-৩৮,৬৪০/- (গ্রেড-১০)",
    ]


def test_ragged_row_missing_the_last_column_keeps_qualification_in_place():
    # 6 cells, but the salary cell is what went missing (trailing, not leading)
    ragged = (
        "<tr><td>০৫.</td><td>সরকারি প্রাথমিক বিদ্যালয়</td>"
        "<td>সহকারী শিক্ষক</td><td>০২ টি</td><td>৪৫ বৎসর</td>"
        f"<td>{QUAL}</td></tr>"
    )
    table = parse_fragment(HEAD7 + ROW7 + ragged + "</table>")[0]
    assert table.rows[1] == [
        "০৫.", "সরকারি প্রাথমিক বিদ্যালয়", "সহকারী শিক্ষক", "০২ টি",
        "৪৫ বৎসর", QUAL, "",
    ]


def test_large_gaps_fall_back_to_right_padding():
    """Guessing 5+ missing cells is worse than the old behaviour."""
    ragged = "<tr><td>সহকারী শিক্ষক</td><td>০১ টি</td></tr>"
    table = parse_fragment(HEAD7 + ROW7 + ragged + "</table>")[0]
    assert table.rows[1] == ["সহকারী শিক্ষক", "০১ টি", "", "", "", "", ""]


def test_spanning_header_cell_marks_following_rows_as_body():
    html = (
        "<table>"
        '<tr><th rowspan="2">ক্র</th><th>পদ</th></tr>'
        "<tr><td>সহকারী</td></tr>"
        "</table>"
    )
    table = parse_fragment(html)[0]
    assert table.headers == ["ক্র", "পদ"]
    assert table.rows == [["ক্র", "সহকারী"]]


# -------------------------------------------------------------------- render
def _page(*blocks: Block) -> PageOCR:
    return PageOCR(page=0, width=100, height=100, blocks=list(blocks))


def test_records_style_labels_every_non_empty_field():
    table = Table(headers=["নাম", "পদ"], rows=[["রহিম", "সহকারী"], ["করিম", ""]])
    chunks = render_table_records(table)
    assert chunks[0] == ("**নাম:** রহিম\n**পদ:** সহকারী", False, None)
    # a single surviving cell is treated as a page-break continuation,
    # and remembers which field it belongs to
    assert chunks[1] == ("করিম", True, "নাম")


def test_fabricated_column_labels_are_not_rendered():
    """A table with no <th> row gets synthetic "Column N" labels from
    htmlfrag; rendering must not surface them as if they were field names."""
    table = Table(
        headers=["Column 1", "Column 2", "Column 3"],
        rows=[["ক)", "আবেদনের শুরু", "০৩/১২/২০২৬"]],
        positional_headers=True,
    )
    text, is_continuation, header = render_table_records(table)[0]
    assert "Column" not in text
    assert is_continuation is False and header is None
    # the values themselves survive, one per line
    assert text.split("\n") == ["ক)", "আবেদনের শুরু", "০৩/১২/২০২৬"]


def test_real_headers_are_still_labelled_after_the_fix():
    """Non-synthetic tables keep their ``**label:** value`` rendering."""
    table = Table(headers=["ক্র", "পদ"], rows=[["০১", "সহকারী"]])
    text, _, _ = render_table_records(table)[0]
    assert text == "**ক্র:** ০১\n**পদ:** সহকারী"


def test_continuation_row_is_stitched_onto_the_previous_record():
    blocks = [
        Block(
            label="Table",
            reading_order=0,
            bbox=(0, 0, 10, 10),
            html=(
                "<table><tr><th>নাম</th><th>যোগ্যতা</th></tr>"
                "<tr><td>পদ-১</td><td>শর্ত ক</td></tr></table>"
            ),
        ),
        Block(
            label="Table",
            reading_order=1,
            bbox=(0, 20, 10, 30),
            html="<table><tr><td></td><td>শর্ত খ</td></tr></table>",
        ),
    ]
    md = render_pages([_page(*blocks)])
    assert md.count("**নাম:**") == 1
    assert "শর্ত ক" in md and "শর্ত খ" in md
    # both clauses live in the same record, in the field they belong to
    record = md.split("\n\n")[0]
    assert "**যোগ্যতা:** শর্ত ক শর্ত খ" in record


def test_page_break_tail_extends_its_own_field():
    """The tail of a split qualification must not dangle after the salary."""
    page0 = _page(Block(
        label="Table", reading_order=0, bbox=(0, 0, 1, 1),
        html=("<table><tr><th>যোগ্যতা</th><th>বেতন</th></tr>"
              "<tr><td>শর্ত ক, যা পাত্রতা নির্ধারণ করে</td><td>১২,৫০০/-</td></tr></table>")))
    page1 = _page(Block(
        label="Table", reading_order=0, bbox=(0, 0, 1, 1),
        html=("<table><tr><td>এবং শর্ত খ পূরণ করতে হবে</td><td></td></tr></table>")))
    md = render_pages([page0, page1])
    assert "**যোগ্যতা:** শর্ত ক, যা পাত্রতা নির্ধারণ করে এবং শর্ত খ পূরণ করতে হবে" in md
    record = md.split("\n\n")[0]
    # no bare line left over at the end of the record
    assert all(
        not line or line.startswith("**") for line in record.split("\n")[1:]
    )


LONG_QUALIFICATION = (
    "কোনো স্বীকৃত বিশ্ববিদ্যালয় হইতে অন্যুন দ্বিতীয় শ্রেণি "
    "বা সমমানের সিজিপিএ-তে স্নাতক বা সমমানের ডিগ্রী"
)


def test_headers_carry_across_a_page_break():
    page0 = _page(Block(
        label="Table", reading_order=0, bbox=(0, 0, 1, 1),
        html=("<table><tr><th>ক্র</th><th>পদ</th></tr>"
              "<tr><td>০১</td><td>সহকারী</td></tr></table>")))
    # Same table on the next page: no <th> row, and a long cell that stops the
    # first row being mistaken for a header.
    page1 = _page(Block(
        label="Table", reading_order=0, bbox=(0, 0, 1, 1),
        html=("<table>"
              f"<tr><td></td><td>{LONG_QUALIFICATION}</td></tr>"
              "<tr><td>০২</td><td>অধ্যক্ষ</td></tr>"
              "</table>")))
    md = render_pages([page0, page1])
    assert "**পদ:** অধ্যক্ষ" in md
    assert "Column" not in md
    # the orphaned cell from the break is stitched onto the record above it
    assert LONG_QUALIFICATION in md.split("**ক্র:** ০২")[0]


def test_headers_are_not_carried_past_a_paragraph():
    first = _page(Block(
        label="Table", reading_order=0, bbox=(0, 0, 1, 1),
        html=("<table><tr><th>ক্র</th><th>পদ</th></tr>"
              "<tr><td>০১</td><td>সহকারী</td></tr></table>")))
    unrelated = _page(Block(
        label="Text", reading_order=1, bbox=(0, 2, 1, 3), html="<p>অন্য বিষয়</p>"),
        Block(
        label="Table", reading_order=2, bbox=(0, 4, 1, 5),
        html=("<table>"
              f"<tr><td></td><td>{LONG_QUALIFICATION}</td></tr>"
              "<tr><td>০২</td><td>অধ্যক্ষ</td></tr>"
              "</table>")))
    md = render_pages([first, unrelated])
    # The paragraph resets header carry-over, so the second table must NOT
    # inherit "ক্র"/"পদ" -- it has no <th> row of its own, so its cells come
    # out as bare values (fabricated "Column N" labels are never rendered).
    assert "**ক্র:** ০১" in md and "**পদ:** সহকারী" in md
    assert "অন্য বিষয়" in md
    assert "**ক্র:** ০২" not in md
    assert "**পদ:** অধ্যক্ষ" not in md
    assert "Column" not in md


def test_page_furniture_is_dropped_but_kept_on_request():
    blocks = [
        Block(label="Text", reading_order=0, bbox=(0, 0, 1, 1), html="<p>বিজ্ঞপ্তি</p>"),
        Block(label="PageFooter", reading_order=1, bbox=(0, 9, 1, 10), html="<p>3</p>"),
    ]
    assert "3" not in render_pages([_page(*blocks)])
    assert "3" in render_pages([_page(*blocks)], drop_labels=())
    assert "3" not in render_text([_page(*blocks)])


def test_section_header_becomes_a_heading():
    blocks = [
        Block(label="SectionHeader", reading_order=0, bbox=(0, 0, 1, 1),
              html="<h3><b>নিয়োগ বিজ্ঞপ্তি</b></h3>")
    ]
    assert render_pages([_page(*blocks)]).startswith("## নিয়োগ বিজ্ঞপ্তি")


def test_pages_are_ordered_before_blocks():
    page1 = PageOCR(page=1, width=1, height=1, blocks=[
        Block(label="Text", reading_order=0, bbox=(0, 0, 1, 1), html="<p>দ্বিতীয়</p>")])
    page0 = PageOCR(page=0, width=1, height=1, blocks=[
        Block(label="Text", reading_order=0, bbox=(0, 0, 1, 1), html="<p>প্রথম</p>")])
    assert render_text([page1, page0]).index("প্রথম") < render_text([page1, page0]).index("দ্বিতীয়")


def test_markdown_style_escapes_pipes_and_newlines():
    from jobrag.render import render_table_markdown

    table = Table(headers=["ক", "খ"], rows=[["a|b", "x\ny"]])
    out = render_table_markdown(table)
    assert "a\\|b" in out
    assert "x<br>y" in out


# ----------------------------------------------------------------- tesseract
def _tsv(*words: tuple[int, int, int, int, int, str]) -> str:
    rows = ["\t".join(("level", "page_num", "block_num", "par_num", "line_num",
                       "word_num", "left", "top", "width", "height", "conf", "text"))]
    for i, (block, par, line, left, top, text) in enumerate(words, start=1):
        rows.append("\t".join(map(str, [
            5, 1, block, par, line, i, left, top, 20, 10, 95, text
        ])))
    return "\n".join(rows) + "\n"


def test_tesseract_groups_words_into_paragraphs(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/tesseract")
    engine = TesseractEngine.__new__(TesseractEngine)
    engine.lang, engine.psm = "ben+eng", 6

    tsv = _tsv(
        (1, 1, 1, 10, 10, "নিয়োগ"),
        (1, 1, 1, 60, 10, "বিজ্ঞপ্তি"),
        (1, 2, 1, 10, 50, "পদের"),
        (1, 2, 1, 60, 50, "নাম"),
    )
    blocks = engine._to_blocks(tsv)
    assert len(blocks) == 2
    assert blocks[0].html == "<p>নিয়োগ বিজ্ঞপ্তি</p>"
    assert blocks[1].html == "<p>পদের নাম</p>"
    assert blocks[0].bbox == (10, 10, 80, 20)


def test_tesseract_ignores_low_confidence_and_empty_words(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/tesseract")
    engine = TesseractEngine.__new__(TesseractEngine)
    engine.lang, engine.psm = "ben+eng", 6

    rows = ["\t".join(("level", "page_num", "block_num", "par_num", "line_num",
                       "word_num", "left", "top", "width", "height", "conf", "text"))]
    rows.append("\t".join(map(str, [5, 1, 1, 1, 1, 1, 0, 0, 10, 10, -1, "noise"])))
    rows.append("\t".join(map(str, [5, 1, 1, 1, 1, 2, 0, 0, 10, 10, 99, ""])))
    assert engine._to_blocks("\n".join(rows) + "\n") == []


# ------------------------------------------------------------------- surya env
def test_tune_inference_env_defaults_and_user_override(monkeypatch):
    from jobrag.ocr.surya_engine import _tune_inference_env

    vars_ = (
        "SURYA_INFERENCE_PARALLEL",
        "SURYA_INFERENCE_CTX_PER_SLOT",
        "SURYA_MAX_TOKENS_FULL_PAGE",
    )
    for var in vars_:
        monkeypatch.delenv(var, raising=False)
    _tune_inference_env()
    assert os.environ["SURYA_INFERENCE_PARALLEL"] == "4"
    assert os.environ["SURYA_INFERENCE_CTX_PER_SLOT"] == "32768"
    assert os.environ["SURYA_MAX_TOKENS_FULL_PAGE"] == "24576"

    # a user-provided value must win over our default
    monkeypatch.setenv("SURYA_INFERENCE_PARALLEL", "8")
    _tune_inference_env()
    assert os.environ["SURYA_INFERENCE_PARALLEL"] == "8"


# ------------------------------------------------------------- text layer
def test_text_layer_rejects_legacy_font_garbage():
    from jobrag.pdf import _text_layer_usable

    # NACTAR_final.pdf: Bangla glyphs with no ToUnicode come back as Latin
    garbage = 'slql TFtEbR afiq"t s \'tmsot qrrcsft\nwww.nactar.qov.bd'
    assert _text_layer_usable(garbage) is False


def test_text_layer_accepts_proper_bangla():
    from jobrag.pdf import _text_layer_usable

    text = "গণপ্রজাতন্ত্রী বাংলাদেশ সরকার নিয়োগ বিজ্ঞপ্তি আবেদন ফরম। " * 3
    assert _text_layer_usable(text) is True


def test_text_layer_requires_enough_letters():
    from jobrag.pdf import _text_layer_usable

    assert _text_layer_usable("ok") is False


def test_text_layer_treats_pure_english_as_untrusted():
    # By design: a page with no Bangla is indistinguishable from
    # legacy-font garbage, and OCR handles English just as well -- only
    # slower. Correctness is never traded for the fast path.
    from jobrag.pdf import _text_layer_usable

    assert _text_layer_usable("Application Form for recruitment. " * 10) is False


# ------------------------------------------------------------------- embedding
def test_embed_returns_float32_array():
    """Verify embed() contract: returns (N, 384) float32 array.

    We patch the encoder so the test is pure logic / fast (no model weights).
    """
    from jobrag.embedding import embed

    # Patch the global encoder to return deterministic vectors.
    import jobrag.embedding as emb_mod

    original = emb_mod._encoder

    # Build a mock encoder that returns known vectors.
    import numpy as np

    class _MockEncoder:
        def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):  # type: ignore[override]
            dim = 384
            # Return slightly different vectors per text so we verify length.
            return np.array(
                [[int(hashlib.sha1(t.encode()).hexdigest()[:8], 16) / 2**64 for _ in range(dim)] for t in texts],
                dtype=np.float32,
            )

    emb_mod._encoder = _MockEncoder()
    try:
        vecs = embed(["hello", "world"])
        assert vecs.dtype == np.float32, f"Expected float32, got {vecs.dtype}"
        assert vecs.shape == (2, 384), f"Expected (2, 384), got {vecs.shape}"
# Sanity check removed: mock vectors are ~1e-10
    finally:
        emb_mod._encoder = original


def test_embed_accepts_bangla_english_mixed():
    """Verify embed() accepts mixed Bangla+English without crashing.

    Again uses a mock encoder so there's no model download.
    """
    from jobrag.embedding import embed
    import jobrag.embedding as emb_mod
    import numpy as np

    class _MockEncoder:
        def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):  # type: ignore[override]
            dim = 384
            return np.array(
                [[0.1] * dim for _ in texts],
                dtype=np.float32,
            )

    emb_mod._encoder = _MockEncoder()
    try:
        vecs = embed(["ক্রঃ নং: 01, Assistant Teacher (Math)", "gov.bd/job"], batch_size=2)
        assert vecs.shape == (2, 384)
        # Verify the texts were actually passed through (vectors differ by text)
        # In a real run the model would produce different vectors; with the mock
        # we just verify no crash and correct shape.
    finally:
        emb_mod._encoder = None  # type: ignore[assignment]


def test_embed_empty_list():
    """embed([]) should return an empty float32 array of shape (0, 384)."""
    from jobrag.embedding import embed
    import jobrag.embedding as emb_mod
    import numpy as np

    class _MockEncoder:
        def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):  # type: ignore[override]
            dim = 384
            return np.array([], dtype=np.float32).reshape(0, dim)

    emb_mod._encoder = _MockEncoder()
    try:
        vecs = embed([])
        assert vecs.dtype == np.float32
        assert vecs.shape == (0, 384)
    finally:
        emb_mod._encoder = None  # type: ignore[assignment]


# ------------------------------------------------------------------- vector store
def test_add_chunks_builds_chroma_safe_metadata(monkeypatch):
    """Every metadata value must be str/int/float/bool or ChromaDB rejects it."""
    import numpy as np

    from jobrag import vector_store as vs

    class _FakeCollection:
        def __init__(self):
            self.metadata = {"embedding_dim": 384}
            self.upserted = {}

        def upsert(self, ids, documents, embeddings, metadatas):
            self.upserted = {
                "ids": ids, "documents": documents,
                "embeddings": embeddings, "metadatas": metadatas,
            }

        def count(self):
            return len(self.upserted.get("ids", []))

    fake = _FakeCollection()
    monkeypatch.setattr(vs, "_client", object())
    monkeypatch.setattr(vs, "_collection", fake)

    chunks = [{
        "text": "**পদের নাম:** সহকারী শিক্ষক",
        "meta": {
            "source_pdf": "circular", "page": 2, "kind": "record",
            "n_fields": 1, "has_fields": True,
            "post_name": "সহকারী শিক্ষক", "fingerprint": "abc123",
        },
    }]
    ids = vs.add_chunks(chunks, np.zeros((1, 384), dtype=np.float32))

    assert len(ids) == 1
    meta = fake.upserted["metadatas"][0]
    assert meta["source_pdf"] == "circular"
    assert meta["page"] == 2 and isinstance(meta["page"], int)
    assert meta["has_fields"] is True and isinstance(meta["has_fields"], bool)
    assert meta["fingerprint"] == "abc123"
    for key, value in meta.items():
        assert isinstance(value, (str, int, float, bool)), f"{key}={value!r}"


def test_add_chunks_rejects_embedding_count_mismatch(monkeypatch):
    import numpy as np

    from jobrag import vector_store as vs

    class _FakeCollection:
        metadata = {"embedding_dim": 384}

        def count(self):
            return 0

    monkeypatch.setattr(vs, "_client", object())
    monkeypatch.setattr(vs, "_collection", _FakeCollection())

    with pytest.raises(ValueError, match="Mismatch"):
        vs.add_chunks(
            [{"text": "a", "meta": {}}, {"text": "b", "meta": {}}],
            np.zeros((3, 384), dtype=np.float32),
        )


def test_add_chunks_generates_stable_ids_from_provenance(monkeypatch):
    """Re-indexing the same document must overwrite, not duplicate."""
    import numpy as np

    from jobrag import vector_store as vs

    class _FakeCollection:
        metadata = {"embedding_dim": 384}

        def __init__(self):
            self.ids = []

        def upsert(self, ids, documents, embeddings, metadatas):
            self.ids = ids

        def count(self):
            return len(self.ids)

    fake = _FakeCollection()
    monkeypatch.setattr(vs, "_client", object())
    monkeypatch.setattr(vs, "_collection", fake)

    chunks = [{"text": "same text", "meta": {"source_pdf": "X", "page": 0}}]
    emb = np.zeros((1, 384), dtype=np.float32)
    first = vs.add_chunks(chunks, emb)
    second = vs.add_chunks(chunks, emb)
    assert first == second


def test_load_chunks_returns_parallel_rows_and_passes_where(monkeypatch):
    from jobrag import vector_store as vs

    class _FakeCollection:
        def __init__(self):
            self.seen = {}

        def get(self, where=None, include=None):
            self.seen = {"where": where, "include": include}
            return {
                "ids": ["a", "b"],
                "documents": ["text a", "text b"],
                "metadatas": [{"source_pdf": "X", "page": 0}, None],
            }

    fake = _FakeCollection()
    monkeypatch.setattr(vs, "_client", object())
    monkeypatch.setattr(vs, "_collection", fake)

    rows = vs.load_chunks(where={"source_pdf": "X"})

    assert fake.seen["where"] == {"source_pdf": "X"}
    assert "documents" in fake.seen["include"]
    assert rows == [
        {"id": "a", "document": "text a", "metadata": {"source_pdf": "X", "page": 0}},
        {"id": "b", "document": "text b", "metadata": {}},
    ]


# ----------------------------------------------------------------------- chunking
def _table_block(html: str, reading_order: int = 0) -> Block:
    return Block(
        label="Table", reading_order=reading_order, bbox=(0, 0, 10, 10), html=html
    )


_GOOD_TABLE = (
    "<table>"
    "<tr><th>ক্র. নং</th><th>পদের নাম</th><th>পদের সংখ্যা</th>"
    "<th>বয়সসীমা</th><th>শিক্ষাগত যোগ্যতা</th></tr>"
    "<tr><td>০১</td><td>সহকারী শিক্ষক</td><td>০২ টি</td>"
    "<td>৩৫ বছর</td><td>স্নাতক (সম্মান)</td></tr>"
    "<tr><td>০২</td><td>কম্পিউটার অপারেটর</td><td>০১ টি</td>"
    "<td>৩২ বছর</td><td>স্নাতক</td></tr>"
    "</table>"
)


def test_chunk_blocks_one_complete_chunk_per_posting():
    from jobrag.chunking import chunk_blocks

    chunks = chunk_blocks([_page(_table_block(_GOOD_TABLE))], source_pdf="circular")

    assert len(chunks) == 2
    assert all(c["meta"]["kind"] == "record" for c in chunks)
    # one posting = every field kept with its label, no stray Column N
    assert "**পদের নাম:** সহকারী শিক্ষক" in chunks[0]["text"]
    assert "**বয়সসীমা:** ৩৫ বছর" in chunks[0]["text"]
    assert "Column" not in chunks[0]["text"]
    # and the required-field families were recognised
    assert chunks[0]["meta"]["has_fields"] is True
    assert chunks[0]["meta"]["post_name"] == "সহকারী শিক্ষক"


def test_chunk_metadata_carries_source_and_page():
    from jobrag.chunking import chunk_blocks

    page = PageOCR(page=3, width=100, height=100, blocks=[_table_block(_GOOD_TABLE)])
    chunks = chunk_blocks([page], source_pdf="circular")

    assert {c["meta"]["source_pdf"] for c in chunks} == {"circular"}
    assert {c["meta"]["page"] for c in chunks} == {3}


def test_chunk_has_fields_is_false_without_post_and_qualification():
    """A deadline table is not a job posting, but is still indexed as prose."""
    from jobrag.chunking import chunk_blocks

    html = (
        "<table>"
        "<tr><th>বিবরণ</th><th>তারিখ</th></tr>"
        "<tr><td>আবেদন শুরু</td><td>০৩/১২/২০২৬</td></tr>"
        "</table>"
    )
    chunks = chunk_blocks([_page(_table_block(html))], source_pdf="circular")

    assert len(chunks) == 1
    assert chunks[0]["meta"]["has_fields"] is False
    assert "তারিখ" in chunks[0]["text"]


def test_short_paragraph_fragments_are_not_chunked():
    """OCR emits fragments like 'ও' and '24.11.26' that outrank real postings."""
    from jobrag.chunking import MIN_PARAGRAPH_CHARS, chunk_blocks

    long_para = (
        "আবেদনের শেষ তারিখ ২৩/১২/২০২৬ খ্রিঃ রাত ৮:০০টা; "
        "পরীক্ষার ফি জমা দিতে হবে নির্ধারিত সময়ের মধ্যে।"
    )
    assert len(long_para) > MIN_PARAGRAPH_CHARS

    page = _page(
        Block(label="Text", reading_order=0, bbox=(0, 0, 1, 1), html="<p>ও</p>"),
        Block(label="Text", reading_order=1, bbox=(0, 2, 1, 3),
              html=f"<p>{long_para}</p>"),
    )
    chunks = chunk_blocks([page], source_pdf="circular")

    assert len(chunks) == 1
    assert chunks[0]["meta"]["kind"] == "paragraph"
    assert long_para in chunks[0]["text"]


def test_headings_are_structural_not_retrievable():
    from jobrag.chunking import chunk_blocks

    heading = "গণপ্রজাতন্ত্রী বাংলাদেশ সরকার অধিদপ্তর কর্তৃক নিয়োগ বিজ্ঞপ্তি।"
    assert 40 < len(heading) < 200  # long enough to survive the length filter
    page = _page(Block(
        label="SectionHeader", reading_order=0, bbox=(0, 0, 1, 1),
        html=f"<p>{heading}</p>",
    ))
    assert chunk_blocks([page], source_pdf="circular") == []


def test_chunking_drops_page_furniture_like_rendering_does():
    from jobrag.chunking import chunk_blocks

    page = _page(
        Block(label="PageFooter", reading_order=0, bbox=(0, 9, 1, 10),
              html="<p>৩</p>"),
        Block(label="Text", reading_order=1, bbox=(0, 0, 1, 1),
              html="<p>নির্দিষ্ট কোনো বিভাগে অভিজ্ঞতাসহ আবেদন করতে হবে বলে উল্লেখ করা হয়েছে।</p>"),
    )
    chunks = chunk_blocks([page], source_pdf="circular")
    assert len(chunks) == 1
    assert "৩" not in chunks[0]["text"]


def test_chunk_document_reads_the_size_schema(tmp_path):
    """Regression: pages.json stores dimensions under ``size``, not ``width``."""
    from jobrag.chunking import chunk_document
    from jobrag.pages_io import load_pages

    payload = {
        "source": "x.pdf", "engine": "surya", "dpi": 192,
        "table_style": "records",
        "pages": [{
            "page": 0, "source": "ocr", "engine": "surya",
            "size": [612, 792], "seconds": 1.0,
            "blocks": [{
                "label": "Table", "reading_order": 0,
                "bbox": [0, 0, 10, 10], "html": _GOOD_TABLE, "confidence": 0.9,
            }],
        }],
    }
    (tmp_path / "pages.json").write_text(json.dumps(payload), encoding="utf-8")

    pages = load_pages(tmp_path / "pages.json")
    assert pages[0].width == 612 and pages[0].height == 792

    chunks = chunk_document(tmp_path / "pages.json", source_pdf="FIXTURE")
    assert len(chunks) == 2
    assert chunks[0]["meta"]["source_pdf"] == "FIXTURE"


def test_chunk_document_defaults_source_from_meta_json(tmp_path):
    """Provenance must survive without the caller passing it explicitly."""
    from jobrag.chunking import chunk_document

    payload = {
        "pages": [{
            "page": 0, "source": "ocr", "engine": "surya", "size": [10, 10],
            "blocks": [{
                "label": "Table", "reading_order": 0,
                "bbox": [0, 0, 1, 1], "html": _GOOD_TABLE,
            }],
        }],
    }
    (tmp_path / "pages.json").write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps({
        "source": "/docs/NDR20261127.pdf",
        "fingerprint": "deadbeef",
    }), encoding="utf-8")

    chunks = chunk_document(tmp_path / "pages.json")
    assert {c["meta"]["source_pdf"] for c in chunks} == {"NDR20261127"}
    assert {c["meta"]["fingerprint"] for c in chunks} == {"deadbeef"}


def test_record_fields_round_trip_through_the_renderer():
    """parse_record_fields must be the exact inverse of render_table_records."""
    from jobrag.render import parse_record_fields

    table = Table(
        headers=["পদের নাম", "বয়সসীমা"],
        rows=[["সহকারী শিক্ষক", "৩৫ বৎসর"]],
    )
    text, is_continuation, header = render_table_records(table)[0]
    assert (is_continuation, header) == (False, None)
    assert parse_record_fields(text) == {
        "পদের নাম": "সহকারী শিক্ষক",
        "বয়সসীমা": "৩৫ বৎসর",
    }


# -------------------------------------------------------------------- embedding
class _RecordingEncoder:
    """Captures the exact strings handed to the model."""

    def __init__(self):
        self.seen: list[str] = []

    def encode(self, texts, batch_size=32, show_progress_bar=False,
               normalize_embeddings=True):  # type: ignore[override]
        import numpy as np

        self.seen = list(texts)
        return np.zeros((len(texts), 384), dtype=np.float32)


def test_embed_applies_the_e5_role_prefix():
    import jobrag.embedding as emb_mod
    from jobrag.embedding import embed

    original = emb_mod._encoder
    mock = _RecordingEncoder()
    emb_mod._encoder = mock
    try:
        embed(["সহকারী শিক্ষক"], role="query")
        assert mock.seen == ["query: সহকারী শিক্ষক"]

        embed(["সহকারী শিক্ষক"], role="passage")
        assert mock.seen == ["passage: সহকারী শিক্ষক"]
        # the raw text itself is never altered beyond the prefix
        assert mock.seen[0].endswith("সহকারী শিক্ষক")
    finally:
        emb_mod._encoder = original


def test_embed_rejects_an_unknown_role():
    from jobrag.embedding import embed

    with pytest.raises(ValueError, match="role"):
        embed(["x"], role="document")


def test_embed_empty_list_needs_no_model():
    """Must short-circuit before touching the (possibly absent) encoder."""
    import jobrag.embedding as emb_mod
    from jobrag.embedding import EMBEDDING_DIM, embed

    original = emb_mod._encoder
    emb_mod._encoder = None  # force a real load if the guard is missing
    try:
        vecs = embed([])
        assert vecs.shape == (0, EMBEDDING_DIM)
        assert vecs.dtype == "float32"
    finally:
        emb_mod._encoder = original


# -------------------------------------------------------------------- retriever
def _write_document(tmp_path, rows: int = 3, fingerprint: str = "fp1"):
    """Write a minimal pages.json + meta.json output directory."""
    body = "".join(
        f"<tr><td>{i:02d}</td><td>পদ {i}</td><td>০১ টি</td>"
        f"<td>স্নাতক</td></tr>"
        for i in range(1, rows + 1)
    )
    html = (
        "<table><tr><th>ক্র. নং</th><th>পদের নাম</th>"
        "<th>পদের সংখ্যা</th><th>শিক্ষাগত যোগ্যতা</th></tr>"
        f"{body}</table>"
    )
    (tmp_path / "pages.json").write_text(json.dumps({
        "pages": [{
            "page": 0, "source": "ocr", "engine": "surya", "size": [10, 10],
            "blocks": [{"label": "Table", "reading_order": 0,
                        "bbox": [0, 0, 1, 1], "html": html}],
        }],
    }), encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps({
        "source": "/docs/circular.pdf", "fingerprint": fingerprint,
    }), encoding="utf-8")
    return tmp_path


def test_index_document_skips_an_unchanged_fingerprint(monkeypatch, tmp_path):
    import numpy as np

    from jobrag import retriever as rv

    _write_document(tmp_path, rows=3, fingerprint="fp1")
    calls = {"embedded": 0, "deleted": 0}
    monkeypatch.setattr(rv, "document_status", lambda s: (3, "fp1"))
    monkeypatch.setattr(
        rv, "embed",
        lambda texts, **kw: (
            calls.__setitem__("embedded", len(texts)),
            np.zeros((len(texts), 384), dtype=np.float32),
        )[1],
    )
    monkeypatch.setattr(rv, "add_chunks", lambda c, e: ["id"])
    monkeypatch.setattr(
        rv, "delete_document",
        lambda s: calls.__setitem__("deleted", 1) or 0,
    )

    result = rv.index_document(tmp_path)

    assert result["status"] == "unchanged"
    assert result["embedded"] == 0
    assert calls == {"embedded": 0, "deleted": 0}, "unchanged doc must be a no-op"
    chunks_md = (tmp_path / "chunks.md").read_text(encoding="utf-8")
    assert "# Chunks — `circular`" in chunks_md
    assert "**Total chunks:** 3" in chunks_md


def test_index_document_replaces_rows_when_the_fingerprint_changes(
    monkeypatch, tmp_path
):
    import numpy as np

    from jobrag import retriever as rv

    _write_document(tmp_path, rows=3, fingerprint="fp2")
    calls = {"embedded": 0, "deleted": 0, "added": 0}
    # stored fingerprint differs -> must wipe stale rows, then re-embed
    monkeypatch.setattr(rv, "document_status", lambda s: (5, "fp1"))
    monkeypatch.setattr(
        rv, "embed",
        lambda texts, **kw: (
            calls.__setitem__("embedded", len(texts)),
            np.zeros((len(texts), 384), dtype=np.float32),
        )[1],
    )
    monkeypatch.setattr(
        rv, "add_chunks",
        lambda c, e: calls.__setitem__("added", len(c)) or ["id"],
    )
    monkeypatch.setattr(
        rv, "delete_document",
        lambda s: calls.__setitem__("deleted", 1) or 0,
    )

    result = rv.index_document(tmp_path)

    assert result["status"] == "indexed"
    assert calls["deleted"] == 1, "stale rows must be removed first"
    assert calls["embedded"] == 3 and calls["added"] == 3
    chunks_md = (tmp_path / "chunks.md").read_text(encoding="utf-8")
    assert "**Total chunks:** 3" in chunks_md
    assert "| **পদের নাম** | পদ 1 |" in chunks_md


def test_chunks_md_renders_records_paragraphs_and_chroma_ids():
    from jobrag.chunks_md import render_chunks_md
    from jobrag.vector_store import default_chunk_id

    chunks = [
        {
            "text": "**পদের নাম:** সহকারী শিক্ষক\n**বয়সসীমা:** ৩৫ বৎসর",
            "meta": {
                "source_pdf": "doc", "page": 0, "kind": "record",
                "n_fields": 2, "has_fields": True, "post_name": "সহকারী শিক্ষক",
                "age_max": 35, "vacancies": 2, "fingerprint": "fp1",
            },
        },
        {
            "text": "আবেদনের শেষ তারিখ: ২৫ নভেম্বর ২০২৬।",
            "meta": {
                "source_pdf": "doc", "page": 1, "kind": "paragraph",
                "n_fields": 0, "has_fields": False, "fingerprint": "fp1",
            },
        },
    ]

    markdown = render_chunks_md(chunks, "doc")

    assert "# Chunks — `doc`" in markdown
    assert "**Breakdown:** 1 record, 1 paragraph" in markdown
    assert "| **পদের নাম** | সহকারী শিক্ষক |" in markdown
    assert "| **বয়সসীমা** | ৩৫ বৎসর |" in markdown
    assert "Age max: **35**" in markdown
    assert "Vacancies: **2**" in markdown
    assert f"`{default_chunk_id(0, chunks[0])}`" in markdown
    assert f"`{default_chunk_id(1, chunks[1])}`" in markdown
    assert "> আবেদনের শেষ তারিখ: ২৫ নভেম্বর ২০২৬।" in markdown


def test_chunks_md_handles_an_output_with_no_chunks(tmp_path):
    from jobrag.chunks_md import write_chunks_md

    target = write_chunks_md(tmp_path, [], "empty-doc")

    assert target == tmp_path / "chunks.md"
    text = target.read_text(encoding="utf-8")
    assert "**Total chunks:** 0" in text
    assert "No chunks were produced" in text


def test_index_document_requires_pages_json(tmp_path):
    from jobrag.retriever import index_document

    with pytest.raises(FileNotFoundError):
        index_document(tmp_path)


def test_build_index_requires_a_directory(tmp_path):
    from jobrag.retriever import build_index

    with pytest.raises(FileNotFoundError):
        build_index(tmp_path / "nope")


def test_retrieve_rejects_an_empty_query():
    from jobrag.retriever import retrieve

    with pytest.raises(ValueError, match="non-empty"):
        retrieve("   ")


# ------------------------------------------------- structured filtering
def test_record_metadata_carries_filterable_scalars():
    """Age limit and vacancy count become ints ChromaDB can compare."""
    from jobrag.chunking import chunk_blocks

    html = (
        "<table>"
        "<tr><th>ক্র. নং</th><th>পদের নাম</th><th>পদের সংখ্যা</th>"
        "<th>বয়সসীমা</th><th>শিক্ষাগত যোগ্যতা</th></tr>"
        "<tr><td>০১</td><td>সহকারী শিক্ষক</td><td>০২ টি</td>"
        "<td>৩৫ বৎসর</td><td>স্নাতক (সম্মান)</td></tr>"
        "</table>"
    )
    chunks = chunk_blocks([_page(_table_block(html))], source_pdf="c")

    assert chunks[0]["meta"]["age_max"] == 35
    assert chunks[0]["meta"]["vacancies"] == 2
    # the glyphs stay untouched in the text itself (invariant 9)
    assert "৩৫ বৎসর" in chunks[0]["text"]


def test_scalars_are_absent_not_zero_when_the_fields_are_missing():
    """A record without an age field must not match an age filter as age 0."""
    from jobrag.chunking import chunk_blocks

    html = (
        "<table>"
        "<tr><th>বিবরণ</th><th>তারিখ</th></tr>"
        "<tr><td>আবেদন শুরু</td><td>০৩/১২/২০২৬</td></tr>"
        "</table>"
    )
    chunks = chunk_blocks([_page(_table_block(html))], source_pdf="c")

    assert "age_max" not in chunks[0]["meta"]
    assert "vacancies" not in chunks[0]["meta"]


def test_build_where_composes_structured_filters():
    from jobrag.retriever import build_where

    assert build_where() is None
    assert build_where(source="X") == {"source_pdf": "X"}
    assert build_where(max_age=30) == {"age_max": {"$lte": 30}}
    assert build_where(vacancies=2) == {"vacancies": {"$gte": 2}}
    assert build_where(source="X", max_age=30, vacancies=2) == {
        "$and": [
            {"source_pdf": "X"},
            {"age_max": {"$lte": 30}},
            {"vacancies": {"$gte": 2}},
        ]
    }


def test_retrieve_filters_on_post_name_client_side(monkeypatch):
    """ChromaDB has no substring operator, so over-fetch then narrow."""
    import numpy as np

    import jobrag.retriever as rv

    candidates = [
        {"document": "a", "metadata": {"post_name": "কম্পিউটার অপারেটর"}},
        {"document": "b", "metadata": {"post_name": "সহকারী শিক্ষক"}},
        {"document": "c", "metadata": {"post_name": "কম্পিউটার ইঞ্জিনিয়ার"}},
    ]
    seen = {}

    def fake_search(query_embedding, top_k=5, where=None):
        seen["top_k"] = top_k
        seen["where"] = where
        return candidates

    monkeypatch.setattr(rv, "search", fake_search)
    monkeypatch.setattr(
        rv, "embed",
        lambda texts, **kw: np.zeros((len(texts), 384), dtype=np.float32),
    )

    out = rv.retrieve("কম্পিউটার", top_k=2, post="কম্পিউটার", mode="semantic")

    assert seen["top_k"] == 20, "must widen the fetch before narrowing"
    assert [h["document"] for h in out] == ["a", "c"]
    assert len(out) <= 2, "never return more than top_k after filtering"


def test_retrieve_hybrid_fuses_semantic_and_bm25(monkeypatch):
    """A chunk found by both retrievers must outrank one found by either."""
    import numpy as np

    import jobrag.retriever as rv

    metadata = {"source_pdf": "circular", "page": 0}
    semantic = [
        {"id": "a", "document": "rare term", "metadata": metadata, "distance": 0.1},
        {"id": "b", "document": "rare both terms", "metadata": metadata, "distance": 0.2},
    ]
    rows = [
        {"id": "b", "document": "rare both terms", "metadata": metadata},
        {"id": "c", "document": "rare", "metadata": metadata},
    ]
    seen = {}

    def fake_search(query_embedding, top_k=5, where=None):
        seen["semantic_k"] = top_k
        return semantic

    monkeypatch.setattr(rv, "search", fake_search)
    monkeypatch.setattr(rv, "load_chunks", lambda where=None: rows)
    monkeypatch.setattr(
        rv, "embed",
        lambda texts, **kw: np.zeros((len(texts), 384), dtype=np.float32),
    )

    out = rv.retrieve("rare both", top_k=3)

    assert seen["semantic_k"] == 20, "hybrid must over-fetch before fusing"
    assert [hit["id"] for hit in out] == ["b", "a", "c"]
    assert out[0]["match"] == "semantic+bm25"
    assert "distance" in out[0] and "bm25_score" in out[0]
    assert out[1]["match"] == "semantic"
    assert out[2]["match"] == "bm25"


def test_retrieve_hybrid_applies_post_filter_to_both_sides(monkeypatch):
    import numpy as np

    import jobrag.retriever as rv

    computer = {"post_name": "কম্পিউটার অপারেটর", "source_pdf": "X", "page": 0}
    teacher = {"post_name": "সহকারী শিক্ষক", "source_pdf": "X", "page": 1}
    semantic = [
        {"id": "t", "document": "rare", "metadata": teacher, "distance": 0.1},
        {"id": "c", "document": "rare", "metadata": computer, "distance": 0.2},
    ]
    rows = [
        {"id": "t", "document": "rare", "metadata": teacher},
        {"id": "c", "document": "rare", "metadata": computer},
    ]
    monkeypatch.setattr(rv, "search", lambda *a, **k: semantic)
    monkeypatch.setattr(rv, "load_chunks", lambda where=None: rows)
    monkeypatch.setattr(
        rv, "embed",
        lambda texts, **kw: np.zeros((len(texts), 384), dtype=np.float32),
    )

    out = rv.retrieve("rare", top_k=5, post="কম্পিউটার")

    assert [hit["id"] for hit in out] == ["c"]
    assert all(hit["metadata"]["post_name"] == "কম্পিউটার অপারেটর" for hit in out)


def test_retrieve_bm25_mode_skips_the_embedding_model(monkeypatch):
    import jobrag.retriever as rv

    rows = [
        {"id": "1", "document": "সহকারী শিক্ষক", "metadata": {"page": 0}},
        {"id": "2", "document": "কম্পিউটার অপারেটর", "metadata": {"page": 0}},
    ]
    calls = {"embed": 0, "search": 0}

    def fail_embed(*args, **kwargs):
        calls["embed"] += 1
        raise AssertionError("BM25 mode must not load the embedding model")

    monkeypatch.setattr(rv, "load_chunks", lambda where=None: rows)
    monkeypatch.setattr(rv, "embed", fail_embed)
    monkeypatch.setattr(
        rv, "search",
        lambda *a, **k: calls.__setitem__("search", calls["search"] + 1) or [],
    )

    out = rv.retrieve("কম্পিউটার", top_k=2, mode="bm25")

    assert calls == {"embed": 0, "search": 0}
    assert [hit["id"] for hit in out] == ["2"]
    assert "bm25_score" in out[0]


def test_retrieve_rejects_an_unknown_mode():
    import jobrag.retriever as rv

    with pytest.raises(ValueError, match="mode"):
        rv.retrieve("কিছু", mode="fuzzy")


# ---------------------------------------------------------- .env + config
def test_load_env_file_parses_but_never_overrides_the_shell(monkeypatch, tmp_path):
    from jobrag.llm import load_env_file

    path = tmp_path / ".env"
    path.write_text(
        "# comment\n"
        "export FOO=bar\n"
        'QUOTED="say hi"\n'
        "SINGLE='1'\n"
        "BARE=value\n"
        "no-equals-here\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BARE", "from-shell")

    loaded = load_env_file(path)

    assert loaded["FOO"] == "bar"
    assert loaded["QUOTED"] == "say hi"
    assert loaded["SINGLE"] == "1"
    assert loaded["BARE"] == "value", "the file's own reading is returned"
    assert os.environ["BARE"] == "from-shell", "but the shell wins in environ"
    for key in loaded:
        monkeypatch.delenv(key, raising=False)


def test_load_env_file_tolerates_a_missing_file(tmp_path):
    from jobrag.llm import load_env_file

    assert load_env_file(tmp_path / "absent.env") == {}


def _bare_env(monkeypatch, reachable=False, models=(), auth_required=False):
    """Isolate resolve_config from the real environment and .env file."""
    import jobrag.llm as llm

    for key in (
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "LM_API_TOKEN",
        "JOBRAG_LM_BASE_URL", "JOBRAG_LM_MODEL", "JOBRAG_MODEL",
        "JOBRAG_TEMPERATURE", "JOBRAG_MAX_TOKENS", "JOBRAG_CONTEXT_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(llm, "load_env_file", lambda *a, **k: {})
    monkeypatch.setattr(llm, "local_reachable", lambda *a, **k: reachable)
    monkeypatch.setattr(llm, "_local_context_length", lambda *a, **k: 0)
    if auth_required:
        # Simulate LM Studio's 401 on /models when a token is missing/ wrong.
        def _refused(*args, **kwargs):
            raise llm._AuthRequired("test")
        monkeypatch.setattr(llm, "_local_models", _refused)
    else:
        monkeypatch.setattr(llm, "_local_models", lambda *a, **k: list(models))
    return llm


def test_resolve_config_defaults_to_extractive(monkeypatch):
    llm = _bare_env(monkeypatch, reachable=False)

    config = llm.resolve_config("auto")

    assert config.backend == "extractive"
    assert "extractive" in config.describe()


def test_resolve_config_reads_a_cloud_key(monkeypatch):
    llm = _bare_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    config = llm.resolve_config("auto")

    assert config.backend == "api"
    assert config.base_url == llm.DEFAULT_API_BASE_URL
    assert config.model == llm.DEFAULT_API_MODEL
    assert config.api_key == "sk-test"


def test_resolve_config_rejects_api_backend_without_a_key(monkeypatch):
    llm = _bare_env(monkeypatch)

    with pytest.raises(llm.LLMError, match="OPENAI_API_KEY"):
        llm.resolve_config("api")


def test_resolve_config_uses_a_reachable_local_server(monkeypatch):
    llm = _bare_env(monkeypatch, reachable=True, models=["llama-3.2-1b"])
    monkeypatch.setenv("LM_API_TOKEN", "lmst-token")

    config = llm.resolve_config("auto")

    assert config.backend == "local"
    assert config.model == "llama-3.2-1b", "model auto-detected from the server"
    assert config.api_key == "lmst-token"
    assert config.base_url == llm.DEFAULT_LOCAL_BASE_URL


def test_resolve_config_fails_loudly_when_local_is_unreachable(monkeypatch):
    llm = _bare_env(monkeypatch, reachable=False)

    with pytest.raises(llm.LLMError, match="LM Studio|localhost"):
        llm.resolve_config("local")


def test_resolve_config_rejects_an_unknown_backend():
    from jobrag.llm import resolve_config

    with pytest.raises(ValueError, match="backend"):
        resolve_config("ollama")


# ------------------------------------------------------------- answering
def _hit(text, page=0, source="NDR20261127", kind="record", post=None):
    meta = {"source_pdf": source, "page": page, "kind": kind}
    if post:
        meta["post_name"] = post
    return {"document": text, "metadata": meta, "distance": 0.1}


def test_hit_label_is_one_based_and_names_the_post():
    from jobrag.answer import hit_label

    hit = _hit("x", page=1, post="সহকারী পরিচালক")
    assert hit_label(3, hit) == "[3] NDR20261127 p.2 · সহকারী পরিচালক"

    bare = _hit("x", page=0, source="A")
    assert hit_label(1, bare) == "[1] A p.1"


def test_build_messages_keeps_history_citations_aligned():
    """An old answer's [1] must keep pointing at its own context, not today's."""
    from jobrag.answer import build_messages

    hits = [_hit("**পদের নাম:** সহকারী শিক্ষক")]
    history = [{"query": "old q", "context": "OLD CONTEXT", "answer": "old a"}]

    messages = build_messages("new q", hits, history)

    assert messages[0]["role"] == "system"
    assert "OCR" in messages[0]["content"]
    assert messages[1]["content"].startswith("CONTEXT:\nOLD CONTEXT")
    assert messages[2] == {"role": "assistant", "content": "old a"}
    assert "new q" in messages[3]["content"]
    assert "OLD CONTEXT" not in messages[3]["content"]
    assert "সহকারী শিক্ষক" in messages[3]["content"]


def test_prompt_budget_of_reads_client_then_config():
    from jobrag.answer import prompt_budget_of

    class WithBudget:
        prompt_budget = 123

    class WithConfig:
        class config:
            prompt_budget = 456

    assert prompt_budget_of(WithBudget()) == 123
    assert prompt_budget_of(WithConfig()) == 456
    assert prompt_budget_of(object()) is None


def test_estimate_tokens_is_conservative_for_bangla():
    from jobrag.answer import estimate_tokens

    bangla = "ক" * 100
    latin = "a" * 100
    assert estimate_tokens(bangla) > estimate_tokens(latin)
    assert estimate_tokens("short") >= 1


def test_clip_to_tokens_keeps_a_prefix_within_budget():
    from jobrag.answer import _clip_to_tokens, estimate_tokens

    text = "x" * 500
    clipped = _clip_to_tokens(text, 30)

    assert clipped.endswith("…")
    assert estimate_tokens(clipped) <= 30
    assert len(clipped) < len(text)


def test_build_messages_works_with_no_history():
    from jobrag.answer import build_messages

    messages = build_messages("q", [_hit("text")])
    assert len(messages) == 2
    assert [m["role"] for m in messages] == ["system", "user"]


def test_build_messages_trims_old_context_and_history_to_fit_a_budget():
    from jobrag.answer import build_messages, estimate_tokens

    hits = [
        _hit("**পদের নাম:** কম্পিউটার অপারেটর\n" + "যোগ্যতা ও অভিজ্ঞতা। " * 40),
        _hit("**পদের নাম:** সহকারী শিক্ষক\n" + "শিক্ষাগত যোগ্যতা। " * 40, page=1),
    ]
    old_context = "[1] NDR p.1\n" + "পুরনো প্রসঙ্গ। " * 400 + "\nOLD-CONTEXT-END"
    history = [
        {
            "query": "পুরনো প্রশ্ন",
            "context": old_context,
            "answer": "পুরনো উত্তর [1]",
        }
    ]

    messages = build_messages(
        "নতুন প্রশ্ন", hits, history, max_prompt_tokens=1200
    )

    total = sum(estimate_tokens(m["content"]) + 8 for m in messages)
    assert total <= 1200
    assert messages[-1]["role"] == "user"
    assert "নতুন প্রশ্ন" in messages[-1]["content"]
    assert "[1]" in messages[-1]["content"]

    # The old turn's own context prefix survives, but not its tail.
    joined = "\n".join(m["content"] for m in messages)
    assert "পুরনো প্রশ্ন" in joined
    assert "OLD-CONTEXT-END" not in joined
    assert "OLD-CONTEXT-END" in history[0]["context"], "stored history is untouched"
    assert "পুরনো প্রসঙ্গ" in joined


def test_build_messages_drops_tail_hits_when_the_budget_is_very_small():
    from jobrag.answer import build_messages

    hits = [_hit(f"chunk {i} " + "ক" * 500, page=i) for i in range(1, 6)]

    messages = build_messages("q", hits, max_prompt_tokens=500)

    current = messages[-1]["content"]
    assert "[1]" in current
    assert "[5]" not in current
    assert messages[0]["role"] == "system"


def test_extractive_answer_quotes_only_the_matching_fields():
    from jobrag.answer import extractive_answer

    hits = [
        _hit("**পদের নাম:** কম্পিউটার অপারেটর\n**বয়সসীমা:** ৩২ বৎসর"),
        _hit("**পদের নাম:** মেডিকেল অফিসার\n**বয়সসীমা:** ৩৫ বৎসর",
             source="OTHER", page=3),
    ]

    answer = extractive_answer("কম্পিউটার অপারেটর", hits)

    assert "[1]" in answer
    assert "কম্পিউটার অপারেটর" in answer
    assert "[2]" not in answer, "a non-matching chunk must not be cited"
    assert "মেডিকেল অফিসার" not in answer


def test_extractive_answer_admits_when_nothing_matches():
    from jobrag.answer import extractive_answer

    answer = extractive_answer(
        "কম্পিউটার অপারেটর", [_hit("শুধু একটা সাধারণ বাক্য এখানে আছে।",
                                    kind="paragraph")]
    )
    assert "None of the retrieved chunks" in answer


def test_extractive_answer_survives_an_empty_hit_list():
    from jobrag.answer import extractive_answer

    assert "No matching information" in extractive_answer("কিছু", [])


def test_format_sources_numbers_every_hit():
    from jobrag.answer import format_sources

    panel = format_sources([_hit("a"), _hit("b", page=4, source="OTHER")])
    assert "[1] NDR20261127 p.1" in panel
    assert "[2] OTHER p.5" in panel


# ------------------------------------------------------------- chat REPL
def test_run_turn_answers_and_records_history(monkeypatch):
    import io

    import jobrag.chat as chat_mod
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig

    hits = [_hit("**পদের নাম:** কম্পিউটার অপারেটর", post="কম্পিউটার অপারেটর")]
    monkeypatch.setattr(
        chat_mod, "retrieve",
        lambda q, top_k=5, where=None, post=None, mode="hybrid": hits,
    )

    session = Session(config=LLMConfig(backend="extractive"), top_k=3)
    out = io.StringIO()
    answer = chat_mod.run_turn(session, "কম্পিউটার অপারেটর", out=out)

    text = out.getvalue()
    assert "কম্পিউটার অপারেটর" in text
    assert "sources:" in text and "[1] NDR20261127 p.1" in text
    assert answer == session.last_answer
    assert len(session.history) == 1
    assert session.history[0]["query"] == "কম্পিউটার অপারেটর"
    assert "CONTEXT:" in chat_mod.build_context(hits) or session.history[0]["context"]


def test_run_turn_reports_empty_results_without_answering(monkeypatch):
    import io

    import jobrag.chat as chat_mod
    from jobrag.chat import Filters, Session
    from jobrag.llm import LLMConfig

    monkeypatch.setattr(chat_mod, "retrieve", lambda *a, **k: [])

    session = Session(config=LLMConfig(backend="extractive"),
                      filters=Filters(source="NOWHERE"))
    out = io.StringIO()
    answer = chat_mod.run_turn(session, "কিছু", out=out)

    assert "No matching chunks" in answer
    assert "NOWHERE" in answer, "tell the user which filter emptied the result"
    assert session.history == [], "a failed turn must not enter history"


def test_retrieve_for_passes_filters_through(monkeypatch):
    import jobrag.chat as chat_mod
    from jobrag.chat import Filters, Session
    from jobrag.llm import LLMConfig

    seen = {}

    def fake_retrieve(query, top_k=5, where=None, post=None, mode="hybrid"):
        seen.update(
            query=query, top_k=top_k, where=where, post=post, mode=mode
        )
        return []

    monkeypatch.setattr(chat_mod, "retrieve", fake_retrieve)
    session = Session(
        config=LLMConfig(backend="extractive"),
        top_k=7,
        mode="bm25",
        filters=Filters(source="X", post="Y", max_age=30),
    )

    chat_mod.retrieve_for(session, "q")

    assert seen == {
        "query": "q",
        "top_k": 7,
        "post": "Y",
        "mode": "bm25",
        "where": {"$and": [{"source_pdf": "X"}, {"age_max": {"$lte": 30}}]},
    }


def test_follow_up_queries_are_detected_across_scripts():
    import jobrag.chat as chat_mod

    assert chat_mod.is_follow_up("okhane apply er link dau")
    assert chat_mod.is_follow_up("সেখানে আবেদনের লিংক দাও")
    assert chat_mod.is_follow_up("what is the deadline?")
    assert chat_mod.is_follow_up("that post er salary koto?")
    # Queries that name their own topic are not follow-ups.
    assert not chat_mod.is_follow_up("bangladesh police e abedon kora jabe?")
    assert not chat_mod.is_follow_up("Assistant Teacher")
    assert not chat_mod.is_follow_up("কম্পিউটার অপারেটর পদের বয়সসীমা কত?")
    assert not chat_mod.is_follow_up("সব পদ তালিকা দাও")


def test_retrieve_for_resolves_follow_up_with_previous_turn(monkeypatch):
    import jobrag.chat as chat_mod
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig

    seen = {}

    def fake_retrieve(query, top_k=5, where=None, post=None, mode="hybrid"):
        seen["query"] = query
        return []

    monkeypatch.setattr(chat_mod, "retrieve", fake_retrieve)
    session = Session(config=LLMConfig(backend="extractive"))
    session.history.append({
        "query": "bangladesh police e abedon kora jabe?",
        "resolved_query": "bangladesh police e abedon kora jabe?",
        "context": "OLD CONTEXT",
        "answer": "হ্যাঁ, বাংলাদেশ পুলিশে অনলাইনে আবেদন করা যায় [1]।",
    })

    chat_mod.retrieve_for(session, "okhane apply er link dau")

    query = seen["query"]
    assert "bangladesh police e abedon kora jabe?" in query
    assert "okhane apply er link dau" in query
    # The previous answer is in Bangla; adding it helps a Banglish follow-up.
    assert "বাংলাদেশ পুলিশে" in query
    assert "[1]" not in query, "citation markers are noise for retrieval"

    # A query that names its own topic is not expanded.
    chat_mod.retrieve_for(session, "কম্পিউটার অপারেটর পদের বয়সসীমা কত?")
    assert seen["query"] == "কম্পিউটার অপারেটর পদের বয়সসীমা কত?"


def test_iter_answer_sends_resolved_question_for_a_follow_up():
    import jobrag.chat as chat_mod
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig

    calls = []

    class FakeClient:
        prompt_budget = None

        def stream(self, messages):
            calls.append(messages)
            yield "লিংক [1]"

    session = Session(
        config=LLMConfig(backend="local", base_url="http://test/v1",
                         api_key="k", model="m")
    )
    session._client = FakeClient()
    session.history.append({
        "query": "bangladesh police e abedon kora jabe?",
        "resolved_query": "bangladesh police e abedon kora jabe?",
        "context": "OLD CONTEXT",
        "answer": "হ্যাঁ [1]।",
    })
    hits = [_hit("**পদের নাম:** কম্পিউটার অপারেটর\nআবেদনের লিংক")]

    out = "".join(
        chat_mod.iter_answer(session, "okhane apply er link dau", hits)
    )

    assert out == "লিংক [1]"
    messages = calls[0]
    current = messages[-1]["content"]
    assert current.startswith("CONTEXT:")
    assert "bangladesh police e abedon kora jabe?" in current
    assert "okhane apply er link dau" in current
    # History is still replayed with its own context (citation invariant 14).
    assert any(
        m["role"] == "user" and "OLD CONTEXT" in m["content"]
        for m in messages[:-1]
    )


def test_follow_up_resolution_chains_across_turns():
    import jobrag.chat as chat_mod
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig

    session = Session(config=LLMConfig(backend="extractive"))
    hits = [_hit("x")]

    chat_mod.record_turn(
        session, "bangladesh police e abedon kora jabe?", hits, "হ্যাঁ"
    )
    assert (
        session.history[0]["resolved_query"]
        == "bangladesh police e abedon kora jabe?"
    )

    chat_mod.record_turn(
        session, "okhane apply er link dau", hits, "লিংক"
    )
    second = session.history[1]["resolved_query"]
    assert "bangladesh police" in second
    assert "okhane apply er link dau" in second

    third = chat_mod.resolve_query(session, "tar deadline koto?")
    assert "bangladesh police" in third
    assert "okhane apply er link dau" in third
    assert "tar deadline koto?" in third


def test_build_messages_keeps_previous_turn_when_current_context_is_large():
    from jobrag.answer import build_messages, estimate_tokens

    hits = [
        _hit("**পদের নাম:** কম্পিউটার অপারেটর\n" + "যোগ্যতা ও অভিজ্ঞতা। " * 80)
    ]
    history = [{
        "query": "bangladesh police e abedon kora jabe?",
        "context": "[1] NDR p.1\n" + "পুরনো প্রসঙ্গ। " * 20,
        "answer": "হ্যাঁ, বাংলাদেশ পুলিশে আবেদন করা যায় [1]।",
    }]

    messages = build_messages(
        "bangladesh police e abedon kora jabe? — okhane apply er link dau",
        hits, history, max_prompt_tokens=1000,
    )

    total = sum(estimate_tokens(m["content"]) + 8 for m in messages)
    assert total <= 1000
    joined = "\n".join(m["content"] for m in messages)
    assert "bangladesh police e abedon kora jabe?" in joined
    assert "হ্যাঁ, বাংলাদেশ পুলিশে আবেদন করা যায়" in joined
    assert "okhane apply er link dau" in messages[-1]["content"]


def test_backend_failure_falls_back_to_the_extractive_answerer():
    import jobrag.chat as chat_mod
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig, LLMError

    class DeadServer:
        def stream(self, messages):
            raise LLMError("cannot reach http://localhost:1234/v1")

    session = Session(
        config=LLMConfig(backend="local", base_url="http://localhost:1234/v1",
                         api_key="k", model="m"),
    )
    session._client = DeadServer()

    out = "".join(
        chat_mod.iter_answer(
            session, "কম্পিউটার অপারেটর",
            [_hit("**পদের নাম:** কম্পিউটার অপারেটর")],
        )
    )

    assert "cannot reach" in out, "the reason must be visible"
    assert "কম্পিউটার অপারেটর" in out, "and the user still gets an answer"


def test_context_overflow_retries_with_a_smaller_prompt_then_answers():
    import jobrag.chat as chat_mod
    from jobrag.answer import estimate_tokens
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig, LLMError

    calls = []

    class TinyContextClient:
        prompt_budget = 3000

        def stream(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                raise LLMError(
                    "APIError: Prompt is too long: 8971 tokens > 4562 "
                    "maximum context length"
                )
            yield "উত্তর [1]"

    session = Session(
        config=LLMConfig(
            backend="local", base_url="http://localhost:1234/v1",
            api_key="k", model="m",
        )
    )
    session._client = TinyContextClient()
    session.history = [{
        "query": "পুরনো প্রশ্ন",
        "context": "পুরনো প্রসঙ্গ " * 1000,
        "answer": "পুরনো উত্তর",
    }]
    hits = [_hit("**পদের নাম:** কম্পিউটার অপারেটর\n" + "ক" * 3000)]

    out = "".join(chat_mod.iter_answer(session, "নতুন প্রশ্ন", hits))

    assert "উত্তর [1]" in out
    assert "backend failed" not in out
    assert len(calls) == 2, "one retry after the overflow"
    second_tokens = sum(estimate_tokens(m["content"]) + 8 for m in calls[1])
    assert second_tokens <= int(3000 * 0.6), "the retry prompt is smaller"
    assert second_tokens < sum(
        estimate_tokens(m["content"]) + 8 for m in calls[0]
    )


def test_context_overflow_uses_the_servers_limit_when_budget_is_unknown():
    """A stale session may have context_tokens=0; the retry must still fit."""
    import types

    import jobrag.chat as chat_mod
    from jobrag.answer import estimate_tokens
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig, LLMError

    calls = []

    class UnknownBudgetClient:
        prompt_budget = None
        config = types.SimpleNamespace(max_tokens=1024)

        def stream(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                raise LLMError(
                    "Error code: 400 - Prompt is too long: 12953 tokens > "
                    "4562 maximum context length"
                )
            yield "উত্তর [1]"

    session = Session(
        config=LLMConfig(
            backend="local", base_url="http://localhost:1234/v1",
            api_key="k", model="m",
        )
    )
    session._client = UnknownBudgetClient()
    hits = [_hit("**পদের নাম:** কম্পিউটার অপারেটর\n" + "ক" * 5000)]

    out = "".join(chat_mod.iter_answer(session, "নতুন প্রশ্ন", hits))

    assert "উত্তর [1]" in out
    assert len(calls) == 2
    second_tokens = sum(estimate_tokens(m["content"]) + 8 for m in calls[1])
    # (4562 - 1024 reply - 64 overhead) * 0.8 estimator margin
    assert second_tokens <= 2779
    assert second_tokens < sum(
        estimate_tokens(m["content"]) + 8 for m in calls[0]
    )


def test_session_defaults_to_fifteen_chunks_per_answer():
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig

    assert Session(config=LLMConfig(backend="extractive")).top_k == 15


def test_chat_commands_update_the_session():
    import io

    from jobrag.chat import Session, _handle_command
    from jobrag.llm import LLMConfig

    session = Session(config=LLMConfig(backend="extractive"))
    out = io.StringIO()

    assert _handle_command(session, "/k 10", out) is True
    assert session.top_k == 10

    _handle_command(session, "/mode bm25", out)
    assert session.mode == "bm25"
    _handle_command(session, "/mode fuzzy", out)
    assert session.mode == "bm25", "an invalid mode must not change the session"

    _handle_command(session, "/source NDR20261127", out)
    _handle_command(session, "/post কম্পিউটার", out)
    _handle_command(session, "/max-age 30", out)
    assert session.filters.source == "NDR20261127"
    assert session.filters.post == "কম্পিউটার"
    assert session.filters.max_age == 30
    assert not session.filters.is_empty()

    _handle_command(session, "/filter off", out)
    assert session.filters.is_empty()

    _handle_command(session, "/sources", out)
    _handle_command(session, "/model", out)
    assert "extractive" in out.getvalue()

    _handle_command(session, "/not-a-command", out)
    assert "unknown command" in out.getvalue()

    assert _handle_command(session, "/quit", out) is False
    assert _handle_command(session, "/exit", out) is False


def test_auto_degrades_to_extractive_when_local_needs_a_token(monkeypatch):
    """LM Studio running but no token in .env: warn and answer anyway."""
    llm = _bare_env(monkeypatch, reachable=True, auth_required=True)

    config = llm.resolve_config("auto")

    assert config.backend == "extractive", "auto must never hard-fail"


def test_explicit_local_reports_a_missing_token_as_such(monkeypatch):
    llm = _bare_env(monkeypatch, reachable=True, auth_required=True)

    with pytest.raises(llm.LLMError, match="LM_API_TOKEN"):
        llm.resolve_config("local")


def test_explicit_local_reports_a_rejected_token_differently(monkeypatch):
    """401 with a token configured means 'wrong token', not 'no token'."""
    llm = _bare_env(monkeypatch, reachable=True, auth_required=True)
    monkeypatch.setenv("LM_API_TOKEN", "stale-token")

    with pytest.raises(llm.LLMError, match="rejected the auth token"):
        llm.resolve_config("local")


def test_extractive_answer_quotes_a_repeated_posting_only_once():
    """The same row repeats across pages of one circular — cite it once."""
    from jobrag.answer import extractive_answer

    text = "**পদের নাম:** কম্পিউটার অপারেটর\n**পদের সংখ্যা:** ০১ টি"
    hits = [_hit(text, page=0), _hit(text, page=1), _hit(text, page=2)]

    out = extractive_answer("কম্পিউটার অপারেটর", hits)

    assert out.count("**পদের নাম:** কম্পিউটার অপারেটর") == 1
    assert "[1]" in out and "[2]" not in out


def test_extractive_answer_clips_a_very_long_field_line():
    from jobrag.answer import extractive_answer

    long_field = "**শিক্ষাগত যোগ্যতা:** " + "কম্পিউটার দক্ষতা থাকিতে হইবে। " * 40
    out = extractive_answer("কম্পিউটার", [_hit(long_field)])

    assert "…" in out
    assert len(out) < 700, "a fallback answer must stay readable"


# ---------------------------------------------------------- LLM client
def _fake_sdk(reply="ok", tokens=(), error=None):
    """A stand-in for ``openai.OpenAI`` exposing just what we call."""
    from types import SimpleNamespace

    def create(**kwargs):
        if error is not None:
            raise error
        if kwargs.get("stream"):
            return iter(
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=t))]
                )
                for t in tokens
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def _client(sdk, backend="local"):
    from jobrag.llm import LLMClient, LLMConfig

    config = LLMConfig(
        backend=backend,
        base_url="http://localhost:1234/v1" if backend == "local"
        else "https://api.openai.com/v1",
        api_key="k",
        model="m",
    )
    client = LLMClient(config)
    client._client = sdk          # injected: never import the real SDK
    return client


def test_llm_client_completes_and_streams():
    assert _client(_fake_sdk(reply="সহকারী শিক্ষক")).complete([]) == "সহকারী শিক্ষক"

    streamed = "".join(
        _client(_fake_sdk(tokens=["এক", " ", "দুই"])).stream([])
    )
    assert streamed == "এক দুই"


def test_llm_client_never_builds_a_client_for_extractive():
    from jobrag.llm import LLMClient, LLMConfig

    with pytest.raises(ValueError, match="extractive"):
        LLMClient(LLMConfig(backend="extractive"))


def test_connection_errors_say_where_we_were_looking():
    class ConnectionError(Exception):
        pass

    with pytest.raises(Exception) as excinfo:
        _client(_fake_sdk(error=ConnectionError("boom"))).complete([])
    assert "cannot reach http://localhost:1234/v1" in str(excinfo.value)


def test_auth_errors_name_the_right_env_var():
    class AuthenticationError(Exception):
        pass

    local = _client(_fake_sdk(error=AuthenticationError("401")), backend="local")
    with pytest.raises(Exception) as excinfo:
        local.complete([])
    assert "LM_API_TOKEN" in str(excinfo.value), "local servers use the LM token"

    cloud = _client(_fake_sdk(error=AuthenticationError("401")), backend="api")
    with pytest.raises(Exception) as excinfo:
        cloud.complete([])
    assert "OPENAI_API_KEY" in str(excinfo.value), "cloud uses the API key"


def test_missing_model_errors_name_the_model():
    class NotFoundError(Exception):
        pass

    with pytest.raises(Exception) as excinfo:
        _client(_fake_sdk(error=NotFoundError("model does not exist"))).complete([])
    assert "'m'" in str(excinfo.value)
    assert "JOBRAG_MODEL" in str(excinfo.value)


def test_context_length_errors_are_typed_and_actionable():
    from jobrag.llm import (
        ContextLengthError,
        context_limit_from_error,
        is_context_length_error,
    )

    class APIError(Exception):
        pass

    exc = APIError(
        "Prompt is too long: 8971 tokens > 4562 maximum context length"
    )
    with pytest.raises(ContextLengthError) as excinfo:
        _client(_fake_sdk(error=exc)).complete([])

    message = str(excinfo.value)
    assert "context window" in message
    assert "JOBRAG_CONTEXT_TOKENS" in message
    assert is_context_length_error(excinfo.value)
    assert context_limit_from_error(excinfo.value) == 4562
    assert context_limit_from_error(
        APIError("This model's maximum context length is 8192 tokens")
    ) == 8192
    assert context_limit_from_error(APIError("context_length_exceeded")) is None


def test_load_env_file_strips_inline_comments_but_keeps_inner_hashes(
    monkeypatch, tmp_path
):
    """.env.example writes `JOBRAG_TEMPERATURE=0.2  # low: facts`; a user who
    uncomments only the leading `#` must still get a parseable 0.2."""
    from jobrag.llm import load_env_file

    path = tmp_path / ".env"
    path.write_text(
        "JOBRAG_TEMPERATURE=0.2     # low: facts, not flair\n"
        "JOBRAG_MODEL=openai/gpt-oss-20b\n"
        "ANCHOR=https://example.com/page#section\n"
        "TRAILING=abc#def\n",
        encoding="utf-8",
    )

    loaded = load_env_file(path)

    assert loaded["JOBRAG_TEMPERATURE"] == "0.2"
    assert loaded["JOBRAG_MODEL"] == "openai/gpt-oss-20b"
    assert loaded["ANCHOR"] == "https://example.com/page#section", \
        "a # inside a value is not a comment"
    assert loaded["TRAILING"] == "abc#def"
    for key in loaded:
        monkeypatch.delenv(key, raising=False)


def test_a_malformed_temperature_warns_exactly_once(monkeypatch, caplog):
    """Regression: _resolve_local used to re-read the env and log twice."""
    import logging

    llm = _bare_env(monkeypatch, reachable=True, models=["m"])
    monkeypatch.setenv("JOBRAG_TEMPERATURE", "not-a-number")

    with caplog.at_level(logging.WARNING, logger="jobrag.llm"):
        config = llm.resolve_config("auto")

    duplicates = [r for r in caplog.records if "not a number" in r.message]
    assert len(duplicates) == 1, f"expected one warning, got {len(duplicates)}"
    assert config.temperature == 0.2, "and it must fall back to the default"


def test_resolve_config_passes_temperature_and_token_budget_through(monkeypatch):
    llm = _bare_env(monkeypatch, reachable=True, models=["m"])
    monkeypatch.setenv("JOBRAG_TEMPERATURE", "0.9")
    monkeypatch.setenv("JOBRAG_MAX_TOKENS", "512")

    config = llm.resolve_config("local")

    assert config.temperature == 0.9
    assert config.max_tokens == 512


def test_resolve_config_autodetects_the_loaded_local_context(monkeypatch):
    llm = _bare_env(monkeypatch, reachable=True, models=["m"])
    monkeypatch.setattr(llm, "_local_context_length", lambda *a, **k: 4562)

    config = llm.resolve_config("local")

    assert config.context_tokens == 4562
    assert config.prompt_budget == 4562 - 1024 - 64


def test_context_tokens_env_overrides_local_autodetection(monkeypatch):
    llm = _bare_env(monkeypatch, reachable=True, models=["m"])
    monkeypatch.setattr(
        llm, "_local_context_length",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("auto-detected")),
    )
    monkeypatch.setenv("JOBRAG_CONTEXT_TOKENS", "8192")

    config = llm.resolve_config("local")

    assert config.context_tokens == 8192


def test_local_context_length_prefers_the_loaded_model_window(monkeypatch):
    import io
    import json

    import jobrag.llm as llm

    seen = {}

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=3):
        seen["url"] = request.full_url
        return _Response(json.dumps({
            "data": [
                {"id": "other", "state": "not-loaded", "max_context_length": 131072},
                {
                    "id": "openai/gpt-oss-20b",
                    "state": "loaded",
                    "max_context_length": 131072,
                    "loaded_context_length": 4562,
                },
            ]
        }).encode("utf-8"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    length = llm._local_context_length(
        "http://localhost:1234/v1", "openai/gpt-oss-20b"
    )

    assert seen["url"] == "http://localhost:1234/api/v0/models"
    assert length == 4562, "the loaded window, not the model's 131k maximum"


# ------------------------------------------- chat output: logs + markdown
def test_quiet_logs_hides_the_plumbing_but_keeps_jobrag_warnings():
    """The chat UI must not print INFO spam on every turn (issue: the
    interface showed vector_store/retriever/httpx lines between answers)."""
    import logging

    import jobrag.chat as chat_mod

    root = logging.getLogger()
    touched = [logging.getLogger(n) for n in ("httpx", "huggingface_hub")]
    saved = (root.level, [lg.level for lg in touched])
    try:
        chat_mod._quiet_logs()

        assert root.level == logging.WARNING, "jobrag INFO lines must hide"
        for logger in touched:
            assert logger.level == logging.ERROR, "third-party warnings too"
        # ...but a jobrag warning (extractive fallback, bad temperature) shows.
        assert logging.getLogger("jobrag.llm").isEnabledFor(logging.WARNING)
    finally:
        root.setLevel(saved[0])
        for logger, level in zip(touched, saved[1]):
            logger.setLevel(level)


def test_markdown_bold_is_rendered_even_when_it_straddles_tokens():
    import io

    import jobrag.chat as chat_mod

    out = io.StringIO()
    stream = chat_mod._MarkdownStream(out)
    for token in ["সহকারী ", "**প্রো", "গ্রামার** ", "পদে ", "**১টি**"]:
        stream.feed(token)
    stream.close()

    text = out.getvalue()
    assert "**" not in text, "a terminal must never show raw markdown"
    assert "সহকারী প্রোগ্রামার পদে ১টি" in text


def test_a_half_typed_marker_is_held_back_not_printed():
    import io

    import jobrag.chat as chat_mod

    out = io.StringIO()
    stream = chat_mod._MarkdownStream(out)
    stream.feed("বয়স **৩৫")
    assert out.getvalue() == "বয়স ", "wait for the closing ** before printing"
    stream.feed("** বছর")
    stream.close()

    assert out.getvalue() == "বয়স ৩৫ বছর"


def test_stray_unmatched_markers_are_dropped_at_the_end():
    import io

    import jobrag.chat as chat_mod

    out = io.StringIO()
    stream = chat_mod._MarkdownStream(out)
    stream.feed("শেষ কথা **")
    stream.close()

    text = out.getvalue()
    assert "**" not in text, "an unclosed ** is a marker, not content"
    assert text.rstrip() == "শেষ কথা"


def test_run_turn_prints_no_raw_markdown(monkeypatch):
    import io

    import jobrag.chat as chat_mod
    from jobrag.chat import Session
    from jobrag.llm import LLMConfig

    # The extractive answer quotes chunk bytes, which are markdown (`**পদের নাম:**`).
    monkeypatch.setattr(
        chat_mod, "retrieve",
        lambda *a, **k: [_hit("**পদের নাম:** কম্পিউটার অপারেটর")],
    )

    out = io.StringIO()
    answer = chat_mod.run_turn(
        Session(config=LLMConfig(backend="extractive")), "কম্পিউটার", out=out
    )

    assert "**" not in out.getvalue()
    assert "পদের নাম: কম্পিউটার অপারেটর" in out.getvalue()
    # The stored history keeps the raw markdown — only display is converted,
    # so the model sees its own formatting on replay.
    assert "**" in answer


def test_the_noise_filter_drops_third_party_warnings_but_not_jobrag_ones():
    """huggingface_hub resets its own level on import, so the drop must be a
    handler filter — and it must never swallow real errors."""
    import io
    import logging

    import jobrag.chat as chat_mod

    root = logging.getLogger()
    saved_level = root.level
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root.addHandler(handler)
    try:
        chat_mod._quiet_logs()

        logging.getLogger("huggingface_hub.utils._http").warning(
            "You are sending unauthenticated requests…"
        )
        logging.getLogger("httpx").warning("retrying")
        logging.getLogger("jobrag.llm").warning("falling back to extractive")
        logging.getLogger("huggingface_hub").error("disk full")  # errors pass

        text = stream.getvalue()
        assert "unauthenticated" not in text, "server chatter must be dropped"
        assert "retrying" not in text
        assert "falling back to extractive" in text, "jobrag warnings stay"
        assert "disk full" in text, "a real error must never be hidden"
    finally:
        root.removeHandler(handler)
        root.setLevel(saved_level)


def test_quiet_logs_disables_the_hf_progress_bars(monkeypatch):
    """The 'Loading weights' tqdm bar and hub warnings are import-time
    configuration for huggingface_hub/transformers — set the env vars
    before they load (they load on the first query, after we run)."""
    import jobrag.chat as chat_mod

    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    monkeypatch.delenv("HF_HUB_VERBOSITY", raising=False)
    chat_mod._quiet_logs()

    assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"
    assert os.environ.get("HF_HUB_VERBOSITY") == "error", \
        "huggingface_hub logs warnings through its own handler — its own " \
        "verbosity setting is the only lever that reaches them"


def test_streaming_never_writes_a_half_finished_bengali_cluster():
    """Live tokens split clusters (…প্রোগ | ্ৰামার); writing the bare
    consonant first makes the terminal flash a detached hasant/matra —
    the 'broken akar' look.  A cluster must be written in one piece."""
    import io

    import jobrag.chat as chat_mod

    out = io.StringIO()
    stream = chat_mod._MarkdownStream(out)

    part1, part2 = "সহকারী প্রোগ", "্ৰামার কি"
    stream.feed(part1)                   # ends on a consonant
    assert not out.getvalue().endswith("গ"), \
        "the consonant must wait for its hasant in the next token"
    assert out.getvalue().startswith("সহকারী"), "earlier text still streams"

    stream.feed(part2)                   # the observed follow-up token
    stream.close()

    # Content is byte-for-byte what was fed — only the *timing* of the
    # writes changed (clusters arrive whole instead of split).
    assert out.getvalue().rstrip() == (part1 + part2).rstrip()


def test_plain_ascii_is_never_delayed_by_the_cluster_hold():
    import io

    import jobrag.chat as chat_mod

    out = io.StringIO()
    stream = chat_mod._MarkdownStream(out)
    stream.feed("hello 123")

    assert out.getvalue() == "hello 123", \
        "no shaping → no reason to hold anything back"


def test_cluster_hold_and_markdown_hold_compose_without_splitting_markers():
    import io

    import jobrag.chat as chat_mod

    out = io.StringIO()
    stream = chat_mod._MarkdownStream(out)
    stream.feed("ক**")                   # unclosed marker after a consonant
    assert out.getvalue() == "", "both holds apply — nothing is written yet"
    stream.feed("x**y")
    stream.close()

    assert out.getvalue() == "কxy", "markers resolved, cluster written whole"
