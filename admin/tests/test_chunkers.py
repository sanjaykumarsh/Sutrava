import re

import pytest

from app import chunkers
from app.chunkers import chunk_text, estimate_tokens, validate_params

LOREM = ("Retrieval systems split documents into chunks. Each chunk is embedded and indexed. "
         "Queries are matched against those chunks. Good chunking keeps related ideas together. "
         "Bad chunking separates questions from their answers. ") * 30

HANDBOOK = """# Employee Handbook

Welcome to the company. This handbook explains our policies.

## Leave

### Annual leave

Employees get 25 days of paid time off per year. Unused days roll over up to five days.

### Sick leave

Sick leave is unlimited but requires a note after three days.

## Pay

| Level | Min | Max |
|-------|-----|-----|
| L1 | 50k | 70k |
| L2 | 70k | 95k |

Salaries are reviewed every April.
"""


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


@pytest.mark.parametrize("method", list(chunkers.DEFAULT_PARAMS))
def test_every_method_runs_with_defaults_and_respects_its_limit(method):
    result = chunk_text(method, {}, LOREM + "\n\n" + HANDBOOK, title="Test doc")
    assert result.chunks, method
    limit = result.params.get("child_max_tokens") or result.params["max_tokens"]
    for c in result.chunks:
        if c.level == 0:
            assert c.token_count <= limit, (method, c.token_count, limit)
    assert [c.index for c in result.chunks] == list(range(len(result.chunks)))


@pytest.mark.parametrize("method", ["fixed", "recursive", "structure", "markdown", "sentence", "semantic"])
def test_no_words_are_lost(method):
    result = chunk_text(method, {}, HANDBOOK + "\n\n" + LOREM)
    leaves = [c for c in result.chunks if c.level == 0]
    # a heading with no text of its own is kept in section_path rather than as a chunk
    produced = set(words(" ".join(c.content + " " + " ".join(c.section_path) for c in leaves)))
    assert set(words(HANDBOOK + LOREM)) <= produced


def test_fixed_chunks_overlap():
    result = chunk_text("fixed", {"max_tokens": 50, "overlap_tokens": 10}, LOREM)
    first, second = result.chunks[0].content, result.chunks[1].content
    assert first.split()[-1] in second.split()[:12]


def test_markdown_sections_have_heading_paths():
    result = chunk_text("markdown", {}, HANDBOOK)
    paths = [c.section_path for c in result.chunks]
    assert ["Employee Handbook", "Leave", "Annual leave"] in paths
    assert ["Employee Handbook", "Pay"] in paths
    annual = next(c for c in result.chunks if c.section_path[-1:] == ["Annual leave"])
    assert "25 days" in annual.content
    # "## Leave" has no text of its own, so it is not a separate chunk
    assert ["Employee Handbook", "Leave"] not in paths


def test_structure_keeps_tables_whole_and_adds_context():
    result = chunk_text("structure", {}, HANDBOOK, title="Handbook")
    tables = [c for c in result.chunks if c.chunk_type == "table"]
    assert len(tables) == 1 and "L2" in tables[0].content and "Level" in tables[0].content
    assert tables[0].context_prefix == "Handbook > Employee Handbook > Pay"


def test_structure_never_emits_a_heading_alone():
    result = chunk_text("structure", {}, HANDBOOK, title="Handbook")
    for c in result.chunks:
        lines = [l for l in c.content.split("\n") if l.strip()]
        assert not all(l.lstrip().startswith("#") for l in lines), c.content
    annual = next(c for c in result.chunks if "25 days" in c.content)
    assert annual.content.startswith("## Leave\n\n### Annual leave")      # parent heading carried in
    table = next(c for c in result.chunks if c.chunk_type == "table")
    assert table.content.startswith("## Pay\n\n| Level")                   # heading carried into the table


def test_a_line_introducing_a_table_stays_with_it():
    minutes = ("Minutes of the April meeting\n\nAttendees:\n\n| Name | Role |\n| --- | --- |\n"
               "| Asha Rao | Chair |\n| Ravi Iyer | Treasurer |\n\nThe meeting opened at 1:20 PM and the chair "
               "welcomed everyone, noting that the previous minutes had been circulated in advance.")
    chunks = chunk_text("structure", {}, minutes).chunks
    table = next(c for c in chunks if c.chunk_type == "table")
    assert table.content.startswith("Attendees:\n\n| Name") and "Ravi Iyer" in table.content
    assert not any(c.content.strip() == "Attendees:" for c in chunks)      # no label-only passage
    # Word leaves invisible lines (a zero-width space) between the label and the table
    chunks = chunk_text("structure", {}, minutes.replace("Attendees:\n\n", "Attendees\n\n​\n\n")).chunks
    assert next(c for c in chunks if c.chunk_type == "table").content.startswith("Attendees\n\n| Name")
    assert not any(c.content.strip("​ \n") == "" for c in chunks)
    # an ordinary paragraph before a table is not a caption
    long_para = "The committee reviewed the budget in detail and agreed the following figures for the year."
    chunks = chunk_text("structure", {}, long_para + "\n\n| Item | Cost |\n| --- | --- |\n| Roof | 900 |").chunks
    assert next(c for c in chunks if c.chunk_type == "table").content.startswith("| Item")


def test_structure_splits_large_tables_repeating_header():
    rows = "\n".join(f"| row{i} | value {i} |" for i in range(200))
    table = "| Name | Value |\n|---|---|\n" + rows
    result = chunk_text("structure", {"max_tokens": 100, "overlap_tokens": 0, "min_tokens": 0}, table)
    tables = [c for c in result.chunks if c.chunk_type == "table"]
    assert len(tables) > 1
    assert all(c.content.startswith("| Name | Value |") for c in tables)


def test_sentence_groups_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(1, 11))
    result = chunk_text("sentence", {"sentences_per_chunk": 4, "overlap_sentences": 1}, text)
    assert result.chunks[0].content.endswith("number 4 is here.")
    assert result.chunks[1].content.startswith("Sentence number 4 is here.")


def test_page_numbers():
    result = chunk_text("page", {}, "Page one text.\fPage two text.\fPage three.")
    assert [c.page for c in result.chunks] == [1, 2, 3]


def test_page_warns_without_breaks():
    result = chunk_text("page", {}, "No breaks here.")
    assert result.warnings


def test_parent_child_links():
    result = chunk_text("parent_child", {"parent_max_tokens": 200, "child_max_tokens": 50,
                                         "child_overlap_tokens": 10}, LOREM)
    parents = [c for c in result.chunks if c.level == 1]
    children = [c for c in result.chunks if c.level == 0]
    assert parents and children
    for child in children:
        assert result.chunks[child.parent_index].level == 1
    assert result.stats["parents"] == len(parents)


def test_semantic_splits_on_topic_change():
    cats = " ".join(["Cats purr softly and cats chase mice around the garden."] * 6)
    rockets = " ".join(["Rockets burn liquid fuel and rockets reach orbit quickly."] * 6)
    result = chunk_text("semantic", {"min_tokens": 10, "max_tokens": 400, "breakpoint_percentile": 90},
                        cats + " " + rockets)
    assert len(result.chunks) >= 2
    assert "Cats" in result.chunks[0].content and "Rockets" not in result.chunks[0].content


def test_code_splits_on_definitions_and_keeps_decorators():
    code = '''import os

@cache
def load(path):
    return open(path).read()


class Store:
    def get(self, key):
        return key
'''
    result = chunk_text("code", {"max_tokens": 20, "overlap_tokens": 0}, code)
    # small blocks are packed together, but a decorator always stays with its function
    assert any("@cache\ndef load" in c.content for c in result.chunks)
    assert not any(c.content.rstrip().endswith("@cache") for c in result.chunks)
    assert len(result.chunks) >= 2
    assert any("class Store" in c.content and "Store" in c.section_path for c in result.chunks)
    assert all(c.chunk_type == "code" for c in result.chunks)


def test_qa_one_chunk_per_question():
    faq = """Q: How many leave days do I get?
You get 25 days.

Q: Can I carry days over?
Yes, up to five days.
"""
    result = chunk_text("qa", {}, faq)
    assert len(result.chunks) == 2
    assert result.chunks[0].section_path == ["Q: How many leave days do I get?"]
    assert all(c.chunk_type == "qa" for c in result.chunks)


def test_qa_falls_back_without_questions():
    result = chunk_text("qa", {}, LOREM)
    assert result.warnings and result.chunks


def test_table_repeats_header_per_chunk():
    csv_text = "name,dept,salary\n" + "\n".join(f"person{i},sales,{50000 + i}" for i in range(60))
    result = chunk_text("table", {"rows_per_chunk": 25}, csv_text)
    assert len(result.chunks) == 3
    assert all(c.content.startswith("name,dept,salary") for c in result.chunks)
    assert result.chunks[2].section_path == ["rows 51-60"]


def test_unbreakable_long_word_is_sliced():
    result = chunk_text("recursive", {"max_tokens": 10, "overlap_tokens": 0}, "x" * 500)
    assert all(c.token_count <= 10 for c in result.chunks)


@pytest.mark.parametrize("method,params,fragment", [
    ("fixed", {"max_tokens": 100, "overlap_tokens": 100}, "overlap_tokens must be smaller"),
    ("fixed", {"max_tokens": -5}, "whole number"),
    ("fixed", {"max_tokens": "big"}, "whole number"),
    ("parent_child", {"parent_max_tokens": 100, "child_max_tokens": 200}, "child_max_tokens must be smaller"),
    ("qa", {"question_pattern": "("}, "regular expression"),
    ("markdown", {"heading_levels": [7]}, "heading_levels"),
    ("nope", {}, "Unknown method"),
])
def test_validation_errors(method, params, fragment):
    errors = validate_params(method, params)
    assert any(fragment in e for e in errors), errors
    if method != "nope":
        with pytest.raises(ValueError):
            chunk_text(method, params, "text")


# --------------------------------------------------------------------------- automatic selection

PYTHON = "\n".join(f"def handler_{i}(event):\n    value = event.get('x')\n    return value\n" for i in range(5))
CSV_TEXT = "name,dept,salary\n" + "\n".join(f"person{i},sales,{50000 + i}" for i in range(30))
FAQ = "\n\n".join(f"Q: How does feature {i} work?\nIt works by doing step {i} carefully." for i in range(6))
SLIDES = "\f".join(f"Slide {i}\nKey point number {i}." for i in range(6))
LONG_PROSE = " ".join(f"Sentence {i} talks about the history of the region and its people." for i in range(1200))
PLAIN = " ".join(f"Sentence {i} is ordinary prose without any headings at all." for i in range(200))
REPORT = ("1. INTRODUCTION\n\n" + "The report covers results. " * 60 + "\n\n2. FINDINGS\n\n" +
          "Revenue grew in every quarter. " * 60 + "\n\n| Quarter | Revenue |\n|---|---|\n| Q1 | 10 |\n| Q2 | 12 |\n")
MARKDOWN_DOC = "# Guide\n\n" + "\n\n".join(f"## Topic {i}\n\n" + "Details about this topic. " * 20 for i in range(6))


@pytest.mark.parametrize("text,filename,expected", [
    (CSV_TEXT, "people.csv", "table"),
    (CSV_TEXT, None, "table"),                     # detected from content alone
    (PYTHON, "handlers.py", "code"),
    (PYTHON, None, "code"),
    (FAQ, "faq.txt", "qa"),
    (SLIDES, "deck.txt", "page"),
    ("A short note about lunch.", "note.txt", "recursive"),
    (MARKDOWN_DOC, "guide.md", "markdown"),
    (REPORT, "report.txt", "structure"),
    (LONG_PROSE, "history.txt", "parent_child"),
    (PLAIN, "essay.txt", "recursive"),
])
def test_auto_chooses_method_from_content(text, filename, expected):
    decision = chunkers.choose_method(text, filename)
    assert decision["method"] == expected, decision
    assert decision["reason"] and 0 < decision["confidence"] <= 1


def test_auto_result_reports_its_decision_and_chunks_with_the_chosen_method():
    result = chunk_text("auto", {}, CSV_TEXT, filename="people.csv")
    assert result.method == "table" and result.decision["method"] == "table"
    assert "csv" in result.decision["reason"]
    assert all(c.chunk_type == "table" for c in result.chunks)
    assert result.decision["signals"]["table_ratio"] >= 0.9


def test_auto_applies_overrides_to_the_chosen_method():
    result = chunk_text("auto", {"overrides": {"table": {"rows_per_chunk": 10}}}, CSV_TEXT, filename="p.csv")
    assert len(result.chunks) == 3 and result.params["rows_per_chunk"] == 10


def test_auto_thresholds_change_the_decision():
    assert chunkers.choose_method(FAQ, "faq.txt", {"qa_min_pairs": 10})["method"] != "qa"


def test_auto_prose_with_commas_is_not_mistaken_for_a_table():
    prose = "\n".join(["Alice, who leads sales, met Bob, Carol and Dan on Monday."] * 2 +
                      ["Then the team, after lunch, reviewed the plan."] * 2)
    assert chunkers.choose_method(prose, "notes.txt")["method"] != "table"


@pytest.mark.parametrize("params,fragment", [
    ({"table_ratio": 1.5}, "table_ratio"),
    ({"qa_min_pairs": 0}, "qa_min_pairs"),
    ({"overrides": {"auto": {}}}, "not a method"),
    ({"overrides": {"fixed": {"max_tokens": -1}}}, "overrides.fixed"),
    ({"overrides": []}, "overrides must be"),
])
def test_auto_validation(params, fragment):
    assert any(fragment in e for e in validate_params("auto", params))


# --------------------------------------------------------------------------- context and multi-sheet tables

WORKBOOK = ("## Sheet: Governors\n\n| Name | Phone |\n|---|---|\n| Asha | 111 |\n| Ravi | 222 |\n\n"
            "## Sheet: Volunteers\n\n| Volunteer | Shift |\n|---|---|\n| Mina | Morning |\n| Dev | Evening |")


def test_each_sheet_keeps_its_own_header_and_name():
    result = chunk_text("table", {}, WORKBOOK, title="Governor_Roster_-03-14-2024.xls")
    assert [c.section_path for c in result.chunks] == [["Sheet: Governors", "rows 1-2"],
                                                        ["Sheet: Volunteers", "rows 1-2"]]
    assert result.chunks[0].content.startswith("Name,Phone\nAsha,111")
    assert result.chunks[1].content.startswith("Volunteer,Shift\nMina,Morning")
    assert "## Sheet" not in result.chunks[0].content


def test_every_chunk_gets_title_and_section_context():
    result = chunk_text("table", {}, WORKBOOK, title="Governor_Roster_-03-14-2024.xls")
    assert result.chunks[0].context_prefix == "Governor Roster 03 14 2024 > Sheet: Governors > rows 1-2"
    pages = chunk_text("page", {}, "Intro.\fAgenda.", title="team_Chart.pptx")
    assert [c.context_prefix for c in pages.chunks] == ["team Chart > page 1", "team Chart > page 2"]
    for method in ("fixed", "recursive", "sentence", "semantic", "parent_child", "qa", "code", "markdown"):
        r = chunk_text(method, {}, HANDBOOK + "\n\n" + LOREM, title="Handbook")
        assert all(c.context_prefix and c.context_prefix.startswith("Handbook") for c in r.chunks), method


def test_no_title_means_no_generated_context():
    assert all(c.context_prefix is None for c in chunk_text("fixed", {}, LOREM).chunks)


@pytest.mark.parametrize("raw,expected", [
    ("Governor_Roster_-03-14-2024.xls", "Governor Roster 03 14 2024"),
    ("minutes_april.docx", "minutes april"),
    ("Annual Report", "Annual Report"),
    (None, None),
])
def test_readable_title(raw, expected):
    assert chunkers.readable_title(raw) == expected


def test_params_hash_changes_with_params():
    assert chunkers.params_hash("fixed", {"max_tokens": 1}) != chunkers.params_hash("fixed", {"max_tokens": 2})
    assert chunkers.params_hash("fixed", {"a": 1, "b": 2}) == chunkers.params_hash("fixed", {"b": 2, "a": 1})


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


# --------------------------------------------------------------------------- page numbers

PDF_TEXT = ("# Annual report\n\nThe community trust was founded in 1998 by a group of families in Riverton.\n\f"
            "## Finances\n\nDonations grew by twelve percent this year, mostly from the Harvest fundraiser.\n\f"
            "## Volunteers\n\nOver two hundred volunteers served during the festival season, led by the "
            "operations committee.\n")


SMALL = {"structure": {"max_tokens": 40, "overlap_tokens": 0, "min_tokens": 5}, "recursive": {"max_tokens": 30, "overlap_tokens": 0},
         "fixed": {"max_tokens": 30, "overlap_tokens": 0}, "markdown": {"max_tokens": 30, "overlap_tokens": 0},
         "sentence": {"sentences_per_chunk": 1, "overlap_sentences": 0, "max_tokens": 60},
         "semantic": {"max_tokens": 30, "min_tokens": 5}}


@pytest.mark.parametrize("method", list(SMALL))
def test_every_method_gets_page_numbers_from_form_feeds(method):
    result = chunkers.chunk_text(method, SMALL[method], PDF_TEXT, title="report")
    by_text = {c.content: c for c in result.chunks if c.level == 0}
    assert all(c.page for c in by_text.values()), [(c.content[:30], c.page) for c in by_text.values()]
    founded = next(c for t, c in by_text.items() if "1998" in t)
    volunteers = next(c for t, c in by_text.items() if "two hundred" in t)
    assert founded.page == 1 and volunteers.page <= 3 <= volunteers.page_end      # may start on page 2
    assert all(c.page_end >= c.page for c in by_text.values())


def test_no_form_feeds_means_no_pages():
    result = chunkers.chunk_text("recursive", SMALL["recursive"], PDF_TEXT.replace("\f", ""))
    assert all(c.page is None for c in result.chunks)


def test_a_chunk_spanning_a_page_break_gets_both_pages():
    raw = [{"content": "founded in 1998 by a group of families in Riverton. ## Finances Donations grew by twelve"}]
    assert chunkers.assign_pages(PDF_TEXT, raw) == 1 and (raw[0]["page"], raw[0]["page_end"]) == (1, 2)

def test_structure_labels_get_the_page_too():
    result = chunkers.chunk_text("structure", SMALL["structure"], PDF_TEXT, title="report")
    volunteers = next(c for c in result.chunks if "two hundred" in c.content)
    assert volunteers.context_prefix.endswith(f"page {volunteers.page}") and volunteers.context_prefix.count("page") == 1

def test_semantic_splits_where_embeddings_say_the_topic_changes():
    text = ("The kitchen opens at noon. Lunch is served until two. " * 3 +
            "Parking is in the north lot. The south lot is for volunteers. " * 3)
    def embed(sents):                       # two clearly separate topics
        return [[1.0, 0.0] if ("kitchen" in s.lower() or "lunch" in s.lower()) else [0.0, 1.0] for s in sents]
    result = chunkers.chunk_text("semantic", {"max_tokens": 400, "min_tokens": 5, "breakpoint_percentile": 90},
                                 text, embed=embed)
    assert len(result.chunks) == 2 and "Parking" not in result.chunks[0].content and "kitchen" not in result.chunks[1].content
    assert not any("word overlap" in w for w in result.warnings)


def test_semantic_falls_back_to_word_overlap_when_embeddings_fail():
    def broken(sents):
        raise RuntimeError("ollama down")
    result = chunkers.chunk_text("semantic", None, "One topic here. Another sentence there. " * 20, embed=broken)
    assert result.chunks and any("Embeddings unavailable" in w for w in result.warnings)

def test_a_split_table_keeps_its_caption_on_every_piece():
    rows = "\n".join(f"| Member {i} | Committee {i % 4} | Joined {2000 + i} |" for i in range(120))
    text = "Attendees:\n\n| Name | Committee | Joined |\n| --- | --- | --- |\n" + rows
    tables = [c for c in chunk_text("structure", {"max_tokens": 300}, text).chunks if c.chunk_type == "table"]
    assert len(tables) > 1
    assert all(c.content.startswith("Attendees:\n\n| Name") for c in tables)
    assert all(estimate_tokens(c.content) <= 300 for c in tables)


def test_a_cited_passage_is_located_in_its_document_text():
    """Change 0008: the citation viewer highlights where a passage sits in the parsed text."""
    text = "# Handbook\n\nIntro line.\n\nLeave rules:  new staff get\n25 days of paid leave a year.\n\nOther things."
    a, b = chunkers.locate_span(text, "New staff get 25 days of paid leave a year.")
    assert text[a:b] == "new staff get\n25 days of paid leave a year."
    # a chunker may have put a heading or context line in front of the passage
    a, b = chunkers.locate_span(text, "Handbook > Leave\nLeave rules: new staff get 25 days of paid leave a year.")
    assert "25 days" in text[a:b]
    assert chunkers.locate_span(text, "Something that is not in the text at all, anywhere.") is None
    assert chunkers.locate_span(text, "short") is None
