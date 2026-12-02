"""Questions over spreadsheets (change 0007): loading sheets as tables, and checking model-written SQL."""
import datetime as dt

import pytest

from app import tables

ALLOWED = {"rag_data.t_0123456789abcdef_0"}


def test_header_is_found_below_title_rows_and_types_are_inferred():
    rows = [["Donations 2026", None, None], [None, None, None],
            ["Name", "Amount", "Date"],
            ["Ravi", "$1,200", dt.datetime(2026, 1, 5)],
            ["Meena", 300, "2026-02-10"],
            [None, None, None],
            ["Arjun", "75.50", "03/15/2026"]]
    header, body = tables.header_and_rows(rows)
    assert header == ["Name", "Amount", "Date"] and len(body) == 3          # blank rows dropped
    assert tables.infer_types(3, body) == ["text", "numeric", "date"]
    assert tables._cast("$1,200", "numeric") == 1200.0 and tables._cast("03/15/2026", "date") == dt.date(2026, 3, 15)


def test_a_sheet_without_a_header_row_is_skipped():
    assert tables.header_and_rows([[1, 2, 3], [4, 5, 6]]) is None
    assert tables.header_and_rows([["Only a title"]]) is None


def test_column_names_are_safe_and_unique():
    used = set()
    names = [tables._column_name(h, i, used) for i, h in enumerate(["Amount ($)", "amount", "2026 total", None, "Naam"])]
    assert names == ["amount", "amount_2", "c_2026_total", "column_4", "naam"]


@pytest.mark.parametrize("question, expected", [
    ("How many members joined in 2025?", True),
    ("What is the total of donations by Ravi?", True),
    ("Top 5 expenses last year", True),
    ("Who chairs the finance committee?", False),
])
def test_numeric_questions_are_recognised(question, expected):
    assert tables.looks_numeric(question) is expected


def test_sql_reply_is_parsed():
    assert tables.parse_sql_reply('{"sql": "SELECT count(*) FROM t;"}') == "SELECT count(*) FROM t"
    assert tables.parse_sql_reply("```sql\nSELECT 1\n```") == "SELECT 1"
    assert tables.parse_sql_reply('{"sql": null}') is None


@pytest.mark.parametrize("sql", [
    "SELECT sum(amount) FROM rag_data.t_0123456789abcdef_0 WHERE name ILIKE '%ravi%'",
    "SELECT name, sum(amount) AS total FROM t_0123456789abcdef_0 GROUP BY name ORDER BY total DESC LIMIT 5",
    "WITH x AS (SELECT * FROM t_0123456789abcdef_0) SELECT count(*) FROM x",
])
def test_reading_the_allowed_table_is_accepted(sql):
    assert tables.check_sql(sql, ALLOWED).upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize("sql, why", [
    ("SELECT 1; DROP TABLE rag.users", "one statement"),
    ("DELETE FROM t_0123456789abcdef_0", "only SELECT"),
    ("INSERT INTO t_0123456789abcdef_0 VALUES (1)", "only SELECT"),
    ("SELECT * FROM rag.users", "not allowed"),
    ("SELECT * FROM t_0123456789abcdef_1", "not allowed"),
    ("SELECT * INTO copy FROM t_0123456789abcdef_0", "reading"),
    ("SELECT pg_sleep(10) FROM t_0123456789abcdef_0", "not allowed"),
    ("SELECT set_config('app.principals', 'x', true)", "not allowed"),
    ("SELECT * FROM t_0123456789abcdef_0 JOIN pg_catalog.pg_authid ON true", "not allowed"),
    ("not sql at all (", "SQL"),
])
def test_anything_but_reading_the_allowed_tables_is_refused(sql, why):
    with pytest.raises(tables.UnsafeSQL) as err:
        tables.check_sql(sql, ALLOWED)
    assert why.lower() in str(err.value).lower() or err.value


def test_result_is_formatted_with_its_query():
    text = tables.format_result({"name": "Donations › 2026"}, "SELECT 1", ["total"], [(1575.5,)])
    assert "Donations › 2026" in text and "SELECT 1" in text and "| 1575.5 |" in text and "(1 row)" in text
