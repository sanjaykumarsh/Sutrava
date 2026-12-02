"""Questions over spreadsheets (change 0007).

Loading (worker, as rag_ingest): every sheet of an .xlsx / .xls / .csv / .tsv with a header row becomes a
typed table in the rag_data schema, registered in rag.structured_datasets with the document's permissions
and classification. Re-parsing a document replaces its tables.

Answering (query API, as rag_app): a question about counts, totals, averages, rankings or date ranges, with a
relevant dataset the asker can see, gets one model-written SELECT. Before it runs, the SQL is parsed
(sqlglot) and must be a single read-only query over that question's dataset tables only. It then runs as
rag_sql (can read rag_data only) in a read-only transaction with a statement timeout and a row cap. SQL for
confidential or restricted data is written by the local model.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re

import sqlglot
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb
from sqlglot import exp

from . import db, parsers

log = logging.getLogger(__name__)

MAX_COLUMNS = 60
MAX_ROWS_RETURNED = 1000
ROWS_SHOWN = 20
TIMEOUT_MS = 5000
LOCAL_ONLY = ("confidential", "restricted")

# a question about numbers across rows
NUMERIC = re.compile(r"\b(how many|how much|number of|count|total|sum|average|avg|mean|median|most|least|highest|"
                     r"lowest|top \d+|largest|smallest|max(imum)?|min(imum)?|per (month|year|week|day)|between .+ and|"
                     r"before|after|since|list all|which .+ (more|less|over|under) than)\b", re.I)


# --------------------------------------------------------------------------- loading

def _column_name(header, i: int, used: set) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", str(header or "").strip().lower()).strip("_")[:50] or f"column_{i + 1}"
    if name[0].isdigit():
        name = "c_" + name
    base, n = name, 2
    while name in used:
        name, n = f"{base}_{n}", n + 1
    used.add(name)
    return name


def _number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "").replace("$", "").replace("₹", "").replace("%", "")
    try:
        return float(s) if s else None
    except ValueError:
        return None


def _date(v):
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y", "%Y/%m/%d", "%d %b %Y", "%b %d, %Y"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def _blank(v) -> bool:
    return v is None or str(v).strip() == ""


def header_and_rows(rows: list[list]) -> tuple[list, list[list]] | None:
    """The header is the first row with at least two non-empty cells, most of them text; the data follows."""
    for i, row in enumerate(rows[:20]):
        cells = [c for c in row if not _blank(c)]
        if len(cells) >= 2 and sum(_number(c) is None for c in cells) >= len(cells) * 0.6:
            data = [r for r in rows[i + 1:] if any(not _blank(c) for c in r)]
            return (list(row[:MAX_COLUMNS]), [list(r[:MAX_COLUMNS]) for r in data]) if data else None
    return None


def infer_types(columns: int, rows: list[list]) -> list[str]:
    """numeric / date / text per column: a type wins when 90% of the non-empty cells fit it."""
    types = []
    for c in range(columns):
        vals = [r[c] for r in rows if c < len(r) and not _blank(r[c])]
        if not vals:
            types.append("text")
        elif sum(_number(v) is not None for v in vals) >= 0.9 * len(vals):
            types.append("numeric")
        elif sum(_date(v) is not None for v in vals) >= 0.9 * len(vals):
            types.append("date")
        else:
            types.append("text")
    return types


def _cast(v, kind):
    if _blank(v):
        return None
    if kind == "numeric":
        return _number(v)
    if kind == "date":
        return _date(v)
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def load_document(conn, doc: dict, data: bytes) -> list[dict]:
    """Replace the query tables of one document. Runs in the worker's transaction (tenant context set)."""
    conn.execute("SET LOCAL ROLE rag_ingest")      # tables are always owned by the worker's role
    drop_document_tables(conn, doc["id"])
    loaded = []
    for index, (sheet, rows) in enumerate(parsers.read_sheets(data, doc["external_id"])):
        found = header_and_rows(rows)
        if not found:
            continue
        header, body = found
        width = len(header)
        while width and _blank(header[width - 1]) and all(_blank(r[width - 1]) for r in body if len(r) >= width):
            width -= 1                                                    # trailing empty columns
        used: set = set()
        names = [_column_name(h, i, used) for i, h in enumerate(header[:width])]
        types = infer_types(width, body)
        table = f"t_{str(doc['id']).replace('-', '')[:16]}_{index}"
        cols_sql = ", ".join(f'"{n}" {t}' for n, t in zip(names, types))
        conn.execute(f'CREATE TABLE rag_data."{table}" (row_number integer, {cols_sql})')
        values = [[i + 1] + [_cast(r[c] if c < len(r) else None, types[c]) for c in range(width)]
                  for i, r in enumerate(body)]
        placeholders = ", ".join(["%s"] * (width + 1))
        with conn.cursor() as cur:
            cur.executemany(f'INSERT INTO rag_data."{table}" VALUES ({placeholders})', values)
        columns = []
        for c, (n, t) in enumerate(zip(names, types)):
            samples = []
            for r in body:
                v = _cast(r[c] if c < len(r) else None, t)
                if v is not None and str(v) not in samples:
                    samples.append(str(v)[:40])
                if len(samples) == 3:
                    break
            columns.append({"name": n, "type": t, "header": str(header[c] or "")[:80], "samples": samples})
        name = f"{doc.get('title') or doc['external_id']} › {sheet}"
        conn.execute("""INSERT INTO rag.structured_datasets
                          (tenant_id, knowledge_base_id, name, connection_ref, schema_description, allowed_tables, acl,
                           document_id, sheet, table_name, columns, row_count, classification)
                        VALUES (%s, %s, %s, 'internal:rag_data', %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                     (doc["tenant_id"], doc["knowledge_base_id"], name[:200],
                      f"Sheet '{sheet}' of {doc['external_id']}", [f"rag_data.{table}"], doc["acl"], doc["id"],
                      sheet, table, Jsonb(columns), len(body), doc["classification"]))
        loaded.append({"table": table, "sheet": sheet, "rows": len(body), "columns": len(names)})
    return loaded


def drop_document_tables(conn, document_id) -> None:
    for r in conn.execute("SELECT table_name FROM rag.structured_datasets WHERE document_id = %s AND table_name IS NOT NULL",
                          (document_id,)).fetchall():
        conn.execute(f'DROP TABLE IF EXISTS rag_data."{r["table_name"]}"')
    conn.execute("DELETE FROM rag.structured_datasets WHERE document_id = %s", (document_id,))


def drop_orphan_tables(conn) -> int:
    """Tables whose dataset row is gone (the document was deleted). Called from the worker's maintenance."""
    # rag.orphan_data_tables() sees every tenant's datasets; a plain query here would see none (no tenant set)
    orphans = [r["name"] for r in conn.execute("SELECT rag.orphan_data_tables() AS name").fetchall()]
    for name in orphans:
        if re.fullmatch(r"t_[0-9a-f]{16}_\d+", name):         # only tables this module created
            conn.execute(f'DROP TABLE IF EXISTS rag_data."{name}"')
    return len(orphans)


# --------------------------------------------------------------------------- answering

def looks_numeric(question: str) -> bool:
    return bool(NUMERIC.search(question or ""))


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}


def candidate_datasets(kb_id, question: str, results: list[dict], limit: int = 3) -> list[dict]:
    """Datasets the asker can see (row-level security) that fit the question: their spreadsheet is among the
    search results, or their name or column headers share words with the question."""
    rows = db.all_rows("""SELECT id::text, name, sheet, table_name, columns, row_count, classification,
                                 document_id::text AS document_id
                          FROM rag.structured_datasets WHERE knowledge_base_id = %s AND table_name IS NOT NULL""",
                       (kb_id,))
    found_docs = [str(r["document_id"]) for r in results]
    q = _terms(question)
    scored = []
    for d in rows:
        words = _terms(d["name"]) | {t for c in d["columns"] for t in _terms(c["header"] + " " + c["name"])}
        score = len(q & words) + (3 if d["document_id"] in found_docs[:5] else 0)
        if score:
            scored.append((score, -found_docs.index(d["document_id"]) if d["document_id"] in found_docs else -99, d))
    return [d for _, _, d in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)[:limit]]


def schema_prompt(datasets: list[dict]) -> str:
    parts = []
    for d in datasets:
        cols = "\n".join(f"  {c['name']} {c['type']}  -- \"{c['header']}\" e.g. {', '.join(c['samples'])}"
                         for c in d["columns"])
        parts.append(f"Table rag_data.{d['table_name']} ({d['row_count']} rows) = {d['name']}\n  row_number integer\n{cols}")
    return "\n\n".join(parts)


SQL_SYSTEM = ("You write one PostgreSQL SELECT to answer a question from the given tables. Reply with JSON only: "
              '{"sql": "SELECT ..."} or {"sql": null} if the tables cannot answer it. Use only the listed tables and '
              "columns, ILIKE for text matches, and no more than 100 result rows.")


def sql_prompt(question: str, datasets: list[dict]) -> str:
    return f"Tables:\n{schema_prompt(datasets)}\n\nQuestion: {question}"


def parse_sql_reply(text: str) -> str | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        sql = json.loads(m.group(0)).get("sql") if m else None
    except ValueError:
        sql = None
    if not sql:
        m = re.search(r"```(?:sql)?\s*(select.+?)```", text or "", re.S | re.I)
        sql = m.group(1) if m else None
    return sql.strip().rstrip(";").strip() if sql else None


class UnsafeSQL(ValueError):
    pass


def check_sql(sql: str, allowed_tables: set[str]) -> str:
    """The SQL must be one SELECT (CTEs allowed) reading only `allowed_tables` (schema-qualified names).
    Returns it normalised for PostgreSQL, or raises UnsafeSQL."""
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except sqlglot.errors.ParseError as exc:
        raise UnsafeSQL(f"not valid SQL ({str(exc)[:120]})")
    if len(statements) != 1 or statements[0] is None:
        raise UnsafeSQL("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQL("only SELECT is allowed")
    banned = tuple(getattr(exp, n) for n in ("Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command",
                                             "Into", "Merge", "Set", "Copy", "Lock") if hasattr(exp, n))
    if any(tree.find(b) for b in banned):
        raise UnsafeSQL("only reading is allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if not t.db and name in ctes:
            continue
        full = f"{(t.db or 'rag_data').lower()}.{name}"
        if full not in allowed_tables:
            raise UnsafeSQL(f"table {full} is not allowed")
    for f in tree.find_all(exp.Anonymous):
        if re.match(r"(pg_|lo_|dblink|set_config|current_setting)", f.name or "", re.I):
            raise UnsafeSQL(f"function {f.name} is not allowed")
    if re.search(r"\b(pg_sleep|pg_read|lo_import|lo_export|dblink|set_config|current_setting|copy)\b", sql, re.I):
        raise UnsafeSQL("that function is not allowed")
    return tree.sql(dialect="postgres")


def run_sql(sql: str) -> tuple[list[str], list[tuple]]:
    """Run checked SQL as rag_sql, read-only, with a timeout and a row cap, in the caller's request context."""
    with db.tx() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute(f"SET LOCAL statement_timeout = {TIMEOUT_MS}")
        conn.execute("SET LOCAL ROLE rag_sql")
        conn.execute("SET LOCAL search_path = rag_data")
        with conn.cursor(row_factory=tuple_row) as cur:
            cur.execute(f"SELECT * FROM ({sql}) AS q LIMIT {MAX_ROWS_RETURNED + 1}")
            columns = [c.name for c in cur.description]
            rows = cur.fetchall()
    return columns, rows


def format_result(dataset: dict, sql: str, columns: list[str], rows: list[tuple]) -> str:
    shown = rows[:ROWS_SHOWN]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in shown:
        lines.append("| " + " | ".join("" if v is None else str(v).replace("|", "/") for v in r) + " |")
    more = len(rows) - len(shown)
    count = f"{MAX_ROWS_RETURNED}+" if len(rows) > MAX_ROWS_RETURNED else str(len(rows))
    tail = f"\n({count} rows; first {ROWS_SHOWN} shown)" if more > 0 else f"\n({count} row{'s' if len(rows) != 1 else ''})"
    return (f"Calculated from the spreadsheet {dataset['name']} with this query:\n{sql}\n\nResult:\n"
            + "\n".join(lines) + tail)
