"""Spreadsheet tables (change 0007)."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import cache, db
from .common import page, redirect, tenant_of

router = APIRouter()


SHEET_PATTERN = r"\.(xlsx|xls|csv|tsv)$"


@router.get("/datasets", response_class=HTMLResponse)
def datasets_page(request: Request):
    t = tenant_of(request)
    rows = db.all_rows("""SELECT s.id::text, s.name, s.sheet, s.table_name, s.columns, s.row_count, s.classification,
                                 s.acl, s.updated_at, s.created_at, kb.name AS kb, s.document_id::text AS document_id
                          FROM rag.structured_datasets s LEFT JOIN rag.knowledge_bases kb ON kb.id = s.knowledge_base_id
                          WHERE s.tenant_id = %s ORDER BY kb.name, s.name""", (t,))
    missing = db.one("""SELECT count(*) AS n FROM rag.documents d
                        WHERE d.tenant_id = %s AND d.status = 'active' AND d.external_id ~* %s
                          AND NOT EXISTS (SELECT 1 FROM rag.structured_datasets s WHERE s.document_id = d.id)""",
                     (t, SHEET_PATTERN))["n"]
    return page(request, "datasets.html", rows=rows, missing=missing)


@router.post("/datasets/load")
def datasets_load(request: Request):
    """Queue load_tables jobs for spreadsheets that have no query tables yet."""
    t = tenant_of(request)
    with db.tx() as conn:
        n = conn.execute("""
            INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, priority, payload)
            SELECT d.tenant_id, d.id, 'load_tables', 2, '{"reason": "console"}'
            FROM rag.documents d
            WHERE d.tenant_id = %s AND d.status = 'active' AND d.external_id ~* %s
              AND NOT EXISTS (SELECT 1 FROM rag.structured_datasets s WHERE s.document_id = d.id)
              AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j WHERE j.document_id = d.id
                              AND j.job_type = 'load_tables' AND j.status IN ('queued', 'running'))""",
                         (t, SHEET_PATTERN)).rowcount
    if n:
        cache.notify_jobs(t, "load_tables", n)
    return redirect("/datasets", msg=f"Queued {n} spreadsheet(s) to load. Refresh in a minute.")
