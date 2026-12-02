"""Ingestion jobs."""
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import cache, db
from .common import opt_uuid, page, redirect, tenant_of

router = APIRouter()


@router.get("/jobs", response_class=HTMLResponse)
def jobs_list(request: Request, status: str = "", job_type: str = "", kb: str = ""):
    t = tenant_of(request)
    try:                   # change 0025: one knowledge base's jobs (its documents' jobs and its own)
        kb_id = opt_uuid(kb)
    except ValueError:
        kb_id = None
    kb_name = db.one("SELECT name FROM rag.knowledge_bases WHERE id = %s AND tenant_id = %s", (kb_id, t)) if kb_id else None
    if kb_id and not kb_name:
        kb_id = None
    params = {"t": t, "st": status, "jt": job_type, "kb": kb_id}
    in_kb = """(%(kb)s::uuid IS NULL OR d.knowledge_base_id = %(kb)s::uuid OR s.knowledge_base_id = %(kb)s::uuid
                OR j.payload->>'kb_id' = %(kb)s::text)"""
    rows = db.all_rows(f"""
        SELECT j.*, j.id::text AS id, coalesce(d.title, d.external_id) AS doc_title, d.id::text AS doc_id,
               s.name AS source_name
        FROM rag.ingestion_jobs j
        LEFT JOIN rag.documents d ON d.id = j.document_id
        LEFT JOIN rag.sources s ON s.id = j.source_id
        WHERE j.tenant_id = %(t)s AND (%(st)s = '' OR j.status = %(st)s) AND (%(jt)s = '' OR j.job_type = %(jt)s)
          AND {in_kb}
        ORDER BY j.created_at DESC LIMIT 300""", params)
    summary = db.all_rows(f"""SELECT j.job_type, j.status, count(*) AS n FROM rag.ingestion_jobs j
                              LEFT JOIN rag.documents d ON d.id = j.document_id
                              LEFT JOIN rag.sources s ON s.id = j.source_id
                              WHERE j.tenant_id = %(t)s AND {in_kb}
                              GROUP BY j.job_type, j.status ORDER BY j.job_type, j.status""", params)
    return page(request, "jobs.html", rows=rows, summary=summary, f_status=status, f_type=job_type,
                f_kb=str(kb_id) if kb_id else "", kb_name=kb_name["name"] if kb_name else None)


@router.post("/jobs/{job_id}/retry")
def job_retry(request: Request, job_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        row = conn.execute("""UPDATE rag.ingestion_jobs SET status = 'queued', run_after = now(), attempts = 0,
                                     error = NULL, locked_by = NULL, finished_at = NULL
                              WHERE id = %s AND tenant_id = %s AND status IN ('failed', 'cancelled')
                              RETURNING job_type, payload""", (job_id, t)).fetchone()
        if row and row["job_type"] == "run_eval" and (row["payload"] or {}).get("run_id"):
            # the run continues where it stopped (answered cases are kept): show it as running again
            conn.execute("""UPDATE rag.eval_runs SET status = 'running', error = NULL, finished_at = NULL
                            WHERE id = %s AND tenant_id = %s AND status = 'failed'""",
                         (row["payload"]["run_id"], t))
    if not row:
        return redirect("/jobs", err="Only failed or cancelled jobs can be retried.")
    cache.notify_jobs(t, row["job_type"], 1)
    return redirect("/jobs", msg="Job queued again.")


@router.post("/jobs/{job_id}/cancel")
def job_cancel(request: Request, job_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        row = conn.execute("""UPDATE rag.ingestion_jobs SET status = 'cancelled', finished_at = now()
                              WHERE id = %s AND tenant_id = %s AND status = 'queued' RETURNING id, job_type, payload""",
                           (job_id, t)).fetchone()
        if row and row["job_type"] == "run_eval" and (row["payload"] or {}).get("run_id"):
            # nothing will run it now: close the evaluation run instead of leaving it 'running'
            conn.execute("""UPDATE rag.eval_runs SET status = 'failed', finished_at = now(),
                                   error = 'cancelled from the Jobs page'
                            WHERE id = %s AND tenant_id = %s AND status = 'running'""",
                         (row["payload"]["run_id"], t))
    return redirect("/jobs", msg="Job cancelled.") if row else redirect("/jobs", err="Only queued jobs can be cancelled.")
