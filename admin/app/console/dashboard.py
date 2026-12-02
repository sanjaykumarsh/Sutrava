"""The dashboard."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import cache, db, gaps, langfuse, storage, usage
from .common import _backup_status, _model_pins, page, tenant_of

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    t = tenant_of(request)
    counts = db.one("""
        SELECT (SELECT count(*) FROM rag.knowledge_bases WHERE tenant_id = %(t)s) AS kbs,
               (SELECT count(*) FROM rag.sources WHERE tenant_id = %(t)s) AS sources,
               (SELECT count(*) FROM rag.documents WHERE tenant_id = %(t)s AND status <> 'deleted') AS documents,
               (SELECT count(*) FROM rag.chunks WHERE tenant_id = %(t)s AND is_active) AS chunks,
               (SELECT count(*) FROM rag.chunk_embeddings WHERE tenant_id = %(t)s) AS embeddings,
               (SELECT count(*) FROM rag.entities WHERE tenant_id = %(t)s) AS entities,
               (SELECT count(*) FROM rag.wiki_pages WHERE tenant_id = %(t)s) AS wiki_pages,
               (SELECT count(*) FROM rag.principals WHERE tenant_id = %(t)s) AS principals""", {"t": t})
    jobs = {r["status"]: r["n"] for r in db.all_rows(
        "SELECT status, count(*) AS n FROM rag.ingestion_jobs WHERE tenant_id = %s GROUP BY status", (t,))}
    docs_by_status = db.all_rows(
        "SELECT status, count(*) AS n FROM rag.documents WHERE tenant_id = %s GROUP BY status ORDER BY status", (t,))
    try:
        store = storage.usage(f"{t}/")
    except Exception as exc:
        store = {"error": str(exc)}
    eval_latest = db.all_rows("""
        SELECT DISTINCT ON (s.id) s.id::text AS dataset_id, s.name, s.nightly, r.id::text AS run_id, r.label,
               r.status, r.summary, r.started_at
        FROM rag.eval_datasets s JOIN rag.eval_runs r ON r.dataset_id = s.id
        WHERE s.tenant_id = %s AND r.label NOT LIKE '%%INVALID%%'
        ORDER BY s.id, r.started_at DESC""", (t,))
    return page(request, "dashboard.html", counts=counts, jobs=jobs, docs_by_status=docs_by_status,
                eval_latest=eval_latest, unanswered=gaps.count_recent(t, 7),
                store=store, redis=cache.info(), last_backup=_backup_status(),
                health={"PostgreSQL": True, "Redis": cache.health(), "MinIO": storage.health(),
                        "Langfuse": langfuse.status()["ok"]},
                pins=_model_pins() if getattr(request.state, "is_platform_admin", False) else None,
                questions=_dashboard_questions(t))


def _dashboard_questions(tenant_id: str) -> dict:
    """Change 0021: the last 7 days of questions at a glance (the Usage page has the detail)."""
    week = usage.report(tenant_id, 7)
    daily = usage.report(tenant_id, 14)["daily"]
    q, n = week["quality"], week["activity"]["questions"]
    busiest = db.all_rows("""
        SELECT kb.id::text, kb.name, count(*) AS questions
        FROM rag.messages m JOIN rag.conversations c ON c.id = m.conversation_id
        JOIN rag.knowledge_bases kb ON kb.id = c.knowledge_base_id
        WHERE m.tenant_id = %s AND m.role = 'assistant' AND m.created_at > now() - interval '7 days'
          AND NOT coalesce((c.metadata ->> 'eval')::boolean, false)
        GROUP BY kb.id, kb.name ORDER BY 3 DESC LIMIT 5""", (tenant_id,))
    return {"questions": n, "people": week["activity"]["people"], "today": daily[-1]["questions"] if daily else 0,
            "answered_share": round(q["answered"] / n, 3) if n else None, "unanswered": q["unanswered"],
            "blocked": q["blocked"], "thumbs_up": q["thumbs_up"], "thumbs_down": q["thumbs_down"],
            "cached": q["cached"], "p50_ms": week["speed"]["p50_ms"], "local_share": week["private_share"] if n else None,
            "daily": daily, "busiest": busiest}
