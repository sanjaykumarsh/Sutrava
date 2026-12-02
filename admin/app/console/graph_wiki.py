"""Knowledge graph and wiki pages."""
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from psycopg.types.json import Jsonb

from .. import cache, db
from .common import _get_kb, _wiki_review, page, redirect, tenant_of

router = APIRouter()


@router.get("/kbs/{kb_id}/graph", response_class=HTMLResponse)
def graph_page(request: Request, kb_id: UUID, type: str = ""):
    t = tenant_of(request)
    kb = _get_kb(kb_id, t)
    if not kb:
        return redirect("/kbs", err="Knowledge base not found in this tenant.")
    cfg = kb["config"] or {}
    entities = db.all_rows("""
        SELECT e.id::text, e.canonical_name, e.aliases, e.description, t.name AS type,
               coalesce((SELECT sum(mention_count) FROM rag.entity_mentions m WHERE m.entity_id = e.id), 0) AS mentions,
               (SELECT count(DISTINCT document_id) FROM rag.entity_mentions m WHERE m.entity_id = e.id) AS documents,
               (SELECT count(*) FROM rag.relations r WHERE r.source_entity_id = e.id OR r.target_entity_id = e.id) AS relations,
               (SELECT w.id::text FROM rag.wiki_pages w WHERE w.entity_id = e.id LIMIT 1) AS page_id
        FROM rag.entities e JOIN rag.entity_types t ON t.id = e.type_id
        WHERE e.knowledge_base_id = %(kb)s AND (%(type)s = '' OR t.name = %(type)s)
        ORDER BY mentions DESC, e.canonical_name LIMIT 500""", {"kb": kb_id, "type": type})
    by_type = db.all_rows("""SELECT t.name, count(*) AS n FROM rag.entities e JOIN rag.entity_types t ON t.id = e.type_id
                             WHERE e.knowledge_base_id = %s GROUP BY t.name ORDER BY count(*) DESC""", (kb_id,))
    pages = db.all_rows("""SELECT w.id::text, w.title, w.status, w.classification, w.revision, w.generated_by, w.acl,
                                  w.page_type, w.support_score,
                                  w.updated_at, (SELECT count(*) FROM rag.wiki_page_sources s WHERE s.page_id = w.id) AS sources
                           FROM rag.wiki_pages w WHERE w.knowledge_base_id = %s ORDER BY w.page_type, w.title""", (kb_id,))
    jobs = {f"{r['job_type']}:{r['status']}": r["n"] for r in db.all_rows("""
        SELECT j.job_type, j.status, count(*) AS n FROM rag.ingestion_jobs j
        WHERE j.job_type IN ('extract_entities', 'compile_wiki') AND j.tenant_id = %s
          AND (j.payload->>'kb_id' = %s OR j.document_id IN (SELECT id FROM rag.documents WHERE knowledge_base_id = %s))
        GROUP BY 1, 2""", (t, str(kb_id), kb_id))}
    relations = db.one("SELECT count(*) AS n FROM rag.relations WHERE knowledge_base_id = %s", (kb_id,))["n"]
    review = _wiki_review(kb_id)
    return page(request, "graph.html", kb=kb, enabled=bool((cfg.get("graph") or {}).get("enabled")), review=review,
                entities=entities, by_type=by_type, pages=pages, jobs=jobs, relations=relations, f_type=type)


@router.post("/kbs/{kb_id}/graph/enable")
def graph_enable(request: Request, kb_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        kb = conn.execute("SELECT config FROM rag.knowledge_bases WHERE id = %s AND tenant_id = %s FOR UPDATE",
                          (kb_id, t)).fetchone()
        if not kb:
            return redirect("/kbs", err="Knowledge base not found.")
        cfg = kb["config"] or {}
        cfg["graph"] = {**(cfg.get("graph") or {}), "enabled": True}
        cfg["wiki"] = {**(cfg.get("wiki") or {}), "enabled": True}
        conn.execute("UPDATE rag.knowledge_bases SET config = %s WHERE id = %s", (Jsonb(cfg), kb_id))
        n = conn.execute("""
            INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, priority, payload)
            SELECT d.tenant_id, d.id, 'extract_entities', 1, '{"reason": "graph turned on"}'
            FROM rag.documents d JOIN rag.sources s ON s.id = d.source_id
            WHERE d.knowledge_base_id = %s AND d.status = 'active' AND s.kind <> 'wiki'
              AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j WHERE j.document_id = d.id
                              AND j.job_type = 'extract_entities' AND j.status IN ('queued', 'running'))""",
                         (kb_id,)).rowcount
    cache.bump_config_version(kb_id)
    if n:
        cache.notify_jobs(t, "extract_entities", n)
    return redirect(f"/kbs/{kb_id}/graph", msg=f"Knowledge graph turned on. Extracting from {n} document(s); wiki pages "
                                               "are compiled a few minutes after extraction finishes.")


@router.post("/kbs/{kb_id}/graph/disable")
def graph_disable(request: Request, kb_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        kb = conn.execute("SELECT config FROM rag.knowledge_bases WHERE id = %s AND tenant_id = %s FOR UPDATE",
                          (kb_id, t)).fetchone()
        if not kb:
            return redirect("/kbs", err="Knowledge base not found.")
        cfg = kb["config"] or {}
        cfg["graph"] = {**(cfg.get("graph") or {}), "enabled": False}
        conn.execute("UPDATE rag.knowledge_bases SET config = %s WHERE id = %s", (Jsonb(cfg), kb_id))
    return redirect(f"/kbs/{kb_id}/graph", msg="Knowledge graph turned off for new documents. Existing entities and "
                                               "wiki pages stay until you delete them.")


@router.post("/kbs/{kb_id}/wiki/rebuild")
def wiki_rebuild(request: Request, kb_id: UUID):
    t = tenant_of(request)
    from .. import worker
    if not _get_kb(kb_id, t):
        return redirect("/kbs", err="Knowledge base not found.")
    with db.tx() as conn:
        queued = worker.queue_wiki_compile(conn, t, kb_id, delay_minutes=0, force=True)
    cache.notify_jobs(t, "compile_wiki", 1)
    return redirect(f"/kbs/{kb_id}/graph", msg="Wiki rebuild queued." if queued else "A wiki build is already queued.")
