"""Wiki review (change 0022)."""
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import cache, db
from .common import _get_kb, page, redirect, tenant_of

router = APIRouter()


@router.post("/kbs/{kb_id}/wiki/lint")
def wiki_lint_now(request: Request, kb_id: UUID):
    t = tenant_of(request)
    if not _get_kb(kb_id, t):
        return redirect("/kbs", err="Knowledge base not found.")
    with db.tx() as conn:
        n = conn.execute("""
            INSERT INTO rag.ingestion_jobs (tenant_id, job_type, priority, payload)
            SELECT %(t)s, 'lint_wiki', 1, jsonb_build_object('kb_id', %(kb)s::text)
            WHERE NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs WHERE job_type = 'lint_wiki' AND status = 'queued'
                                AND payload->>'kb_id' = %(kb)s::text)""", {"t": t, "kb": str(kb_id)}).rowcount
    cache.notify_jobs(t, "lint_wiki", 1)
    return redirect(f"/kbs/{kb_id}/graph#review", msg="Wiki checks queued." if n else "Wiki checks are already queued.")


@router.post("/wiki/findings/{finding_id}/{decision}")
def wiki_finding_decide(request: Request, finding_id: UUID, decision: str):
    t = tenant_of(request)
    f = db.one("""SELECT f.id, f.kind, p.knowledge_base_id::text AS kb_id FROM rag.wiki_lint_findings f
                  JOIN rag.wiki_pages p ON p.id = f.page_id WHERE f.id = %s AND f.tenant_id = %s""", (finding_id, t))
    if not f:
        return redirect("/kbs", err="Finding not found.")
    back = f"/kbs/{f['kb_id']}/graph#review"
    who = f"admin:{request.session.get('user')}"
    if decision == "publish":
        if f["kind"] != "held":
            return redirect(back, err="Only a held page can be published.")
        try:
            from .. import graph
            graph.publish_held(db.tx, t, str(finding_id), who)
        except LookupError as exc:
            return redirect(back, err=str(exc))
        cache.notify_jobs(t, "parse", 1)
        cache.bump_config_version(f["kb_id"])
        return redirect(back, msg="Published as it is. It becomes searchable once it has been processed.")
    status = {"resolve": "resolved", "ignore": "ignored", "reopen": "open"}.get(decision)
    if not status:
        return redirect(back, err="Unknown decision.")
    with db.tx() as conn:
        conn.execute("""UPDATE rag.wiki_lint_findings SET status = %s, resolved_by = %s,
                               resolved_at = CASE WHEN %s = 'open' THEN NULL ELSE now() END WHERE id = %s""",
                     (status, who, status, finding_id))
    return redirect(back, msg={"resolved": "Marked resolved.", "ignored": "Ignored: it won't be raised again.",
                               "open": "Reopened."}[status])


@router.get("/entities/{entity_id}", response_class=HTMLResponse)
def entity_page(request: Request, entity_id: UUID):
    t = tenant_of(request)
    e = db.one("""SELECT e.*, e.id::text AS id, e.knowledge_base_id::text AS kb_id, t.name AS type
                  FROM rag.entities e JOIN rag.entity_types t ON t.id = e.type_id
                  WHERE e.id = %s AND e.tenant_id = %s""", (entity_id, t))
    if not e:
        return redirect("/kbs", err="Entity not found in this tenant.")
    relations = db.all_rows("""
        SELECT rt.name AS type, s.id::text AS source_id, s.canonical_name AS source, t.id::text AS target_id,
               t.canonical_name AS target, d.id::text AS doc_id, coalesce(d.title, d.external_id) AS doc,
               left(c.content, 240) AS evidence
        FROM rag.relations r JOIN rag.relation_types rt ON rt.id = r.type_id
        JOIN rag.entities s ON s.id = r.source_entity_id JOIN rag.entities t ON t.id = r.target_entity_id
        LEFT JOIN rag.chunks c ON c.id = r.evidence_chunk_id LEFT JOIN rag.documents d ON d.id = c.document_id
        WHERE r.source_entity_id = %(e)s OR r.target_entity_id = %(e)s ORDER BY rt.name""", {"e": entity_id})
    mentions = db.all_rows("""
        SELECT d.id::text AS doc_id, coalesce(d.title, d.external_id) AS doc, d.classification,
               sum(m.mention_count) AS n, count(*) AS passages
        FROM rag.entity_mentions m JOIN rag.documents d ON d.id = m.document_id
        WHERE m.entity_id = %s GROUP BY d.id, d.title, d.external_id, d.classification ORDER BY n DESC""", (entity_id,))
    wiki = db.one("SELECT id::text, title FROM rag.wiki_pages WHERE entity_id = %s", (entity_id,))
    return page(request, "entity.html", e=e, relations=relations, mentions=mentions, wiki=wiki)


@router.get("/wiki/{page_id}", response_class=HTMLResponse)
def wiki_page(request: Request, page_id: UUID):
    t = tenant_of(request)
    w = db.one("""SELECT w.*, w.id::text AS id, w.knowledge_base_id::text AS kb_id, w.entity_id::text AS entity_id,
                         w.document_id::text AS document_id
                  FROM rag.wiki_pages w WHERE w.id = %s AND w.tenant_id = %s""", (page_id, t))
    if not w:
        return redirect("/kbs", err="Wiki page not found in this tenant.")
    sources = db.all_rows("""SELECT d.id::text AS doc_id, coalesce(d.title, d.external_id) AS doc, d.classification,
                                    count(*) AS passages
                             FROM rag.wiki_page_sources s JOIN rag.chunks c ON c.id = s.chunk_id
                             JOIN rag.documents d ON d.id = c.document_id WHERE s.page_id = %s
                             GROUP BY d.id, d.title, d.external_id, d.classification ORDER BY d.title""", (page_id,))
    links = db.all_rows("""SELECT p.id::text, p.title, 'to' AS dir FROM rag.wiki_page_links l JOIN rag.wiki_pages p
                           ON p.id = l.to_page_id WHERE l.from_page_id = %(p)s
                           UNION ALL SELECT p.id::text, p.title, 'from' FROM rag.wiki_page_links l JOIN rag.wiki_pages p
                           ON p.id = l.from_page_id WHERE l.to_page_id = %(p)s ORDER BY 2""", {"p": page_id})
    return page(request, "wiki.html", w=w, sources=sources, links=links)
