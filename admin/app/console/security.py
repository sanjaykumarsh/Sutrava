"""Security: guardrail findings, permissions and OWASP status."""
from datetime import datetime, timezone

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse
from psycopg.types.json import Jsonb

from .. import cache, db, guard
from .common import _model_pins, page, redirect, tenant_of

router = APIRouter()


@router.get("/security", response_class=HTMLResponse)
def security_page(request: Request, show: str = "quarantined"):
    t = tenant_of(request)
    counts = db.one("""
        SELECT count(*) FILTER (WHERE c.quarantined) AS quarantined,
               count(*) FILTER (WHERE NOT c.quarantined AND c.guard->>'decision' = 'approved') AS approved,
               count(*) FILTER (WHERE NOT c.quarantined AND (c.guard->>'flagged')::boolean
                                AND c.guard->>'decision' IS NULL) AS flagged,
               count(*) FILTER (WHERE c.guard ? 'unscanned') AS unscanned,
               count(*) FILTER (WHERE c.guard ? 'injection') AS scanned,
               count(*) AS passages
        FROM rag.chunks c WHERE c.tenant_id = %s AND c.is_active AND c.level = 0""", (t,))
    where = {"quarantined": "c.quarantined",
             "flagged": "NOT c.quarantined AND (c.guard->>'flagged')::boolean AND c.guard->>'decision' IS NULL",
             }.get(show, "NOT c.quarantined AND c.guard->>'decision' = 'approved'")
    passages = db.all_rows(f"""
        SELECT c.id::text, c.document_id::text, c.chunk_index, c.guard, left(c.content, 600) AS content,
               d.title, d.external_id, d.classification, kb.name AS kb_name
        FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
        JOIN rag.knowledge_bases kb ON kb.id = c.knowledge_base_id
        WHERE c.tenant_id = %s AND c.is_active AND {where}
        ORDER BY (c.guard->>'injection')::float DESC NULLS LAST LIMIT 100""", (t,))
    questions = db.all_rows("""
        SELECT m.id::text, m.created_at, left(m.content, 300) AS content, m.flags->'guard' AS guard,
               kb.name AS kb_name, c.principal_key,
               (SELECT a.route FROM rag.messages a WHERE a.conversation_id = m.conversation_id AND a.role = 'assistant'
                  AND a.created_at >= m.created_at ORDER BY a.created_at LIMIT 1) AS outcome
        FROM rag.messages m JOIN rag.conversations c ON c.id = m.conversation_id
        JOIN rag.knowledge_bases kb ON kb.id = c.knowledge_base_id
        WHERE m.tenant_id = %s AND m.role = 'user' AND (m.flags->'guard'->>'flagged')::boolean
        ORDER BY m.created_at DESC LIMIT 50""", (t,))
    settings_view = {"document_mode": guard.document_mode(), "question_mode": guard.question_mode(),
                     "document_threshold": guard.DOCUMENT_THRESHOLD, "review_threshold": guard.REVIEW_THRESHOLD,
                     "question_threshold": guard.QUESTION_THRESHOLD,
                     "redact_langfuse": guard.REDACT_LANGFUSE}
    from .. import security_report                          # change 0020
    platform = getattr(request.state, "is_platform_admin", False)
    warnings = security_report.permission_warnings(t)
    kbs = security_report.privacy_by_kb(t)
    owasp = security_report.owasp_status(t, platform, warnings, kbs, counts, _model_pins() if platform else None)
    return page(request, "security.html", status=guard.status(), counts=counts, passages=passages,
                questions=questions, show=show, cfg=settings_view, warnings=warnings, kbs=kbs, owasp=owasp,
                days=security_report.DAYS)


@router.post("/security/scan")
def security_scan(request: Request):
    """Score passages stored before the guardrails existed (or while the guard was down)."""
    t = tenant_of(request)
    rows = db.all_rows("""SELECT c.id::text, c.content, c.knowledge_base_id::text, kb.config FROM rag.chunks c
                          JOIN rag.knowledge_bases kb ON kb.id = c.knowledge_base_id
                          WHERE c.tenant_id = %s AND c.is_active AND c.level = 0
                            AND (c.guard IS NULL OR c.guard ? 'unscanned')""", (t,))
    if not guard.status()["ok"]:
        return redirect("/security", err="The guard service isn't running.")
    scanned = quarantined = 0
    kbs = set()
    for i in range(0, len(rows), 64):
        batch = rows[i:i + 64]
        by_kb: dict = {}          # the mode can differ per knowledge base
        for r in batch:
            by_kb.setdefault(r["knowledge_base_id"], []).append(r)
        with db.tx() as conn:
            for kb_id, items in by_kb.items():
                results = guard.scan_passages([r["content"] for r in items], items[0]["config"])
                for r, v in zip(items, results):
                    if v is None or "unscanned" in v:
                        continue
                    conn.execute("UPDATE rag.chunks SET guard = %s, quarantined = %s WHERE id = %s",
                                 (Jsonb(v), bool(v.get("quarantined")), r["id"]))
                    scanned += 1
                    quarantined += bool(v.get("quarantined"))
                kbs.add(kb_id)
    for kb_id in kbs:
        cache.bump_config_version(kb_id)
    return redirect("/security", msg=f"Scanned {scanned} passage(s); {quarantined} quarantined.")


@router.post("/security/passages/{chunk_id}")
def security_review(request: Request, chunk_id: str, decision: str = Form(...)):
    if decision not in ("approve", "keep", "quarantine"):
        return redirect("/security", err="Unknown decision.")
    t = tenant_of(request)
    who = request.session.get("user")
    with db.tx() as conn:
        row = conn.execute("""SELECT c.knowledge_base_id, c.document_id, c.quarantined, c.guard FROM rag.chunks c
                              WHERE c.id = %s AND c.tenant_id = %s""", (chunk_id, t)).fetchone()
        if not row:
            return redirect("/security", err="Passage not found.")
        review = {"decision": {"approve": "approved", "keep": "kept", "quarantine": "quarantined"}[decision],
                  "reviewed_by": who, "reviewed_at": datetime.now(timezone.utc).isoformat()}
        conn.execute("""UPDATE rag.chunks SET quarantined = %s, guard = coalesce(guard, '{}'::jsonb) || %s
                        WHERE id = %s""", (decision != "approve", Jsonb(review), chunk_id))
        # metadata only: never the passage text
        conn.execute("SELECT rag.audit_event(%s, %s, 'chunk_quarantine', %s, %s)",
                     (t, review["decision"], chunk_id,
                      Jsonb({"document_id": str(row["document_id"]),
                             "injection": (row["guard"] or {}).get("injection"),
                             "was_quarantined": row["quarantined"]})))
    cache.bump_config_version(row["knowledge_base_id"])   # cached answers may change
    label = {"approve": "Approved - the passage is searchable.", "keep": "Kept in quarantine.",
             "quarantine": "Quarantined again."}[decision]
    return redirect("/security", msg=label)


@router.get("/audit", response_class=HTMLResponse)
def audit_page(request: Request, object_type: str = ""):
    t = tenant_of(request)
    rows = db.all_rows("""SELECT * FROM rag.audit_log
                          WHERE (tenant_id = %(t)s OR tenant_id IS NULL) AND (%(o)s = '' OR object_type = %(o)s)
                          ORDER BY at DESC LIMIT 200""", {"t": t, "o": object_type})
    types = [r["object_type"] for r in db.all_rows("SELECT DISTINCT object_type FROM rag.audit_log ORDER BY 1")]
    return page(request, "audit.html", rows=rows, types=types, f_type=object_type)
