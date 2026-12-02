"""Data retention: policies, legal holds, expiring documents (change 0011)."""
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse
from psycopg.types.json import Jsonb

from .. import cache, db, retention
from .common import page, redirect, tenant_of

router = APIRouter()


HOLD_SCOPES = {"tenant": "Whole tenant", "knowledge_base": "Knowledge base", "document": "Document", "user": "Person"}


@router.get("/retention", response_class=HTMLResponse)
def retention_page(request: Request):
    t = tenant_of(request)
    with db.tx() as conn:
        rules = retention.rules(conn, t)
    holds = db.all_rows("""SELECT h.*, h.id::text AS id,
                                  CASE h.scope WHEN 'knowledge_base' THEN (SELECT name FROM rag.knowledge_bases WHERE id::text = h.target)
                                               WHEN 'document' THEN (SELECT coalesce(title, external_id) FROM rag.documents WHERE id::text = h.target)
                                               WHEN 'tenant' THEN 'this tenant' ELSE h.target END AS target_name
                           FROM rag.legal_holds h WHERE h.tenant_id = %s
                           ORDER BY h.released_at IS NOT NULL, h.created_at DESC LIMIT 50""", (t,))
    runs = db.all_rows("SELECT * FROM rag.retention_runs WHERE tenant_id = %s ORDER BY ran_on DESC LIMIT 10", (t,))
    expiring = db.all_rows("""SELECT id::text, coalesce(title, external_id) AS name, valid_to, valid_to < now() AS expired
                              FROM rag.documents WHERE tenant_id = %s AND status <> 'deleted' AND valid_to IS NOT NULL
                                AND valid_to < now() + interval '30 days' ORDER BY valid_to""", (t,))
    kbs = db.all_rows("SELECT id::text, name FROM rag.knowledge_bases WHERE tenant_id = %s ORDER BY name", (t,))
    users = db.all_rows("SELECT username, principal_key FROM rag.users WHERE tenant_id = %s ORDER BY username", (t,))
    return page(request, "retention.html", rules=rules, defaults=retention.DEFAULTS, labels=retention.LABELS,
                holds=holds, runs=runs, expiring=expiring, kbs=kbs, users=users, scopes=HOLD_SCOPES,
                retention_at=retention.RETENTION_AT)


@router.post("/retention/rules")
def retention_rules_save(request: Request, kind: str = Form(...), days: int = Form(...)):
    t = tenant_of(request)
    if kind not in retention.DEFAULTS:
        return redirect("/retention", err="Unknown kind of data.")
    if days < (365 if kind == "audit_log" else 1):
        return redirect("/retention", err="Audit entries are kept for at least 365 days." if kind == "audit_log"
                        else "Keep data for at least one day.")
    with db.tx() as conn:
        conn.execute("""INSERT INTO rag.retention_rules (tenant_id, kind, days, updated_by) VALUES (%s, %s, %s, %s)
                        ON CONFLICT (tenant_id, kind) DO UPDATE SET days = EXCLUDED.days, updated_by = EXCLUDED.updated_by,
                          updated_at = now()""", (t, kind, days, request.session.get("user")))
        conn.execute("SELECT rag.audit_event(%s, 'set', 'retention_rule', %s, %s)",
                     (t, kind, Jsonb({"days": days})))
    return redirect("/retention", msg=f"{retention.LABELS[kind]}: kept for {days} days.")


@router.post("/retention/holds")
def retention_hold_add(request: Request, scope: str = Form(...), target: str = Form(""), reason: str = Form(...)):
    t = tenant_of(request)
    if scope not in HOLD_SCOPES or not reason.strip():
        return redirect("/retention", err="Choose what to hold and give a reason.")
    target = t if scope == "tenant" else target.strip()
    ok = {"knowledge_base": "SELECT 1 FROM rag.knowledge_bases WHERE tenant_id = %s AND id::text = %s",
          "document": "SELECT 1 FROM rag.documents WHERE tenant_id = %s AND id::text = %s",
          "user": "SELECT 1 FROM rag.users WHERE tenant_id = %s AND principal_key = %s",
          "tenant": "SELECT 1 FROM rag.tenants WHERE id = %s AND id::text = %s"}[scope]
    if not db.one(ok, (t, target)):
        return redirect("/retention", err="That isn't in this tenant.")
    db.one("""INSERT INTO rag.legal_holds (tenant_id, scope, target, reason, created_by) VALUES (%s, %s, %s, %s, %s)
              RETURNING id""", (t, scope, target, reason.strip()[:500], request.session.get("user")))
    return redirect("/retention", msg="Legal hold added. Nothing it covers can be deleted until it's released.")


@router.post("/retention/holds/{hold_id}/release")
def retention_hold_release(request: Request, hold_id: UUID):
    n = db.one("""UPDATE rag.legal_holds SET released_at = now(), released_by = %s
                  WHERE id = %s AND tenant_id = %s AND released_at IS NULL RETURNING 1""",
               (request.session.get("user"), hold_id, tenant_of(request)))
    return redirect("/retention", msg="Hold released." if n else None, err=None if n else "Hold not found.")


@router.post("/retention/run")
def retention_run_now(request: Request):
    removed = retention.run_tenant(tenant_of(request), actor=f"admin:{request.session.get('user')}")
    summary = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in removed.items() if v) or "nothing was due"
    return redirect("/retention", msg=f"Retention applied: {summary}.")


@router.post("/users/{user_id}/erase")
def users_erase(request: Request, user_id: UUID, confirm: str = Form("")):
    t = tenant_of(request)
    user = db.one("SELECT username, is_platform_admin FROM rag.users WHERE id = %s AND tenant_id = %s", (user_id, t))
    if not user:
        return redirect("/users", err="User not found.")
    if user["username"] == request.session.get("user"):
        return redirect("/users", err="You can't erase your own account.")
    if user["is_platform_admin"]:
        return redirect("/users", err="A platform admin can't be erased. Remove their platform admin access first.")
    if confirm.strip().lower() != user["username"]:
        return redirect("/users", err="Type the username to confirm erasing this person.")
    try:
        counts = retention.erase_user(t, user["username"], request.session.get("user"))
    except retention.OnHold as exc:
        return redirect("/users", err=str(exc))
    return redirect("/users", msg=f"Erased {user['username']}: {counts['conversations']} conversation(s), "
                                  f"{counts['feedback']} feedback, {counts['api_keys']} API key(s) and the account.")


@router.post("/documents/{doc_id}/expiry")
def document_expiry(request: Request, doc_id: UUID, expires: str = Form("")):
    t = tenant_of(request)
    try:
        when = datetime.strptime(expires, "%Y-%m-%d").replace(tzinfo=timezone.utc) if expires else None
    except ValueError:
        return redirect(f"/documents/{doc_id}", err="Use a date like 2027-03-31.")
    db.one("UPDATE rag.documents SET valid_to = %s WHERE id = %s AND tenant_id = %s RETURNING 1", (when, doc_id, t))
    cache.bump_config_version(db.one("SELECT knowledge_base_id FROM rag.documents WHERE id = %s", (doc_id,))["knowledge_base_id"])
    return redirect(f"/documents/{doc_id}", msg=f"Expires on {expires}: after that it leaves answers." if when
                    else "Expiry removed.")
