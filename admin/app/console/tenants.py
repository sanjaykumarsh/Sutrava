"""Tenants (platform admins)."""
import re
from uuid import UUID

import psycopg
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import db, usage
from .common import _create_kb, _insert_user, page, redirect

router = APIRouter()


@router.get("/tenants", response_class=HTMLResponse)
def _tenants_page(request: Request, new_password: dict | None = None):
    rows = db.all_rows("""
        SELECT t.id::text, t.slug, t.name, t.created_at,
               (SELECT count(*) FROM rag.knowledge_bases kb WHERE kb.tenant_id = t.id) AS kbs,
               (SELECT count(*) FROM rag.documents d JOIN rag.sources s ON s.id = d.source_id
                 WHERE d.tenant_id = t.id AND d.status <> 'deleted' AND s.kind <> 'wiki') AS documents,
               (SELECT array_agg(u.username ORDER BY u.username) FROM rag.users u
                 WHERE u.tenant_id = t.id AND u.role = 'admin' AND u.is_active) AS admins
        FROM rag.tenants t ORDER BY t.name""")
    for row in rows:
        row["budget"] = usage.cloud_budget(row["id"])
    return page(request, "tenants.html", rows=rows, new_password=new_password)


@router.post("/tenants/{tenant_id}/budget")
def tenant_budget(request: Request, tenant_id: UUID, budget: str = Form("")):
    """A tenant's monthly cloud budget (change 0018). Blank removes it."""
    value = budget.strip()
    try:
        amount = None if not value else round(float(value), 2)
    except ValueError:
        return redirect("/tenants", err="The budget is an amount in US dollars, like 25 or 7.50.")
    if amount is not None and not 0 <= amount <= 1_000_000:
        return redirect("/tenants", err="The budget must be between 0 and 1,000,000 US dollars.")
    with db.tx() as conn:
        n = conn.execute("""UPDATE rag.tenants SET settings = CASE WHEN %(a)s::numeric IS NULL
                                   THEN settings - 'monthly_cloud_budget_usd'
                                   ELSE settings || jsonb_build_object('monthly_cloud_budget_usd', %(a)s::numeric) END,
                                   updated_at = now()
                            WHERE id = %(t)s RETURNING name""", {"a": amount, "t": tenant_id}).fetchone()
    if not n:
        return redirect("/tenants", err="Tenant not found.")
    return redirect("/tenants", msg=f"{n['name']}: " + ("no monthly cloud budget." if amount is None else
                                    f"monthly cloud budget {amount:,.2f} USD. Above it, answers use local models."))


@router.get("/tenants", response_class=HTMLResponse)
def tenants_list(request: Request):
    return _tenants_page(request)


@router.post("/tenants", response_class=HTMLResponse)
def tenants_create(request: Request, slug: str = Form(...), name: str = Form(...),
                   create_kb: str | None = Form(None), admin_username: str = Form("")):
    import re
    slug = slug.strip().lower()
    admin_username = admin_username.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,39}", slug):
        return redirect("/tenants", err="Slug must be 2-40 characters: lowercase letters, numbers and dashes.")
    if admin_username and not re.fullmatch(r"[a-z0-9._-]{2,40}", admin_username):
        return redirect("/tenants", err="Usernames use 2-40 lowercase letters, numbers, dots, dashes or underscores.")
    temp = None
    try:
        with db.tx() as conn:
            tid = conn.execute("INSERT INTO rag.tenants (slug, name) VALUES (%s, %s) RETURNING id::text",
                               (slug, name.strip())).fetchone()["id"]
            conn.execute("SELECT rag.seed_default_ontology(%s)", (tid,))
            if create_kb:
                _create_kb(conn, tid, "default", "Default knowledge base", "", None, None)
            if admin_username:
                temp = _insert_user(conn, tid, admin_username, "", "", "admin", [])
    except psycopg.errors.UniqueViolation as exc:
        what = f"username '{admin_username}'" if "username" in str(exc) else f"tenant slug '{slug}'"
        return redirect("/tenants", err=f"The {what} is already taken.")
    request.session["tenant_id"] = tid
    if temp:
        return _tenants_page(request, new_password={"username": admin_username, "password": temp, "tenant": name})
    return redirect("/tenants", msg=f"Created tenant '{name}' and switched to it.")
