"""Prompts, synced with Langfuse."""
import re
from uuid import UUID

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import db, langfuse
from .common import ZERO, page, redirect, tenant_of

router = APIRouter()


def _tenant_slug(tenant_id: str) -> str:
    return db.one("SELECT slug FROM rag.tenants WHERE id = %s", (tenant_id,))["slug"]


def _local_prompts(tenant_id: str) -> list[dict]:
    """The active (or latest) version of each prompt visible to this tenant."""
    return db.all_rows("""
        SELECT DISTINCT ON (coalesce(p.tenant_id, %(z)s), p.name)
               p.id::text, p.tenant_id::text, p.name, p.version, p.template, p.is_active, p.langfuse_name,
               p.langfuse_version, p.synced_at, p.created_at, p.commit_message
        FROM rag.prompt_templates p
        WHERE p.tenant_id IS NULL OR p.tenant_id = %(t)s
        ORDER BY coalesce(p.tenant_id, %(z)s), p.name, p.is_active DESC, p.version DESC""",
                       {"z": ZERO, "t": tenant_id})


def _save_local_version(conn, tenant_id: str | None, name: str, template: str, lf_name: str,
                        lf_version: int | None, commit_message: str | None) -> int:
    version = conn.execute("""SELECT coalesce(max(version), 0) + 1 AS v FROM rag.prompt_templates
                              WHERE coalesce(tenant_id, %s) = coalesce(%s::uuid, %s) AND name = %s""",
                           (ZERO, tenant_id, ZERO, name)).fetchone()["v"]
    conn.execute("""UPDATE rag.prompt_templates SET is_active = false
                    WHERE coalesce(tenant_id, %s) = coalesce(%s::uuid, %s) AND name = %s AND is_active""",
                 (ZERO, tenant_id, ZERO, name))
    conn.execute("""INSERT INTO rag.prompt_templates (tenant_id, name, version, template, is_active, langfuse_name,
                                                      langfuse_version, commit_message, synced_at)
                    VALUES (%s, %s, %s, %s, true, %s, %s, %s, CASE WHEN %s::int IS NULL THEN NULL ELSE now() END)""",
                 (tenant_id, name, version, template, lf_name, lf_version, commit_message, lf_version))
    return version


@router.get("/prompts", response_class=HTMLResponse)
def prompts_page(request: Request):
    t = tenant_of(request)
    slug = _tenant_slug(t)
    lf = langfuse.status()
    rows = _local_prompts(t)
    remote, lf_error = {}, None
    if lf["ok"]:
        try:
            remote = langfuse.list_prompts()
        except langfuse.LangfuseError as exc:
            lf_error = str(exc)
    matched = set()
    for r in rows:
        r["lf_name"] = r["langfuse_name"] or langfuse.prompt_name(r["name"], slug if r["tenant_id"] else None)
        r["remote"] = remote.get(r["lf_name"])
        r["production"] = None
        if r["remote"]:
            matched.add(r["lf_name"])
            try:
                r["production"] = langfuse.get_prompt(r["lf_name"])
            except langfuse.LangfuseError as exc:
                lf_error = str(exc)
        prod = r["production"]
        r["state"] = ("langfuse_off" if not lf["ok"] else "missing" if not r["remote"]
                      else "no_production" if not prod else "in_sync" if prod["prompt"] == r["template"] else "differs")
        r["ui_url"] = langfuse.ui_url((lf["project"] or {}).get("id"), r["lf_name"])
    my_prefixes = ("rag/tenants/" + slug + "/",)
    remote_only = [p for n, p in sorted(remote.items()) if n not in matched
                   and (not n.startswith("rag/tenants/") or n.startswith(my_prefixes))]
    return page(request, "prompts.html", rows=rows, lf=lf, lf_error=lf_error, remote_only=remote_only, slug=slug,
                prompts_url=langfuse.ui_url((lf["project"] or {}).get("id")))


def _push(conn, row: dict, slug: str, promote: bool, message: str) -> int:
    lf_name = row["langfuse_name"] or langfuse.prompt_name(row["name"], slug if row["tenant_id"] else None)
    created = langfuse.create_prompt(lf_name, row["template"], [langfuse.PRODUCTION] if promote else ["staging"],
                                     commit_message=message, tags=["rag-platform", row["name"]])
    if promote:
        conn.execute("""UPDATE rag.prompt_templates SET langfuse_name = %s, langfuse_version = %s, synced_at = now()
                        WHERE id = %s""", (lf_name, created["version"], row["id"]))
    return created["version"]


@router.post("/prompts/push")
def prompts_push(request: Request, prompt_id: UUID = Form(...), promote: str | None = Form(None)):
    t = tenant_of(request)
    row = next((r for r in _local_prompts(t) if r["id"] == str(prompt_id)), None)
    if not row:
        return redirect("/prompts", err="Prompt not found.")
    try:
        with db.tx() as conn:
            v = _push(conn, row, _tenant_slug(t), bool(promote), f"Pushed from RAG admin (local v{row['version']})")
    except langfuse.LangfuseError as exc:
        return redirect("/prompts", err=str(exc))
    label = "production" if promote else "staging"
    return redirect("/prompts", msg=f"Created Langfuse version {v} of {row['name']}, labelled {label}.")


@router.post("/prompts/push-all")
def prompts_push_all(request: Request):
    t = tenant_of(request)
    slug = _tenant_slug(t)
    pushed, errors = [], []
    try:
        remote = langfuse.list_prompts()
    except langfuse.LangfuseError as exc:
        return redirect("/prompts", err=str(exc))
    for row in _local_prompts(t):
        lf_name = row["langfuse_name"] or langfuse.prompt_name(row["name"], slug if row["tenant_id"] else None)
        if lf_name in remote:
            continue  # already in Langfuse: use Push on that row to send a new version
        try:
            with db.tx() as conn:
                _push(conn, row, slug, True, "Initial import from RAG admin")
            pushed.append(row["name"])
        except langfuse.LangfuseError as exc:
            errors.append(f"{row['name']}: {exc}")
    if errors:
        return redirect("/prompts", err="Some prompts failed: " + "; ".join(errors))
    return redirect("/prompts", msg=f"Imported {len(pushed)} prompt(s) into Langfuse as production: "
                                    f"{', '.join(pushed) or 'none needed'}.")


@router.post("/prompts/pull")
def prompts_pull(request: Request, lf_name: str = Form(...)):
    t = tenant_of(request)
    slug = _tenant_slug(t)
    tenant_prefix = f"rag/tenants/{slug}/"
    if lf_name.startswith(tenant_prefix):
        owner, name = t, lf_name[len(tenant_prefix):]
    elif lf_name.startswith("rag/tenants/"):
        return redirect("/prompts", err="That prompt belongs to another tenant.")
    elif lf_name.startswith("rag/"):
        owner, name = None, lf_name[len("rag/"):]
    else:
        return redirect("/prompts", err="Only prompts under rag/ are managed here.")
    try:
        prod = langfuse.get_prompt(lf_name)
    except langfuse.LangfuseError as exc:
        return redirect("/prompts", err=str(exc))
    if not prod:
        return redirect("/prompts", err=f"{lf_name} has no version labelled production in Langfuse.")
    if prod.get("type") != "text":
        return redirect("/prompts", err="Only text prompts are supported (this one is a chat prompt).")
    with db.tx() as conn:
        v = _save_local_version(conn, owner, name, prod["prompt"], lf_name, prod["version"],
                                prod.get("commitMessage") or f"Pulled Langfuse v{prod['version']}")
    return redirect("/prompts", msg=f"Pulled Langfuse version {prod['version']} of {lf_name}; it is now local "
                                    f"version {v} and active.")


@router.get("/prompts/edit", response_class=HTMLResponse)
def prompts_edit(request: Request, prompt_id: str | None = None, override: str | None = None):
    t = tenant_of(request)
    row = next((r for r in _local_prompts(t) if r["id"] == prompt_id), None) if prompt_id else None
    values = {"name": "", "template": "", "scope": "tenant", "existing": False}
    if row:
        is_override = bool(override) and not row["tenant_id"]
        values = {"name": row["name"], "template": row["template"],
                  "scope": "tenant" if (row["tenant_id"] or is_override) else "global", "existing": not is_override}
    return page(request, "prompt_edit.html", values=values, lf_ok=langfuse.configured(), slug=_tenant_slug(t))


@router.post("/prompts/save")
def prompts_save(request: Request, name: str = Form(...), template: str = Form(...), scope: str = Form("tenant"),
                 commit_message: str = Form(""), promote: str | None = Form(None)):
    import re
    t = tenant_of(request)
    name = name.strip()
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,60}", name):
        return redirect("/prompts", err="Prompt names use lowercase letters, numbers and underscores, e.g. answer.")
    owner = None if scope == "global" else t
    lf_name = langfuse.prompt_name(name, None if owner is None else _tenant_slug(t))
    message = commit_message.strip() or "Edited in RAG admin"
    lf_version = None
    if langfuse.configured():
        try:
            created = langfuse.create_prompt(lf_name, template, [langfuse.PRODUCTION] if promote else ["staging"],
                                             commit_message=message, tags=["rag-platform", name])
            lf_version = created["version"]
        except langfuse.LangfuseError as exc:
            return redirect("/prompts", err=str(exc))
        if not promote:
            return redirect("/prompts", msg=f"Saved as Langfuse version {lf_version} labelled staging. The API keeps "
                                            "using production until you promote it (in Langfuse, then Pull here).")
    with db.tx() as conn:
        v = _save_local_version(conn, owner, name, template, lf_name, lf_version, message)
    where = f"Langfuse version {lf_version} (production) and local version {v}" if lf_version else \
        f"local version {v} only (Langfuse is not configured)"
    return redirect("/prompts", msg=f"Saved {name} as {where}.")
