"""Chunking strategies."""
import json
from uuid import UUID

import psycopg
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse
from psycopg.types.json import Jsonb

from .. import cache, chunkers, db, usage
from .common import (
    FormError, ZERO, bump_kbs_using_strategy, opt_uuid, page, parse_json, queue_chunk_jobs, redirect, tenant_of
)

router = APIRouter()


@router.get("/strategies", response_class=HTMLResponse)
def strategies_list(request: Request):
    t = tenant_of(request)
    rows = db.all_rows("""
        SELECT s.id::text, s.name, s.method, s.params, s.description, s.is_default, s.updated_at,
               s.tenant_id IS NULL AS is_global,
               (SELECT count(*) FROM rag.knowledge_bases kb WHERE kb.chunking_strategy_id = s.id AND kb.tenant_id = %(t)s) AS kb_count,
               (SELECT count(*) FROM rag.sources so WHERE so.chunking_strategy_id = s.id AND so.tenant_id = %(t)s) AS source_count,
               (SELECT count(*) FROM rag.chunks c WHERE c.chunking_strategy_id = s.id AND c.tenant_id = %(t)s AND c.is_active) AS chunk_count
        FROM rag.chunking_strategies s
        WHERE s.tenant_id IS NULL OR s.tenant_id = %(t)s
        ORDER BY s.tenant_id NULLS FIRST, s.name""", {"t": t})
    return page(request, "strategies.html", rows=rows)


def _strategy_form(request: Request, values: dict, error: str | None = None, sid: str | None = None,
                   status_code: int = 200):
    return page(request, "strategy_form.html", values=values, form_err=error, sid=sid, status_code=status_code)


@router.get("/strategies/new", response_class=HTMLResponse)
def strategy_new(request: Request, method: str = "structure", clone: str | None = None):
    values = {"name": "", "method": method, "description": "", "scope": "tenant", "is_default": False,
              "params": json.dumps(chunkers.DEFAULT_PARAMS.get(method, {}), indent=2)}
    if clone:
        src = db.one("SELECT name, method, params, description FROM rag.chunking_strategies WHERE id = %s",
                     (opt_uuid(clone),))
        if src:
            values.update(name=f"{src['name']} (copy)", method=src["method"], description=src["description"] or "",
                          params=json.dumps(src["params"], indent=2))
    return _strategy_form(request, values)


def _read_strategy_form(name, method, params, description, scope, is_default) -> dict:
    values = {"name": name.strip(), "method": method, "params": params, "description": description.strip(),
              "scope": scope, "is_default": bool(is_default)}
    if not values["name"]:
        raise FormError("Name is required.")
    if method not in chunkers.METHODS:
        raise FormError(f"Unknown method '{method}'.")
    parsed = parse_json(params, "Parameters")
    errors = chunkers.validate_params(method, parsed)
    if errors:
        raise FormError("Invalid parameters: " + "; ".join(errors))
    values["parsed"] = parsed
    return values


@router.post("/strategies")
def strategy_create(request: Request, name: str = Form(""), method: str = Form(...), params: str = Form("{}"),
                    description: str = Form(""), scope: str = Form("tenant"), is_default: str | None = Form(None)):
    raw = {"name": name, "method": method, "params": params, "description": description,
           "scope": scope, "is_default": bool(is_default)}
    try:
        v = _read_strategy_form(name, method, params, description, scope, is_default)
    except FormError as exc:
        return _strategy_form(request, raw, str(exc), status_code=400)
    owner = None if scope == "global" else tenant_of(request)
    try:
        with db.tx() as conn:
            if v["is_default"]:
                conn.execute("""UPDATE rag.chunking_strategies SET is_default = false
                                WHERE coalesce(tenant_id, %s) = coalesce(%s::uuid, %s) AND is_default""",
                             (ZERO, owner, ZERO))
            sid = conn.execute("""
                INSERT INTO rag.chunking_strategies (tenant_id, name, method, params, description, is_default)
                VALUES (%s, %s, %s, %s, %s, %s) RETURNING id::text""",
                               (owner, v["name"], method, Jsonb(v["parsed"]), v["description"] or None,
                                v["is_default"])).fetchone()["id"]
    except psycopg.errors.UniqueViolation:
        return _strategy_form(request, raw, f"A strategy named '{v['name']}' already exists here.", status_code=400)
    return redirect(f"/strategies/{sid}", msg="Strategy created.")


@router.get("/strategies/{sid}", response_class=HTMLResponse)
def strategy_detail(request: Request, sid: UUID):
    t = tenant_of(request)
    s = db.one("SELECT *, id::text AS id, tenant_id IS NULL AS is_global FROM rag.chunking_strategies WHERE id = %s",
               (sid,))
    if not s or (s["tenant_id"] and str(s["tenant_id"]) != t):
        return redirect("/strategies", err="Strategy not found in this tenant.")
    current_hash = chunkers.params_hash(s["method"], chunkers.merged_params(s["method"], s["params"]))
    usage = db.one("""
        SELECT count(*) AS total,
               count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM rag.chunks c WHERE c.document_id = d.id AND c.is_active)) AS not_chunked,
               count(*) FILTER (WHERE EXISTS (SELECT 1 FROM rag.chunks c WHERE c.document_id = d.id AND c.is_active
                                              AND c.chunking_params_hash IS DISTINCT FROM %(h)s)) AS outdated
        FROM rag.documents d
        WHERE d.tenant_id = %(t)s AND d.status <> 'deleted' AND rag.effective_chunking_strategy(d.id) = %(s)s""",
                   {"t": t, "s": sid, "h": current_hash})
    kbs = db.all_rows("SELECT id::text, name FROM rag.knowledge_bases WHERE chunking_strategy_id = %s AND tenant_id = %s",
                      (sid, t))
    srcs = db.all_rows("""SELECT s.id::text, s.name, kb.name AS kb_name, kb.id::text AS kb_id FROM rag.sources s
                          JOIN rag.knowledge_bases kb ON kb.id = s.knowledge_base_id
                          WHERE s.chunking_strategy_id = %s AND s.tenant_id = %s""", (sid, t))
    values = {"name": s["name"], "method": s["method"], "params": json.dumps(s["params"], indent=2),
              "description": s["description"] or "", "scope": "global" if s["is_global"] else "tenant",
              "is_default": s["is_default"]}
    return page(request, "strategy_form.html", values=values, sid=str(sid), strategy=s, usage=usage,
                kbs=kbs, srcs=srcs, params_hash=current_hash, form_err=None)


@router.post("/strategies/{sid}")
def strategy_update(request: Request, sid: UUID, name: str = Form(""), method: str = Form(...),
                    params: str = Form("{}"), description: str = Form(""), scope: str = Form("tenant"),
                    is_default: str | None = Form(None)):
    raw = {"name": name, "method": method, "params": params, "description": description,
           "scope": scope, "is_default": bool(is_default)}
    try:
        v = _read_strategy_form(name, method, params, description, scope, is_default)
    except FormError as exc:
        return _strategy_form(request, raw, str(exc), sid=str(sid), status_code=400)
    try:
        with db.tx() as conn:
            row = conn.execute("SELECT tenant_id FROM rag.chunking_strategies WHERE id = %s FOR UPDATE", (sid,)).fetchone()
            if not row:
                return redirect("/strategies", err="Strategy not found.")
            if v["is_default"]:
                conn.execute("""UPDATE rag.chunking_strategies SET is_default = false
                                WHERE coalesce(tenant_id, %s) = coalesce(%s::uuid, %s) AND is_default AND id <> %s""",
                             (ZERO, row["tenant_id"], ZERO, sid))
            conn.execute("""UPDATE rag.chunking_strategies
                            SET name = %s, method = %s, params = %s, description = %s, is_default = %s
                            WHERE id = %s""",
                         (v["name"], method, Jsonb(v["parsed"]), v["description"] or None, v["is_default"], sid))
            bump_kbs_using_strategy(conn, str(sid))
    except psycopg.errors.UniqueViolation:
        return _strategy_form(request, raw, f"A strategy named '{v['name']}' already exists here.",
                              sid=str(sid), status_code=400)
    return redirect(f"/strategies/{sid}", msg="Saved. Documents chunked with the old settings are now marked "
                                              "out of date; use Re-chunk to apply the change.")


@router.post("/strategies/{sid}/delete")
def strategy_delete(request: Request, sid: UUID):
    with db.tx() as conn:
        s = conn.execute("""SELECT name, is_default,
                                   (SELECT count(*) FROM rag.knowledge_bases WHERE chunking_strategy_id = %(s)s) +
                                   (SELECT count(*) FROM rag.sources WHERE chunking_strategy_id = %(s)s) AS used
                            FROM rag.chunking_strategies WHERE id = %(s)s""", {"s": sid}).fetchone()
        if not s:
            return redirect("/strategies", err="Strategy not found.")
        if s["is_default"]:
            return redirect(f"/strategies/{sid}", err="Make another strategy the default before deleting this one.")
        if s["used"]:
            return redirect(f"/strategies/{sid}", err="This strategy is used by knowledge bases or sources. "
                                                      "Assign them another strategy first.")
        conn.execute("DELETE FROM rag.chunking_strategies WHERE id = %s", (sid,))
    return redirect("/strategies", msg=f"Deleted strategy '{s['name']}'.")


@router.post("/strategies/{sid}/rechunk")
def strategy_rechunk(request: Request, sid: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        n = queue_chunk_jobs(conn, t, "rag.effective_chunking_strategy(d.id) = %(s)s", {"s": sid}, "strategy_changed")
    if n:
        cache.notify_jobs(t, "chunk", n)
    return redirect(f"/strategies/{sid}", msg=f"Queued {n} re-chunk job(s)." if n else
                    "No documents needed a new re-chunk job (none use this strategy, or jobs are already pending).")
