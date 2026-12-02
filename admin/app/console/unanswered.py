"""Unanswered questions (change 0005)."""
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import db, gaps
from .common import page, redirect, tenant_of

router = APIRouter()


@router.get("/gaps", response_class=HTMLResponse)
def gaps_page(request: Request, days: int = 30, kb: str = "", reason: str = "", decided: str = ""):
    t = tenant_of(request)
    days = days if days in gaps.PERIODS else 30
    kbs = db.all_rows("SELECT id::text, name FROM rag.knowledge_bases WHERE tenant_id = %s ORDER BY name", (t,))
    kb = kb if kb in {k["id"] for k in kbs} else ""
    reason = reason if reason in gaps.REASONS else ""
    rows = gaps.report(t, days, kb or None, reason or None, include_decided=bool(decided))
    return page(request, "gaps.html", rows=rows, kbs=kbs, days=days, kb=kb, reason=reason, decided=bool(decided),
                periods=gaps.PERIODS, reasons=gaps.REASONS, weak=gaps.WEAK_RERANK)


@router.post("/gaps/decide")
def gaps_decide(request: Request, kb_id: str = Form(...), key: str = Form(...), status: str = Form(...),
                back: str = Form("/gaps")):
    try:
        gaps.decide(tenant_of(request), kb_id, key, status, request.session.get("user"))
    except ValueError as exc:
        return redirect("/gaps", err=str(exc))
    back = back if back.startswith("/gaps") else "/gaps"
    done = {"resolved": "Marked resolved. It comes back if someone asks it again.",
            "ignored": "Ignored. It won't show again.", "reopen": "Back on the list."}[status]
    return redirect(back, msg=done)
