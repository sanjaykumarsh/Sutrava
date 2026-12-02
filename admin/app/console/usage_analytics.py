"""Usage analytics (change 0010)."""
from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from .. import db, evals, usage
from .common import page, redirect, tenant_of

router = APIRouter()


def _usage_args(request: Request, days: int, kb: str):
    t = tenant_of(request)
    kbs = db.all_rows("SELECT id::text, name FROM rag.knowledge_bases WHERE tenant_id = %s ORDER BY name", (t,))
    return t, (days if days in usage.PERIODS else 30), (kb if kb in {k["id"] for k in kbs} else ""), kbs


@router.get("/usage", response_class=HTMLResponse)
def usage_page(request: Request, days: int = 30, kb: str = "", evals: str = ""):
    t, days, kb, kbs = _usage_args(request, days, kb)
    rep = usage.report(t, days, kb or None, include_eval=bool(evals))
    return page(request, "usage.html", u=rep, kbs=kbs, days=days, kb=kb, evals=bool(evals),
                periods=usage.PERIODS, prices=usage.prices(), budget=usage.cloud_budget(t))


@router.get("/usage.csv")
def usage_csv(request: Request, section: str, days: int = 30, kb: str = "", evals: str = ""):
    if section not in usage.SECTIONS:
        raise HTTPException(404, "Unknown section")
    t, days, kb, _ = _usage_args(request, days, kb)
    text = usage.csv_section(usage.report(t, days, kb or None, include_eval=bool(evals)), section)
    return Response(text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="usage-{section}-{days}d.csv"'})


@router.post("/usage/prices")
def usage_prices(request: Request, model: str = Form(...), input_per_million: float = Form(...),
                 output_per_million: float = Form(...)):
    try:
        usage.set_price(model, input_per_million, output_per_million, request.session.get("user"))
    except ValueError as exc:
        return redirect("/usage#cost", err=str(exc))
    return redirect("/usage#cost", msg=f"Price saved for {model.strip()}.")
