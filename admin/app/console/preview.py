"""Chunking preview."""
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import chunkers, db, langfuse, storage
from .common import FormError, opt_uuid, page, parse_json, strategies_for, templates, tenant_of

router = APIRouter()


@router.get("/preview", response_class=HTMLResponse)
def preview_page(request: Request, strategy_id: str | None = None, document_id: str | None = None,
                 compare_id: str | None = None):
    t = tenant_of(request)
    docs = db.all_rows("""
        SELECT d.id::text, coalesce(d.title, d.external_id) AS title, d.mime_type, d.external_id, v.byte_size
        FROM rag.documents d JOIN rag.document_versions v ON v.id = d.current_version_id
        WHERE d.tenant_id = %s AND d.status <> 'deleted' ORDER BY d.updated_at DESC LIMIT 200""", (t,))
    docs = [d for d in docs if storage.is_text(d["external_id"], d["mime_type"])]
    return page(request, "preview.html", strategies=strategies_for(t), docs=docs,
                selected={"a": strategy_id, "b": compare_id, "doc": document_id})


def _resolve_strategy(choice: str, method: str, params: str) -> tuple[str, str, dict]:
    if choice == "custom":
        if method not in chunkers.METHODS:
            raise FormError(f"Unknown method '{method}'.")
        return "Custom settings", method, parse_json(params, "Custom parameters")
    row = db.one("SELECT name, method, params FROM rag.chunking_strategies WHERE id = %s", (opt_uuid(choice),))
    if not row:
        raise FormError("Strategy not found.")
    return row["name"], row["method"], row["params"]


@router.post("/preview/run", response_class=HTMLResponse)
def preview_run(request: Request, text: str = Form(""), document_id: str = Form(""),
                a_strategy: str = Form(...), a_method: str = Form("structure"), a_params: str = Form("{}"),
                b_strategy: str = Form(""), b_method: str = Form("structure"), b_params: str = Form("{}")):
    t = tenant_of(request)
    ctx: dict = {"results": [], "error": None, "source": None}
    try:
        title = filename = None
        if document_id:
            doc = db.one("""
                SELECT coalesce(d.title, d.external_id) AS title, d.external_id, d.mime_type, v.storage_uri
                FROM rag.documents d JOIN rag.document_versions v ON v.id = d.current_version_id
                WHERE d.id = %s AND d.tenant_id = %s""", (opt_uuid(document_id), t))
            if not doc:
                raise FormError("Document not found.")
            if not storage.is_text(doc["external_id"], doc["mime_type"]):
                raise FormError("Only text-based files can be previewed until the parser worker exists.")
            text = storage.get(storage.key_from_uri(doc["storage_uri"]), max_bytes=2_000_000).decode("utf-8", "replace")
            title, filename = doc["title"], doc["external_id"]
            ctx["source"] = f"{doc['title']} (from MinIO, {len(text):,} characters)"
        if not text.strip():
            raise FormError("Paste some text or choose a document to preview.")
        runs = [(a_strategy, a_method, a_params)]
        if b_strategy:
            runs.append((b_strategy, b_method, b_params))
        for choice, method, params in runs:
            label, m, p = _resolve_strategy(choice, method, params)
            result = chunkers.chunk_text(m, p, text, title=title, filename=filename)
            ctx["results"].append({"label": label, "method": result.method, "result": result,
                                   "stats": result.stats, "shown": result.chunks[:300]})
    except (FormError, ValueError) as exc:
        ctx["error"] = str(exc)
    if ctx["results"]:
        ctx["trace_id"] = langfuse.trace(
            "chunking-preview", tags=["admin", "chunking"], user_id=request.session.get("user"),
            input={"source": ctx["source"] or "pasted text", "characters": len(text),
                   "strategies": [{"label": r["label"], "method": r["method"], "params": r["result"].params}
                                  for r in ctx["results"]]},
            output=[{"label": r["label"], **r["stats"], "warnings": r["result"].warnings,
                     "auto_decision": ({k: v for k, v in r["result"].decision.items() if k != "signals"}
                                       if r["result"].decision else None)} for r in ctx["results"]],
            metadata={"tenant_id": t})
    return templates.TemplateResponse(request, "_preview_results.html", ctx)
