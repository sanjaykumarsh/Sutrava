"""The search test page."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import db, embeddings, langfuse, search
from .common import page, redirect, tenant_of

router = APIRouter()


@router.get("/search", response_class=HTMLResponse)
def search_page(request: Request, kb_id: str | None = None, q: str = "", k: int = 8, force_local: bool = False):
    t = tenant_of(request)
    kbs = db.all_rows("SELECT id::text, name FROM rag.knowledge_bases WHERE tenant_id = %s ORDER BY name", (t,))
    outcome, error = None, None
    kb_id = kb_id or (kbs[0]["id"] if kbs else None)
    if q.strip() and kb_id:
        if not any(kb["id"] == kb_id for kb in kbs):
            return redirect("/search", err="Knowledge base not found in this tenant.")
        try:
            outcome = search.search(kb_id, q.strip(), k=max(1, min(k, 50)), force_fallback=force_local)
            langfuse.trace("admin-search", input={"query": q, "kb_id": kb_id, "force_local": force_local},
                           output={"model": outcome["model"], "models_used": outcome["models_used"],
                                   "fallback_reason": outcome["fallback_reason"],
                                   "results": [str(r["chunk_id"]) for r in outcome["results"]]},
                           metadata={"tenant_id": t, "ms": outcome["ms"]}, tags=["admin", "search"],
                           user_id=request.session.get("user"))
        except embeddings.EmbeddingError as exc:
            error = f"Embedding failed: {exc}"
    return page(request, "search.html", kbs=kbs, kb_id=kb_id, q=q, k=k, force_local=force_local,
                outcome=outcome, search_error=error)
