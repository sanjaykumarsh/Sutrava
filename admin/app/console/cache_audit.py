"""Answer cache and audit log."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import cache, db
from .common import page, redirect, tenant_of

router = APIRouter()


@router.get("/cache", response_class=HTMLResponse)
def cache_page(request: Request):
    t = tenant_of(request)
    pg_cache = db.one("SELECT count(*) AS n, count(*) FILTER (WHERE expires_at < now()) AS expired "
                      "FROM rag.query_cache WHERE tenant_id = %s", (t,))
    return page(request, "cache.html", info=cache.info(), keys=cache.list_keys(), pg_cache=pg_cache)


@router.post("/cache/flush")
def cache_flush(request: Request):
    t = tenant_of(request)
    n_redis = cache.flush_query_cache(t)
    with db.tx() as conn:
        n_pg = conn.execute("DELETE FROM rag.query_cache WHERE tenant_id = %s", (t,)).rowcount
        kbs = conn.execute("SELECT id FROM rag.knowledge_bases WHERE tenant_id = %s", (t,)).fetchall()
    for kb in kbs:  # bumping the version also invalidates answers cached by any API instance
        cache.bump_config_version(kb["id"])
    return redirect("/cache", msg=f"Removed {n_redis} Redis and {n_pg} PostgreSQL cache entries; "
                                  f"bumped config version for {len(kbs)} knowledge base(s).")
