"""RAG platform admin console.

Server-rendered (FastAPI + Jinja2 + htmx). Manages tenants, knowledge bases, sources,
chunking strategies (with live preview), embedding models, documents (upload to MinIO),
ingestion jobs, the Redis cache and the audit log.
"""
import logging
import os
from contextlib import asynccontextmanager
from urllib.parse import quote

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from starlette.concurrency import run_in_threadpool

from . import accounts, db, storage
from .config import settings
from .security_headers import SecurityHeaders
from .console.common import BASE, forbidden, log
from .console import (
    auth, dashboard, data_retention, spreadsheet_tables, usage_analytics, unanswered, graph_wiki, wiki_review, users,
    groups, backups, tenants, strategies, preview, knowledge_bases, documents, models, permissions, api_keys,
    help_pages, search_page, jobs, prompts, cache_audit, evaluations, security
)


logging.basicConfig(level=logging.INFO)


if not settings.session_secret:
    raise RuntimeError("ADMIN_SESSION_SECRET must be set for the admin console")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.open_pool()
    created = accounts.bootstrap_admin()
    if created:
        log.warning("created the first admin account '%s' from ADMIN_USER / ADMIN_PASSWORD", created)
    if not storage.ensure_bucket():
        log.error("MinIO bucket %s is not available; uploads will fail", storage.BUCKET)
    yield
    db.close_pool()


# no auto-generated docs for the console: its Swagger page would load from a CDN (change 0018); the API has its own
app = FastAPI(title="Sutrava admin console", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(SecurityHeaders)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


OPEN_PATHS = ("/login", "/static", "/health")
PASSWORD_PATHS = ("/account/password", "/logout")


# pages that manage the platform itself, not one tenant (change 0014): platform admins only
PLATFORM_PATHS = ("/tenants", "/models", "/backups", "/switch-tenant", "/usage/prices", "/api/docs", "/openapi.json")


def is_platform_path(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in PLATFORM_PATHS)


def _to_login(request: Request) -> Response:
    if request.headers.get("HX-Request"):
        return Response(status_code=401, headers={"HX-Redirect": "/login"})
    return RedirectResponse(f"/login?next={quote(request.url.path)}", status_code=303)


@app.middleware("http")
async def require_login(request: Request, call_next):
    """Every console request: a signed-in, active admin whose sessions haven't been ended."""
    path = request.url.path
    if path.startswith(OPEN_PATHS):
        return await call_next(request)
    user_id = request.session.get("user_id")
    state = await run_in_threadpool(accounts.still_valid, user_id, request.session.get("sv")) if user_id else None
    if not state or state["role"] != "admin":
        request.session.clear()
        return _to_login(request)
    if state["must_change_password"] and not path.startswith(PASSWORD_PATHS):
        return RedirectResponse("/account/password", status_code=303)
    platform = bool(state.get("is_platform_admin"))
    request.state.is_platform_admin = platform
    if not platform:
        # a tenant admin: always their own tenant, and the database itself keeps them inside it
        request.session["tenant_id"] = str(state["tenant_id"])
        if is_platform_path(path):
            return forbidden(request, "This page manages the whole platform. Ask a platform admin.")
    token = db.set_actor(f"user:{request.session['user']}")    # the audit log records who did it
    lock = None if platform else db.lock_to_tenant(state["tenant_id"])
    try:
        return await call_next(request)
    finally:
        if lock is not None:
            db.unlock_tenant(lock)
        db.reset_actor(token)


@app.exception_handler(psycopg.errors.InsufficientPrivilege)
async def no_privilege(request: Request, exc):
    """Row-level security refused a tenant admin's change (for example a platform-wide chunking strategy)."""
    log.info("refused for a tenant admin: %s", type(exc).__name__)
    return forbidden(request, "Your tenant admin account can't change this: it belongs to the whole platform.")


# Added after the auth middleware so it runs first (sessions must exist before the auth check)
app.add_middleware(SessionMiddleware, secret_key=settings.session_secret, same_site="strict",
                   https_only=False, max_age=8 * 3600, session_cookie="rag_admin")


UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
TRUSTED_ORIGINS = {o.strip().rstrip("/") for o in os.environ.get("ADMIN_TRUSTED_ORIGINS", "").split(",") if o.strip()}


def _origin_of(url: str) -> str | None:
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    return f"{parts.scheme}://{parts.netloc}".lower() if parts.scheme and parts.netloc else None


def same_origin(request: Request) -> bool:
    """A state-changing request must come from the console's own pages. SameSite=Strict cookies are not
    enough here: other apps on localhost (Langfuse on :3000) count as the same *site* as the console, so
    a form on one of their pages would carry the console cookie. Browsers send Origin (or at least
    Referer) on form posts; when they do, it must be this host. Requests with neither (curl, scripts)
    carry no browser cookies to abuse and are let through to the normal sign-in check."""
    # Browsers always label a request's relation to the page that sent it, even when the page strips
    # Origin and Referer (<meta name="referrer" content="no-referrer">); only same-origin or a typed URL pass.
    if request.headers.get("sec-fetch-site", "").lower() in ("cross-site", "same-site"):
        return False
    if request.headers.get("sec-fetch-site", "").lower() == "same-origin":
        return True        # set by the browser itself (pages can't forge it), even when Origin is "null"
    claimed = request.headers.get("origin")
    if claimed is None:
        referer = request.headers.get("referer")
        if referer is None:
            return True
        claimed = _origin_of(referer) or "invalid"
    claimed = claimed.rstrip("/").lower()
    host = (request.headers.get("host") or "").lower()
    return claimed in {f"http://{host}", f"https://{host}"} | {o.lower() for o in TRUSTED_ORIGINS}


# Added last, so it runs first: cross-site posts are refused before sessions or sign-in are looked at
@app.middleware("http")
async def block_cross_site_posts(request: Request, call_next):
    if request.method in UNSAFE_METHODS and not same_origin(request):
        log.warning("refused cross-site %s %s (Origin %s, Referer %s)", request.method, request.url.path,
                    request.headers.get("origin"), request.headers.get("referer"))
        return HTMLResponse("Refused: this request came from another site. Use the console's own pages.",
                            status_code=403)
    return await call_next(request)


# each section's pages, in the order main.py had them (FastAPI matches routes in this order)
for _section in (
    auth, dashboard, data_retention, spreadsheet_tables, usage_analytics, unanswered, graph_wiki, wiki_review, users,
    groups, backups, tenants, strategies, preview, knowledge_bases, documents, models, permissions, api_keys,
    help_pages, search_page, jobs, prompts, cache_audit, evaluations, security
):
    app.include_router(_section.router)
