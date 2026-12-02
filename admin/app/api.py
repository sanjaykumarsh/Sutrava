"""RAG query API.

Run:  uvicorn app.api:app      (the 'api' service in docker-compose.yml, port 5530)
Docs: Swagger UI at /docs, the OpenAPI schema at /openapi.json (descriptions and models in api_docs.py).

Authentication: "Authorization: Bearer <api key>" (create keys in the admin console). Every request
runs as rag_app inside the key's tenant and user context, so row-level security limits search
and conversations to what that user may see.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import threading

import jinja2
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pathlib import Path

from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import a2ui, accounts
from . import api_docs as docs
from .security_headers import SecurityHeaders
from . import answer as answer_mod
from . import cache, chunkers, db, filters, ingest, langfuse, search, storage
from . import mcp_server
from starlette.routing import Route

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.api")

# The API's own database role (rag_app). Inside the api container this is DATABASE_URL; the console
# container also gets API_DATABASE_URL so the tests can exercise the API with real permissions.
API_DATABASE_URL = os.environ.get("API_DATABASE_URL") or os.environ["DATABASE_URL"]
# Ingestion endpoints write documents, so they use the tenant-isolated rag_ingest role instead.
INGEST_DATABASE_URL = os.environ.get("INGEST_DATABASE_URL", "")
RATE_PER_MINUTE = int(os.environ.get("API_RATE_PER_MINUTE", "30"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.open_pool(API_DATABASE_URL)
    if INGEST_DATABASE_URL:
        db.open_pool(INGEST_DATABASE_URL)
    async with mcp_endpoint.running():     # change 0026: the MCP session manager
        yield
    db.close_pool(API_DATABASE_URL)
    if INGEST_DATABASE_URL:
        db.close_pool(INGEST_DATABASE_URL)


app = FastAPI(title="RAG Platform API", version="1.0", lifespan=lifespan, description=docs.DESCRIPTION,
              openapi_tags=docs.TAGS, docs_url=None, redoc_url=None)   # Swagger UI is served below, from the image
app.add_middleware(SecurityHeaders)


# --------------------------------------------------------------------------- auth

class Caller(BaseModel):
    key_id: str                       # an API key id, or "session:<user id>" for people signed in
    tenant_id: str
    user_key: str
    scopes: list[str] = ["query"]
    display_name: str | None = None


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


SESSION_COOKIE = "rag_chat"
CSRF_HEADER = "x-requested-with"     # cookie-authenticated requests must send "X-Requested-With: rag-chat"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


# auto_error=False: without a Bearer header the chat page's session cookie is tried instead
bearer = HTTPBearer(auto_error=False, scheme_name=docs.SECURITY_SCHEME, bearerFormat="rag_…",
                    description=docs.SECURITY_DESCRIPTION)


def authenticate_key(token: str) -> Caller:
    """The caller an API key acts as. Raises 401 for an unknown, expired or revoked key."""
    with _anonymous() as conn:
        row = conn.execute("SELECT * FROM rag.authenticate_api_key(%s)", (hash_key(token.strip()),)).fetchone()
    if not row:
        raise HTTPException(401, "Invalid, expired or revoked API key")
    return Caller(key_id=str(row["key_id"]), tenant_id=str(row["tenant_id"]), user_key=row["principal_key"],
                  scopes=list(row["scopes"]))


def rate_limit(who: Caller) -> None:
    """At most API_RATE_PER_MINUTE requests a minute per user (REST and MCP together). Raises 429."""
    try:
        bucket = f"rag:ratelimit:{who.tenant_id}:{who.user_key}"
        count = cache.r.incr(bucket)
        if count == 1:
            cache.r.expire(bucket, 60)
        if count > RATE_PER_MINUTE:
            raise HTTPException(429, f"Rate limit: {RATE_PER_MINUTE} requests per minute")
    except HTTPException:
        raise
    except Exception:   # Redis down: don't block requests
        pass


def caller(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Caller:
    """Programs authenticate with an API key; people with the chat page's session cookie."""
    if credentials:
        who = authenticate_key(credentials.credentials)
    else:
        user = accounts.load_session(request.cookies.get(SESSION_COOKIE))
        if not user:
            raise HTTPException(401, "Sign in, or send an API key as: Authorization: Bearer <key>")
        # a cookie is sent automatically by the browser, so require a header other sites can't add
        if request.method not in SAFE_METHODS and request.headers.get(CSRF_HEADER) != "rag-chat":
            raise HTTPException(403, "Missing X-Requested-With header")
        if user.must_change_password and not request.url.path.startswith("/auth/"):
            raise HTTPException(403, "Choose a new password first")
        who = Caller(key_id=f"session:{user.user_id}", tenant_id=user.tenant_id, user_key=user.principal_key,
                     scopes=["query"], display_name=user.display_name or user.username)
    rate_limit(who)
    return who


def query_scope(who: Caller = Depends(caller)) -> Caller:
    if "query" not in who.scopes:
        raise HTTPException(403, "This API key can't ask questions (it lacks the 'query' scope)")
    return who


def ingest_scope(who: Caller = Depends(caller)) -> Caller:
    if "ingest" not in who.scopes:
        raise HTTPException(403, "This API key can't add or remove documents (it lacks the 'ingest' scope)")
    if not INGEST_DATABASE_URL:
        raise HTTPException(503, "Ingestion isn't configured on this server (INGEST_DATABASE_URL)")
    return who


def _anonymous():
    """A connection on the API pool with no user context (only the key check runs here)."""
    return db.open_pool(API_DATABASE_URL).connection()


def _resolve_kb(ref: str) -> dict:
    """Knowledge base by slug or id, within the caller's tenant (row-level security)."""
    import uuid as _uuid
    try:
        _uuid.UUID(ref)
        row = db.one("SELECT * FROM rag.knowledge_bases WHERE id = %s", (ref,))
    except ValueError:
        row = db.one("SELECT * FROM rag.knowledge_bases WHERE slug = %s", (ref,))
    if not row:
        raise HTTPException(404, f"Knowledge base '{ref}' not found")
    row["id"] = str(row["id"])
    return row


def _ctx(who: Caller, scope: dict | None = None):
    return db.request_context(who.tenant_id, who.user_key, API_DATABASE_URL, scope=scope)


def _scope_for(kb_id: str, filter_ref: str | None, folders: list[str] | None, tags: list[str] | None) -> dict | None:
    """The search scope of a request (change 0027): one of the caller's saved filters, or folders and tags."""
    try:
        return filters.resolve(kb_id, filter_ref, folders, tags)
    except LookupError:
        raise HTTPException(404, f"Filter '{filter_ref}' not found")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


# change 0026: AI tools connect over MCP with an API key (never the session cookie). Row-level security limits
# MCP requests to public-access documents the knowledge base lets cloud models read (mcp_server.py).
mcp_endpoint = mcp_server.Endpoint(authenticate_key, rate_limit, _resolve_kb, API_DATABASE_URL)
app.router.routes.append(Route("/mcp", endpoint=mcp_endpoint, methods=["GET", "POST", "DELETE"],
                               include_in_schema=False))


# --------------------------------------------------------------------------- models

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    knowledge_base: str = Field(description="Knowledge base slug or id, e.g. 'default'")
    conversation_id: str | None = Field(default=None, description="Continue a conversation")
    k: int = Field(default=6, ge=1, le=20, description="Sources to retrieve")
    stream: bool = Field(default=False, description="Stream the answer as server-sent events")
    format: Literal["json", "a2ui"] = Field(default="json", description=docs.FORMAT_FIELD)
    filter: str | None = Field(default=None, max_length=200, description=docs.FILTER_FIELD)
    folders: list[str] | None = Field(default=None, max_length=50, description=docs.FOLDERS_FIELD)
    tags: list[str] | None = Field(default=None, max_length=50, description=docs.TAGS_FIELD)


class A2uiAction(BaseModel):
    name: str = Field(max_length=100)
    surfaceId: str = Field(max_length=200)
    sourceComponentId: str = Field(max_length=200)
    timestamp: str = Field(max_length=60)
    context: dict = Field(description="The button's context, with data bindings resolved")
    userMessage: str | None = Field(default=None, max_length=1000)
    metadata: dict | None = None


class A2uiEvent(BaseModel):
    """A renderer-to-agent message of A2UI 1.0: exactly one of `action` or `error`."""
    version: Literal["1.0"]
    action: A2uiAction | None = None
    error: dict | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    knowledge_base: str
    k: int = Field(default=8, ge=1, le=50)
    filter: str | None = Field(default=None, max_length=200, description=docs.FILTER_FIELD)
    folders: list[str] | None = Field(default=None, max_length=50, description=docs.FOLDERS_FIELD)
    tags: list[str] | None = Field(default=None, max_length=50, description=docs.TAGS_FIELD)


class FilterRequest(BaseModel):
    knowledge_base: str = Field(description="Knowledge base slug or id")
    name: str = Field(max_length=200, description="1 to 80 characters, unique among your filters here")
    folders: list[str] = Field(default=[], max_length=50, description="Folders, as shown on the knowledge base page")
    tags: list[str] = Field(default=[], max_length=50, description="Document tags")


class FilterUpdate(BaseModel):
    name: str = Field(max_length=200)
    folders: list[str] = Field(default=[], max_length=50)
    tags: list[str] = Field(default=[], max_length=50)


class FeedbackRequest(BaseModel):
    rating: Literal[-1, 1]
    reason: Literal["wrong", "incomplete", "bad_citation", "outdated", "not_relevant", "other"] | None = None
    comment: str | None = Field(default=None, max_length=2000)


# --------------------------------------------------------------------------- endpoints

@app.get("/health", tags=["System"], summary="Is the API up and the database reachable?",
         responses={503: docs.error("The database is unreachable", "database unavailable: …")})
def health():
    try:
        with _anonymous() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(503, f"database unavailable: {exc}")


@app.get("/v1/me", tags=["Account"], summary="Who this key acts as: user, groups and scopes",
         responses=docs.AUTHED)
def me(who: Caller = Depends(caller)):
    with _ctx(who):
        groups = db.one("SELECT rag.resolve_principal_keys(%s) AS k", (who.user_key,))["k"]
    return {"tenant_id": who.tenant_id, "user": who.user_key, "access": groups, "scopes": who.scopes,
            "display_name": who.display_name, "signed_in_with": "session" if who.key_id.startswith("session:") else "api_key"}


# --------------------------------------------------------------------------- sign-in (chat page)

class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=500)


class PasswordRequest(BaseModel):
    current: str = Field(min_length=1, max_length=500)
    new: str = Field(min_length=1, max_length=500)


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(SESSION_COOKIE, token, max_age=accounts.SESSION_HOURS * 3600, httponly=True,
                        samesite="strict", secure=os.environ.get("COOKIE_SECURE", "false") == "true", path="/")


def _require_csrf(request: Request) -> None:
    if request.headers.get(CSRF_HEADER) != "rag-chat":
        raise HTTPException(403, "Missing X-Requested-With header")


@app.post("/auth/login", tags=["Chat sign-in"], summary="Sign in with a username and password (sets a session cookie)")
def login(req: LoginRequest, request: Request):
    _require_csrf(request)
    try:
        user = accounts.authenticate(req.username, req.password, request.client.host if request.client else "unknown")
    except accounts.LoginError as exc:
        raise HTTPException(401, str(exc))
    response = JSONResponse({"user": user.principal_key, "display_name": user.display_name or user.username,
                             "must_change_password": user.must_change_password})
    _set_session_cookie(response, accounts.create_session(user))
    return response


@app.post("/auth/logout", tags=["Chat sign-in"], summary="Sign out of this browser")
def logout(request: Request):
    _require_csrf(request)
    accounts.end_session(request.cookies.get(SESSION_COOKIE))
    response = JSONResponse({"status": "signed out"})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


@app.post("/auth/password", tags=["Chat sign-in"], summary="Change your password (ends your other sessions)")
def change_password(req: PasswordRequest, request: Request):
    _require_csrf(request)
    token = request.cookies.get(SESSION_COOKIE)
    user = accounts.load_session(token)
    if not user:
        raise HTTPException(401, "Sign in first")
    try:
        version = accounts.change_own_password(user, req.current, req.new,
                                               request.client.host if request.client else "unknown")
    except accounts.LoginError as exc:
        raise HTTPException(400, str(exc))
    accounts.end_session(token)
    user.session_version, user.must_change_password = version, False
    response = JSONResponse({"status": "password changed"})
    _set_session_cookie(response, accounts.create_session(user))
    return response


@app.get("/v1/knowledge-bases", tags=["Account"], summary="Knowledge bases this key can see, with document counts",
         responses=docs.AUTHED)
def knowledge_bases(who: Caller = Depends(caller)):
    with _ctx(who):
        return db.all_rows("""SELECT kb.id::text, kb.slug, kb.name, kb.description,
                                     (SELECT count(*) FROM rag.documents d JOIN rag.sources s ON s.id = d.source_id
                                       WHERE d.knowledge_base_id = kb.id AND d.status = 'active'
                                         AND s.kind <> 'wiki') AS documents,
                                     (SELECT count(*) FROM rag.documents d JOIN rag.sources s ON s.id = d.source_id
                                       WHERE d.knowledge_base_id = kb.id AND d.status = 'active'
                                         AND s.kind = 'wiki') AS wiki_pages
                              FROM rag.knowledge_bases kb ORDER BY kb.name""")


@app.get("/v1/knowledge-bases/{knowledge_base}/folders", tags=["Saved filters"],
         summary="Folders and tags you can filter by in a knowledge base",
         responses={**docs.QUERY, **docs.E404_KB}, openapi_extra=docs.scope("query"))
def kb_folders(knowledge_base: str, who: Caller = Depends(query_scope)):
    """Every folder (with its parent folders) holding a document you may read, and those documents' tags. Wiki pages
    aren't included: a filter leaves them out."""
    with _ctx(who):
        kb = _resolve_kb(knowledge_base)
        return filters.folder_tree(kb["id"])


@app.get("/v1/filters", tags=["Saved filters"], summary="Your saved filters",
         responses=docs.QUERY, openapi_extra=docs.scope("query"))
def filters_list(knowledge_base: str | None = None, who: Caller = Depends(query_scope)):
    """Your own saved filters, optionally for one knowledge base. Nobody else sees them."""
    with _ctx(who):
        kb_id = _resolve_kb(knowledge_base)["id"] if knowledge_base else None
        return filters.list_filters(kb_id)


@app.post("/v1/filters", tags=["Saved filters"], summary="Save a filter (folders and/or tags)",
          responses={**docs.QUERY, **docs.E404_KB}, openapi_extra=docs.scope("query"))
def filters_create(req: FilterRequest, who: Caller = Depends(query_scope)):
    """A filter matches documents in any of its folders (subfolders included) and, if it has tags, with any of them.
    At most 50 filters per knowledge base, 50 folders and 50 tags each; names are 1 to 80 characters."""
    with _ctx(who):
        kb = _resolve_kb(req.knowledge_base)
        try:
            return filters.create(who.tenant_id, who.user_key, kb["id"], req.name, req.folders, req.tags)
        except ValueError as exc:
            raise HTTPException(422, str(exc))


@app.put("/v1/filters/{filter_id}", tags=["Saved filters"], summary="Change one of your filters",
         responses={**docs.QUERY, 404: docs.error("No such filter of yours", "Filter not found")},
         openapi_extra=docs.scope("query"))
def filters_update(filter_id: str, req: FilterUpdate, who: Caller = Depends(query_scope)):
    with _ctx(who):
        try:
            return filters.update(filter_id, req.name, req.folders, req.tags)
        except LookupError:
            raise HTTPException(404, "Filter not found")
        except ValueError as exc:
            raise HTTPException(422, str(exc))


@app.delete("/v1/filters/{filter_id}", tags=["Saved filters"], summary="Delete one of your filters",
            responses={**docs.QUERY, 404: docs.error("No such filter of yours", "Filter not found")},
            openapi_extra=docs.scope("query"))
def filters_delete(filter_id: str, who: Caller = Depends(query_scope)):
    with _ctx(who):
        if not filters.delete(filter_id):
            raise HTTPException(404, "Filter not found")
    return {"deleted": filter_id}


WIKI_READABLE = ("published", "stale")   # drafts and archived pages are not shown to readers


@app.get("/v1/wiki", tags=["Wiki"], summary="List the wiki pages of a knowledge base",
         responses={**docs.QUERY, **docs.E404_KB}, openapi_extra=docs.scope("query"))
def wiki_pages(knowledge_base: str, who: Caller = Depends(query_scope)):
    """Wiki pages of a knowledge base that the caller may read (row-level security on the page's acl).

    `page_type` is `entity` (a person, role, committee, event or policy) or `summary` (one document's summary,
    change 0022; summaries aren't used by search and chat unless the knowledge base turns that on). Pages held back because their sources don't support them aren't listed until an admin publishes
    them; a `stale` page is being rebuilt."""
    with _ctx(who):
        kb = _resolve_kb(knowledge_base)
        return db.all_rows("""SELECT id::text, title, page_type, status, classification, updated_at
                              FROM rag.wiki_pages WHERE knowledge_base_id = %s AND status = ANY(%s)
                              ORDER BY lower(title)""", (kb["id"], list(WIKI_READABLE)))


@app.get("/v1/wiki/{page_id}", tags=["Wiki"], summary="One wiki page with its sources and links",
         responses={**docs.QUERY, 404: docs.error("No such page, or the user may not read it", "Wiki page not found")},
         openapi_extra=docs.scope("query"))
def wiki_page(page_id: str, who: Caller = Depends(query_scope)):
    """One wiki page: its Markdown, the source documents and linked pages the caller can also read."""
    import uuid as _uuid
    try:
        _uuid.UUID(page_id)
    except ValueError:
        raise HTTPException(404, "Wiki page not found")
    with _ctx(who):
        page = db.one("""SELECT id::text, knowledge_base_id::text AS knowledge_base_id, title, page_type, status,
                                classification, content_md, updated_at
                         FROM rag.wiki_pages WHERE id = %s AND status = ANY(%s)""", (page_id, list(WIKI_READABLE)))
        if not page:   # missing and not permitted look the same
            raise HTTPException(404, "Wiki page not found")
        page["sources"] = db.all_rows(
            """SELECT d.id::text AS document_id, coalesce(d.title, d.external_id) AS name, d.external_id AS file,
                      count(*) AS passages
               FROM rag.wiki_page_sources s JOIN rag.chunks c ON c.id = s.chunk_id
               JOIN rag.documents d ON d.id = c.document_id
               WHERE s.page_id = %s GROUP BY d.id, d.title, d.external_id ORDER BY 2""", (page_id,))
        page["links"] = db.all_rows(
            """SELECT p.id::text, p.title, 'to' AS direction FROM rag.wiki_page_links l
                 JOIN rag.wiki_pages p ON p.id = l.to_page_id WHERE l.from_page_id = %(p)s AND p.status = ANY(%(s)s)
               UNION
               SELECT p.id::text, p.title, 'from' FROM rag.wiki_page_links l
                 JOIN rag.wiki_pages p ON p.id = l.from_page_id WHERE l.to_page_id = %(p)s AND p.status = ANY(%(s)s)
               ORDER BY 2""", {"p": page_id, "s": list(WIKI_READABLE)})
        return page


@app.post("/v1/search", tags=["Query"], summary="Hybrid search: the passages that best match a query",
          responses={**docs.QUERY, **docs.E404_KB}, openapi_extra=docs.scope("query"))
def search_endpoint(req: SearchRequest, who: Caller = Depends(query_scope)):
    """Vector and keyword search, fused. If the knowledge base has a knowledge graph, passages about the entities the
    question is about (matched by name or by meaning) and up to two relation steps away join in. A cross-encoder then
    reranks the candidates, reading the knowledge base's About text (whose documents these are) above each one when the
    question names the organisation.
    Only passages the caller may read are returned. `notes` says what was used. With `filter` (one of your saved
    filters) or `folders`/`tags`, only those documents are searched; `search_scope` says which."""
    with _ctx(who):
        kb = _resolve_kb(req.knowledge_base)
        scope = _scope_for(kb["id"], req.filter, req.folders, req.tags)
    with _ctx(who, scope):
        found = search.search(kb["id"], req.query, k=req.k)
    return {"model": found["model"], "fallback_reason": found["fallback_reason"], "notes": found["notes"],
            "search_scope": scope,
            "results": [{"chunk_id": str(r["chunk_id"]), "document_id": str(r["document_id"]),
                         "title": r.get("title"), "file": r.get("external_id"), "section": r.get("section_path"),
                         "page": r.get("page_start"), "score": r["score"], "also_in": r.get("also_in", []),
                         "content": r["content"]} for r in found["results"]]}


@app.post("/v1/chat", tags=["Query"], summary="Ask a question; get an answer with citations",
          description="With `stream: true` the answer arrives as server-sent events: `meta`, `model`, `delta`…, "
                      "then `done` (citations and message id) or `error`.",
          responses={**docs.QUERY, **docs.E404_KB}, openapi_extra=docs.scope("query"))
def chat(req: ChatRequest, who: Caller = Depends(query_scope)):
    if req.stream:
        # The whole answer runs on ONE thread (the user's security context lives in a context
        # variable, and the server would otherwise run each step on a different thread).
        events: queue.Queue = queue.Queue()

        def produce():
            try:
                with _ctx(who):
                    kb = _resolve_kb(req.knowledge_base)
                    scope = _scope_for(kb["id"], req.filter, req.folders, req.tags)
                with _ctx(who, scope):
                    surface = a2ui.AnswerSurface() if req.format == "a2ui" else None
                    for ev in answer_mod.answer(kb, req.question, who.user_key, who.tenant_id,
                                                req.conversation_id, req.k):
                        if surface:            # change 0040: each A2UI message is one `a2ui` event
                            for m in surface.feed(json.loads(json.dumps(ev, default=str))):
                                events.put(f"event: a2ui\ndata: {json.dumps(m)}\n\n")
                        else:
                            events.put(f"event: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n")
            except (HTTPException, LookupError) as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                events.put(f"event: error\ndata: {json.dumps({'message': detail})}\n\n")
            except Exception as exc:
                log.exception("streamed answer failed")
                events.put(f"event: error\ndata: {json.dumps({'message': f'Internal error: {type(exc).__name__}'})}\n\n")
            finally:
                events.put(None)

        threading.Thread(target=produce, daemon=True, name="answer-stream").start()

        def relay():
            while (item := events.get()) is not None:
                yield item

        return StreamingResponse(relay(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    with _ctx(who):
        kb = _resolve_kb(req.knowledge_base)
        scope = _scope_for(kb["id"], req.filter, req.folders, req.tags)
    with _ctx(who, scope):
        if req.format == "a2ui":
            try:
                messages, final = a2ui.answer_messages(
                    json.loads(json.dumps(ev, default=str))
                    for ev in answer_mod.answer(kb, req.question, who.user_key, who.tenant_id,
                                                req.conversation_id, req.k))
            except LookupError as exc:
                raise HTTPException(404, str(exc))
            return {"conversation_id": final.get("conversation_id"), "message_id": final.get("message_id"),
                    "messages": messages}
        try:
            final, text = {}, ""
            for ev in answer_mod.answer(kb, req.question, who.user_key, who.tenant_id, req.conversation_id, req.k):
                if ev["type"] == "delta":
                    text += ev["text"]
                elif ev["type"] == "done":
                    final = ev
        except LookupError as exc:
            raise HTTPException(404, str(exc))
    return {"answer": text, **final}


@app.get("/v1/conversations", tags=["Conversations"], summary="Recent conversations of this user",
         responses=docs.QUERY, openapi_extra=docs.scope("query"))
def conversations(who: Caller = Depends(query_scope), limit: int = 20):
    with _ctx(who):
        return db.all_rows("""SELECT c.id::text, c.title, c.created_at, c.updated_at, kb.slug AS knowledge_base,
                                     (SELECT count(*) FROM rag.messages m WHERE m.conversation_id = c.id) AS messages
                              FROM rag.conversations c LEFT JOIN rag.knowledge_bases kb ON kb.id = c.knowledge_base_id
                              WHERE NOT coalesce((c.metadata ->> 'eval')::boolean, false)   -- evaluation runs
                              ORDER BY c.updated_at DESC LIMIT %s""", (min(max(limit, 1), 100),))


@app.get("/v1/conversations/{conversation_id}", tags=["Conversations"],
         summary="One conversation with its messages and citations",
         responses={**docs.QUERY, 404: docs.error("No such conversation for this user", "Conversation not found")},
         openapi_extra=docs.scope("query"))
def conversation(conversation_id: str, who: Caller = Depends(query_scope)):
    _uuid_or_404(conversation_id, "Conversation not found")
    with _ctx(who):
        conv = db.one("SELECT id::text, title, created_at FROM rag.conversations WHERE id = %s", (conversation_id,))
        if not conv:
            raise HTTPException(404, "Conversation not found")
        # citations are re-read through row-level security, so a document the user lost access to
        # since the answer was given no longer shows its text
        msgs = db.all_rows("""
            SELECT m.id::text, m.role, m.content, m.model, m.privacy_mode, m.fallback_reason, m.created_at,
                   CASE WHEN m.flags -> 'sql' ->> 'status' = 'ok' THEN m.flags -> 'sql' END AS sql,
                   m.flags -> 'check' AS "check",
                   m.flags -> 'dlp' AS dlp,
                   m.flags ->> 'budget' AS budget,
                   m.flags -> 'search_scope' AS search_scope,
                   coalesce((SELECT json_agg(json_build_object(
                               'n', mc.rank, 'chunk_id', mc.chunk_id, 'document_id', d.id, 'file', d.external_id,
                               'title', d.title, 'section', array_to_string(ch.section_path, ' > '),
                               'page', ch.page_start, 'quote', coalesce(mc.quote, left(ch.content, 300))) ORDER BY mc.rank)
                             FROM rag.message_citations mc JOIN rag.chunks ch ON ch.id = mc.chunk_id
                               AND NOT ch.quarantined          -- quarantined since: its text isn't shown again
                             JOIN rag.documents d ON d.id = ch.document_id
                             WHERE mc.message_id = m.id), '[]') AS citations,
                   (SELECT rating FROM rag.feedback f WHERE f.message_id = m.id) AS rating
            FROM rag.messages m WHERE m.conversation_id = %s ORDER BY m.created_at""", (conversation_id,))
    return {**conv, "messages": msgs}


def _uuid_or_404(value: str, message: str) -> None:
    import uuid as _uuid
    try:
        _uuid.UUID(value)
    except ValueError:
        raise HTTPException(404, message)


@app.get("/v1/documents/{doc_id}/file", tags=["Citations"], summary="Download a cited document's original file",
         responses={**docs.QUERY, **docs.E404_DOC, 200: {"description": "The original file",
                                                         "content": {"application/octet-stream": {}}}},
         openapi_extra=docs.scope("query"))
def document_file(doc_id: str, who: Caller = Depends(query_scope)):
    """Only works for documents the key's user may see (row-level security on documents)."""
    _uuid_or_404(doc_id, "Document not found")
    with _ctx(who):
        row = db.one("""SELECT d.external_id, d.mime_type, v.storage_uri FROM rag.documents d
                        JOIN rag.document_versions v ON v.id = d.current_version_id
                        WHERE d.id = %s AND d.status <> 'deleted'""", (doc_id,))
    if not row:
        raise HTTPException(404, "Document not found")
    filename = row["external_id"].rsplit("/", 1)[-1].replace('"', "")
    return Response(storage.get(storage.key_from_uri(row["storage_uri"])),
                    media_type=row["mime_type"] or "application/octet-stream",
                    headers={"Content-Disposition": f'inline; filename="{filename}"'})


TEXT_LIMIT = 2_000_000


@app.get("/v1/documents/{doc_id}/text", tags=["Citations"],
         summary="A document's parsed text, with where a cited passage sits",
         responses={**docs.QUERY, **docs.E404_DOC}, openapi_extra=docs.scope("query"))
def document_text(doc_id: str, chunk: str | None = None, who: Caller = Depends(query_scope)):
    """For the citation viewer (change 0008). Row-level security decides both the document and the passage."""
    _uuid_or_404(doc_id, "Document not found")
    if chunk:
        _uuid_or_404(chunk, "Passage not found")
    with _ctx(who):
        row = db.one("""SELECT d.external_id, d.title, d.mime_type, v.parsed_uri, v.page_count FROM rag.documents d
                        JOIN rag.document_versions v ON v.id = d.current_version_id
                        WHERE d.id = %s AND d.status <> 'deleted'""", (doc_id,))
        passage = db.one("""SELECT content, page_start, page_end FROM rag.chunks
                            WHERE id = %s AND document_id = %s""", (chunk, doc_id)) if chunk else None
    if not row or not row["parsed_uri"]:
        raise HTTPException(404, "Document not found")
    text = storage.get(storage.key_from_uri(row["parsed_uri"])).decode("utf-8", "replace")[:TEXT_LIMIT]
    span = chunkers.locate_span(text, passage["content"]) if passage else None
    return {"file": row["external_id"], "title": row["title"], "mime_type": row["mime_type"],
            "pages": row["page_count"], "text": text, "span": list(span) if span else None,
            "page": passage["page_start"] if passage else None,
            "passage": passage["content"][:600] if passage else None}


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/chat")


@app.get("/chat", include_in_schema=False)
def chat_page():
    return FileResponse(Path(__file__).parent / "static" / "chat.html", media_type="text/html",
                        headers={"Cache-Control": "no-cache"})


# The user guide (change 0014), shared with the console's Help pages. Public like /chat: it holds no data.
_help_templates = jinja2.Environment(loader=jinja2.FileSystemLoader(Path(__file__).parent / "templates"),
                                     autoescape=True)


@app.get("/help", include_in_schema=False)
def help_page():
    html = _help_templates.get_template("help/user_page.html").render(chat_url="/chat")
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


@app.get("/docs", include_in_schema=False)
def swagger_ui():
    """Swagger UI for /openapi.json. Its script and stylesheet are pinned and built into the image
    (swagger-ui-dist in admin/css/package.json, copied by admin/Dockerfile), so nothing loads from a CDN."""
    page = get_swagger_ui_html(
        openapi_url=app.openapi_url, title=f"{app.title} · Swagger UI",
        swagger_js_url="/static/dist/swagger-ui/swagger-ui-bundle.js",
        swagger_css_url="/static/dist/swagger-ui/swagger-ui.css",
        swagger_favicon_url="/static/dist/swagger-ui/favicon-32x32.png",
        swagger_ui_parameters={"docExpansion": "list", "displayRequestDuration": True,
                               "persistAuthorization": False, "filter": True})
    # Swagger UI's theme is light only and leaves the page background transparent, so a dark
    # browser canvas would show through behind its dark text
    html = page.body.decode().replace("</head>", "<style>html{color-scheme:light;background:#fff}</style></head>", 1)
    return HTMLResponse(html)


# The chat page shares the console's font and icon sprite, built into the image (admin/Dockerfile).
# Swagger UI's assets live there too.
app.mount("/static/dist", StaticFiles(directory=Path(__file__).parent / "static" / "dist", check_dir=False),
          name="static-dist")


@app.post("/v1/messages/{message_id}/feedback", tags=["Conversations"], summary="Rate an answer up or down",
          responses={**docs.QUERY, 404: docs.error("No such answer for this user", "Message not found")},
          openapi_extra=docs.scope("query"))
def feedback(message_id: str, req: FeedbackRequest, who: Caller = Depends(query_scope)):
    _uuid_or_404(message_id, "Message not found")
    return _save_feedback(who, message_id, req)


def _save_feedback(who: Caller, message_id: str, req: FeedbackRequest) -> dict:
    with _ctx(who):
        msg = db.one("SELECT id, trace_id FROM rag.messages WHERE id = %s AND role = 'assistant'", (message_id,))
        if not msg:
            raise HTTPException(404, "Message not found")
        db.one("""INSERT INTO rag.feedback (tenant_id, message_id, principal_key, rating, reason, comment)
                  VALUES (%s, %s, %s, %s, %s, %s)
                  ON CONFLICT (message_id, principal_key) DO UPDATE
                  SET rating = EXCLUDED.rating, reason = EXCLUDED.reason, comment = EXCLUDED.comment
                  RETURNING id""", (who.tenant_id, message_id, who.user_key, req.rating, req.reason, req.comment))
    if msg["trace_id"]:
        langfuse.score(msg["trace_id"], "user-feedback", req.rating, req.comment or req.reason)
    return {"status": "saved"}


@app.post("/v1/a2ui/actions", tags=["A2UI"], summary="Send a button press from an A2UI answer back to Sutrava",
          description=docs.A2UI_ACTIONS,
          responses={**docs.QUERY, 400: docs.error("Not an action Sutrava's answers offer", "Unknown action"),
                     404: docs.error("No such answer or source for this user", "Message not found")},
          openapi_extra=docs.scope("query"))
def a2ui_actions(req: A2uiEvent, who: Caller = Depends(query_scope)):
    """Change 0040. Row-level security decides, as for the matching REST endpoints, what may be rated or read."""
    if (req.action is None) == (req.error is None):
        raise HTTPException(422, "Send exactly one of action or error")
    if req.error is not None:
        # the renderer could not draw something: log the code only (messages may quote answer text)
        log.warning("A2UI renderer error %s on %s", str(req.error.get("code"))[:60],
                    str(req.error.get("surfaceId") or "")[:80])
        return {"messages": []}
    action, ctx = req.action, req.action.context
    if action.name == "rate":
        message_id, rating = str(ctx.get("message_id") or ""), ctx.get("rating")
        if rating not in (1, -1):
            raise HTTPException(400, "rating must be 1 or -1")
        _uuid_or_404(message_id, "Message not found")
        _save_feedback(who, message_id, FeedbackRequest(rating=rating))
        return {"messages": a2ui.rated(action.surfaceId, rating)}
    if action.name == "open_source":
        doc_id, chunk = str(ctx.get("document_id") or ""), str(ctx.get("chunk_id") or "")
        found = document_text(doc_id, chunk or None, who)
        passage = {"page_start": found["page"]} if chunk else None
        text = found["passage"] if found["passage"] else found["text"][:a2ui.QUOTE_CHARS * 2]
        return {"messages": a2ui.source_surface({**found, "text": text}, passage)}
    raise HTTPException(400, f"Unknown action; Sutrava's answers offer: {', '.join(a2ui.ACTIONS)}")


# --------------------------------------------------------------------------- documents (ingest scope)

def _ingest_ctx(who: Caller):
    return db.request_context(who.tenant_id, who.user_key, INGEST_DATABASE_URL)


def _csv(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


@app.post("/v1/documents", tags=["Ingest"], summary="Upload files, a folder, or .zip archives",
          description="Stores each file as a new document, or a new version when the path already exists, and "
                      "queues it for processing. The response says per file whether it was `stored`, "
                      "`unchanged`, `duplicate`, `skipped` or `failed`; poll `GET /v1/documents/{doc_id}` until "
                      "`ready` is true. Uploading again to the same path is how you update a document. "
                      "Each file (and each .zip entry) may be up to MAX_UPLOAD_MB (100 MB by default).",
          responses={200: {"model": docs.UploadResponse}, **docs.INGEST, **docs.E404_KB,
                     409: docs.error("The knowledge base has no upload source", "This knowledge base has no upload source"),
                     413: docs.error("A file is larger than the upload limit", "policies/scan.tiff is too large"),
                     422: docs.error("Bad classification, mismatched `paths`, or a missing field",
                                     "classification must be one of public, internal, confidential, restricted")},
          openapi_extra=docs.scope("ingest"))
def upload_documents(
        files: list[UploadFile] = File(..., description="One or more files. A .zip is unpacked, keeping its folders."),
        knowledge_base: str = Form(..., description="Knowledge base slug or id"),
        paths: list[str] = Form(default=[], description="Optional relative path for each file, in the same order "
                                                         "(e.g. minutes/2025/MOM_may.docx). Keeps folder structure."),
        folder: str = Form("", description="Folder to put everything under, e.g. 'policies/2026'"),
        acl: str = Form("", description="Comma-separated principal keys, e.g. 'public' or 'group:hr'. "
                                        "Blank keeps existing permissions / uses the source default."),
        tags: str = Form("", description="Comma-separated tags"),
        classification: str = Form("", description="public, internal, confidential or restricted"),
        unzip: bool = Form(True, description="Unpack .zip files into their entries"),
        who: Caller = Depends(ingest_scope)):
    if classification and classification not in ingest.CLASSIFICATIONS:
        raise HTTPException(422, f"classification must be one of {', '.join(ingest.CLASSIFICATIONS)}")
    if paths and len(paths) != len(files):
        raise HTTPException(422, "Send one 'paths' value per file, in the same order, or none at all")
    limit = ingest.MAX_FILE_BYTES if not unzip else max(ingest.MAX_FILE_BYTES, 1024 * 1024 * 1024)
    items = []
    for i, f in enumerate(files):
        data = f.file.read(limit + 1)
        name = paths[i] if paths else (f.filename or "upload")
        if len(data) > limit:
            raise HTTPException(413, f"{name} is too large")
        items.append((name, data, f.content_type))
    opts = ingest.Options(acl=_csv(acl), tags=_csv(tags), classification=classification or None, folder=folder,
                          metadata={"uploaded_by": who.user_key, "via": "api"})
    with _ingest_ctx(who):
        kb = _resolve_kb(knowledge_base)
        with db.tx() as conn:
            source = ingest.find_upload_source(conn, kb["id"])
            bad = ingest.acl_problem(conn, who.tenant_id, opts.acl)      # change 0028: 'Public' -> 'public'
        if bad:
            raise HTTPException(422, bad)
        if not source:
            raise HTTPException(409, "This knowledge base has no upload source")
        results = ingest.ingest_many(db.tx, who.tenant_id, kb["id"], source, items, opts, unzip=unzip)
    stored = sum(r.status == "stored" for r in results)
    if stored:
        cache.notify_jobs(who.tenant_id, "parse", stored)
    return {"knowledge_base": kb["slug"], "summary": ingest.summary(results),
            "results": [r.as_dict() for r in results]}


@app.get("/v1/documents", tags=["Ingest"], summary="List documents and their processing status",
         description="`counts` covers the whole knowledge base; `documents` is one page, ordered by path. "
                     "Filter with `status` (pending, processing, active, failed, deleted) and `path_prefix`; "
                     "page with `limit` (1-1000) and `offset`.",
         responses={200: {"model": docs.DocumentList}, **docs.INGEST, **docs.E404_KB}, openapi_extra=docs.scope("ingest"))
def list_documents(knowledge_base: str, status: str | None = None, path_prefix: str = "", limit: int = 100,
                   offset: int = 0, who: Caller = Depends(ingest_scope)):
    with _ingest_ctx(who):
        kb = _resolve_kb(knowledge_base)
        rows = db.all_rows("""
            SELECT d.id::text, d.external_id AS path, d.title, d.status, d.classification, d.acl, d.tags,
                   d.mime_type, d.updated_at, s.name AS source, v.version_no AS version, v.byte_size,
                   (SELECT count(*) FROM rag.chunks c WHERE c.document_id = d.id AND c.is_active AND c.level = 0) AS chunks
            FROM rag.documents d JOIN rag.sources s ON s.id = d.source_id
            LEFT JOIN rag.document_versions v ON v.id = d.current_version_id
            WHERE d.knowledge_base_id = %(kb)s AND (%(st)s::text IS NULL OR d.status = %(st)s)
              AND d.external_id LIKE %(prefix)s
            ORDER BY d.external_id LIMIT %(lim)s OFFSET %(off)s""",
                           {"kb": kb["id"], "st": status, "prefix": path_prefix.replace("%", "") + "%",
                            "lim": min(max(limit, 1), 1000), "off": max(offset, 0)})
        counts = {r["status"]: r["n"] for r in db.all_rows(
            "SELECT status, count(*) AS n FROM rag.documents WHERE knowledge_base_id = %s GROUP BY status", (kb["id"],))}
    return {"knowledge_base": kb["slug"], "counts": counts, "documents": rows}


def _document(doc_id: str) -> dict:
    import uuid as _uuid
    try:
        _uuid.UUID(doc_id)
    except ValueError:
        raise HTTPException(404, "Document not found")
    doc = db.one("""SELECT d.id::text, d.external_id AS path, d.title, d.status, d.classification, d.acl, d.tags,
                           d.metadata, d.chunking_decision, d.created_at, d.updated_at, kb.slug AS knowledge_base
                    FROM rag.documents d JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
                    WHERE d.id = %s""", (doc_id,))
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@app.get("/v1/documents/{doc_id}", tags=["Ingest"], summary="One document: versions, chunks and job progress",
         description="Poll this after an upload: `ready` turns true when processing finished (status `active`). "
                     "A failed parse shows in `versions[].parse_error` and `jobs[].error`.",
         responses={200: {"model": docs.DocumentDetail}, **docs.INGEST, **docs.E404_DOC}, openapi_extra=docs.scope("ingest"))
def get_document(doc_id: str, who: Caller = Depends(ingest_scope)):
    with _ingest_ctx(who):
        doc = _document(doc_id)
        doc["versions"] = db.all_rows("""SELECT version_no, byte_size, content_hash, parser, page_count, parse_error,
                                                created_at, parsed_at FROM rag.document_versions
                                         WHERE document_id = %s ORDER BY version_no DESC""", (doc_id,))
        doc["chunks"] = db.one("SELECT count(*) AS n FROM rag.chunks WHERE document_id = %s AND is_active AND level = 0",
                               (doc_id,))["n"]
        doc["jobs"] = db.all_rows("""SELECT job_type, status, attempts, error, created_at, finished_at
                                     FROM rag.ingestion_jobs WHERE document_id = %s ORDER BY created_at DESC LIMIT 20""",
                                  (doc_id,))
    decision = doc.pop("chunking_decision") or {}
    doc["chunking"] = {k: decision.get(k) for k in ("strategy_name", "method", "reason", "chunks")} if decision else None
    doc["ready"] = doc["status"] == "active"
    return doc


@app.delete("/v1/documents/{doc_id}", tags=["Ingest"], summary="Delete a document (it stops appearing in answers)",
            description="Marks the document deleted at once; search and answers stop using it and cached answers "
                        "that cited it expire. Deleting twice is harmless. A document on legal hold can't be deleted.",
            responses={200: {"model": docs.StatusResponse, "content": docs.DELETE_EXAMPLES}, **docs.INGEST,
                       **docs.E404_DOC,
                       409: docs.error("The document is on legal hold",
                                       "The document is on legal hold and can't be deleted.")},
            openapi_extra=docs.scope("ingest"))
def delete_document(doc_id: str, who: Caller = Depends(ingest_scope)):
    with _ingest_ctx(who):
        _document(doc_id)
        if db.one("SELECT rag.is_document_held(%s) AS held", (doc_id,))["held"]:      # change 0011
            raise HTTPException(409, "The document is on legal hold and can't be deleted.")
        row = db.one("""UPDATE rag.documents SET status = 'deleted', deleted_at = now()
                        WHERE id = %s AND status <> 'deleted' RETURNING id, knowledge_base_id""", (doc_id,))
    if row:
        cache.bump_config_version(row["knowledge_base_id"])     # cached answers citing it expire
    return {"status": "deleted" if row else "already deleted"}


@app.post("/v1/documents/{doc_id}/reprocess", tags=["Ingest"], summary="Parse, chunk and embed the document again",
          description="Queues the current version for processing again, for example after changing the knowledge "
                      "base's chunking strategy or fixing a parser problem. To change the content, upload the "
                      "file again to the same path instead.",
          responses={200: {"model": docs.StatusResponse,
                           "content": {"application/json": {"example": {"status": "queued"}}}},
                     **docs.INGEST, **docs.E404_DOC,
                     409: docs.error("The document is deleted", "The document is deleted. Upload it again instead.")},
          openapi_extra=docs.scope("ingest"))
def reprocess_document(doc_id: str, who: Caller = Depends(ingest_scope)):
    with _ingest_ctx(who):
        doc = _document(doc_id)
        if doc["status"] == "deleted":
            raise HTTPException(409, "The document is deleted. Upload it again instead.")
        db.one("""INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, priority, payload)
                  VALUES (%s, %s, 'parse', 5, '{"reason": "reprocess via API"}') RETURNING id""",
               (who.tenant_id, doc_id))
    cache.notify_jobs(who.tenant_id, "parse", 1)
    return {"status": "queued"}