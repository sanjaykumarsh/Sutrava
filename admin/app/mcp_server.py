"""MCP endpoint for AI tools (change 0026): /mcp on the query API.

AI tools such as Claude Code, Cursor or Claude Desktop (through a local bridge) connect here with the Model Context
Protocol's streamable HTTP transport and an API key (`Authorization: Bearer rag_…`, `query` scope). Three read-only
tools: list_knowledge_bases, search and ask.

Whatever a tool returns is read by the AI tool's own model, usually a cloud model. So every tool runs inside
`db.request_context(..., channel="mcp")`, and row-level security (db/init/35-mcp-channel.sql) limits the request to
documents whose access includes `public` and whose classification the knowledge base lets cloud models read, on
knowledge bases that turned MCP on. The key's groups are ignored. Entities, relations and spreadsheet tables are
hidden, so search over MCP doesn't use the knowledge graph.

The chat page's session cookie is not accepted here: only a Bearer header, which other web sites can't make a
browser send. The SDK's DNS-rebinding check accepts localhost Host and Origin headers, plus the host of
PUBLIC_API_URL when the API is published on a network or behind a reverse proxy (change 0056).
"""
from __future__ import annotations

import contextvars
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Callable
from urllib.parse import urlsplit

import anyio
from fastapi import HTTPException
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from . import answer as answer_mod
from . import db, dlp, filters, search, utility

log = logging.getLogger("rag.mcp")

CHANNEL = "mcp"
MAX_K = 10
MAX_QUERY = 2000
MAX_QUESTION = 4000

# Who is calling: set by KeyAuth for the request, read by the tools.
current_caller: contextvars.ContextVar = contextvars.ContextVar("rag_mcp_caller", default=None)

INSTRUCTIONS = ("Search and ask the organisation's knowledge bases. Call list_knowledge_bases first, then search "
                "for passages or ask for an answer with citations. Only documents shared with everyone and cleared "
                "for cloud models are available here.")

def transport_security(public_url: str | None = None) -> TransportSecuritySettings:
    """The SDK's DNS-rebinding check: localhost Host and Origin headers, plus the host of PUBLIC_API_URL when it
    names another address (change 0056), so AI tools on other computers can connect when the API is published
    there. Nothing else: a page on some other site can't point a browser at /mcp under its own host name."""
    hosts = ["127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*", "[::1]", "[::1]:*"]
    origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]
    parts = urlsplit(public_url if public_url is not None else utility.public_api_url())
    if parts.hostname and not utility.is_loopback(parts.hostname):
        netloc = parts.netloc.lower().rsplit("@", 1)[-1]          # no user:password@ part
        hosts.append(netloc)
        origins.append(f"{parts.scheme.lower()}://{netloc}")
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts,
                                     allowed_origins=origins)

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

# MCP tools run on their own few threads: a burst of slow asks from AI tools must not use up the threads the chat
# page and the REST API share (OWASP LLM10).
LIMITER = anyio.CapacityLimiter(4)


class Endpoint:
    """The ASGI app mounted at /mcp: checks the API key, then hands the request to the MCP session manager.

    `authenticate(token) -> Caller` and `rate_limit(caller)` raise HTTPException; `resolve_kb(ref) -> dict` raises
    HTTPException(404). They come from api.py (passed in, so this module doesn't import the API app)."""

    def __init__(self, authenticate: Callable, rate_limit: Callable, resolve_kb: Callable, database_url: str):
        self.authenticate, self.rate_limit, self.resolve_kb = authenticate, rate_limit, resolve_kb
        self.database_url = database_url
        self._manager, self._users = None, 0

    @asynccontextmanager
    async def running(self):
        """Run inside the API's lifespan. A session manager runs only once, so each start builds a fresh server.
        Lifespans can overlap (two test clients of the same app): the manager that is running stays in use until the
        last one ends."""
        if self._manager is not None:
            self._users += 1
            try:
                yield
            finally:
                self._users -= 1
            return
        manager = build(self)
        async with manager.run():
            self._manager, self._users = manager, 1
            try:
                yield
            finally:
                self._users -= 1
                self._manager, self._users = None, 0

    def context(self, who, scope: dict | None = None):
        return db.request_context(who.tenant_id, who.user_key, self.database_url, channel=CHANNEL, scope=scope)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        scheme, _, token = headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return await _error(send, 401, "Send an API key as: Authorization: Bearer <key>")
        try:
            who = await anyio.to_thread.run_sync(self.authenticate, token.strip())
            await anyio.to_thread.run_sync(self.rate_limit, who)
        except HTTPException as exc:
            return await _error(send, exc.status_code, exc.detail)
        if "query" not in who.scopes:
            return await _error(send, 403, "This API key can't ask questions (it lacks the 'query' scope)")
        if self._manager is None:
            return await _error(send, 503, "The MCP endpoint is starting")
        reset = current_caller.set(who)
        try:
            await self._manager.handle_request(scope, receive, send)
        finally:
            current_caller.reset(reset)


async def _error(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    if status == 401:
        headers.append((b"www-authenticate", b"Bearer"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def _caller():
    who = current_caller.get()
    if who is None:                       # only reachable if the auth wrapper were bypassed
        raise ToolError("Not signed in")
    return who


def _kb(endpoint: Endpoint, ref: str) -> dict:
    try:
        return endpoint.resolve_kb(ref)
    except HTTPException as exc:
        raise ToolError(f"Knowledge base '{ref}' not found or not available over MCP") from exc


def _kb_and_scope(endpoint: Endpoint, who, knowledge_base: str, folders, tags) -> tuple[dict, dict | None]:
    """The knowledge base, and the folders/tags to search within (change 0027), checked like the API's."""
    with endpoint.context(who):
        kb = _kb(endpoint, knowledge_base)
        try:
            return kb, filters.resolve(kb["id"], None, folders, tags)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc


def list_knowledge_bases(endpoint: Endpoint, who) -> list[dict[str, Any]]:
    with endpoint.context(who):
        rows = db.all_rows("""SELECT kb.slug, kb.name, kb.description,
                                     (SELECT count(*) FROM rag.documents d JOIN rag.sources s ON s.id = d.source_id
                                       WHERE d.knowledge_base_id = kb.id AND d.status = 'active'
                                         AND s.kind <> 'wiki') AS documents
                              FROM rag.knowledge_bases kb ORDER BY kb.name""")
    return [dict(r) for r in rows]


def search_passages(endpoint: Endpoint, who, knowledge_base: str, query: str, k: int = 5,
                    folders: list[str] | None = None, tags: list[str] | None = None) -> list[dict[str, Any]]:
    if not query.strip():
        raise ToolError("The query is empty")
    if len(query) > MAX_QUERY:
        raise ToolError(f"The query is longer than {MAX_QUERY} characters")
    k = max(1, min(MAX_K, int(k)))
    kb, scope = _kb_and_scope(endpoint, who, knowledge_base, folders, tags)
    with endpoint.context(who, scope):
        found = search.search(kb["id"], query, k=k)
        # the AI tool's model is usually a cloud model: mask card, bank and id numbers as answers do (change 0011)
        results, _ = dlp.mask_sources(found["results"], dlp.types_for(kb.get("config"), {"public"}))
    # no "notes": they can describe the knowledge graph, which MCP doesn't use
    return [{"title": r.get("title"), "file": r.get("external_id"),
             "section": " > ".join(r.get("section_path") or []) or None, "page": r.get("page_start"),
             "text": r["content"], "document_id": str(r["document_id"])} for r in results]


def ask(endpoint: Endpoint, who, knowledge_base: str, question: str, folders: list[str] | None = None,
        tags: list[str] | None = None) -> dict[str, Any]:
    if not question.strip():
        raise ToolError("The question is empty")
    if len(question) > MAX_QUESTION:
        raise ToolError(f"The question is longer than {MAX_QUESTION} characters")
    kb, scope = _kb_and_scope(endpoint, who, knowledge_base, folders, tags)
    with endpoint.context(who, scope):
        text, final = "", {}
        for ev in answer_mod.answer(kb, question, who.user_key, who.tenant_id, None):
            if ev["type"] == "delta":
                text += ev["text"]
            elif ev["type"] == "done":
                final = ev
    check = final.get("check") or {}
    return {"answer": text,
            "citations": [{"n": c["n"], "title": c.get("title"), "file": c.get("file"), "page": c.get("page")}
                          for c in final.get("citations") or []],
            "supported": check.get("support"),
            "refused": bool(final.get("blocked"))}


def build(endpoint: Endpoint):
    """A fresh MCP server with the three tools; returns its streamable HTTP session manager (stateless, JSON)."""
    server = MCPServer(name="rag-platform", instructions=INSTRUCTIONS)

    @server.tool(name="list_knowledge_bases", annotations=READ_ONLY,
                 description="List the knowledge bases you can search over MCP, with how many documents each has.")
    async def _list() -> list[dict[str, Any]]:
        who = _caller()
        return await anyio.to_thread.run_sync(lambda: list_knowledge_bases(endpoint, who), limiter=LIMITER)

    @server.tool(name="search", annotations=READ_ONLY,
                 description="Find the passages in a knowledge base that best match a query. `knowledge_base` is a "
                             "slug from list_knowledge_bases; `k` is how many passages to return (1-10, default 5). "
                             "Each passage has its document's title, file, section and page. Optional `folders` "
                             "(subfolders included) and `tags` search only those documents.")
    async def _search(knowledge_base: str, query: str, k: int = 5, folders: list[str] | None = None,
                      tags: list[str] | None = None) -> list[dict[str, Any]]:
        who = _caller()
        return await anyio.to_thread.run_sync(
            lambda: search_passages(endpoint, who, knowledge_base, query, k, folders, tags), limiter=LIMITER)

    @server.tool(name="ask", annotations=READ_ONLY,
                 description="Ask a question about a knowledge base and get an answer written from its documents, "
                             "with numbered citations. `supported` is the answer checker's score (0-1) when it ran. "
                             "Optional `folders` (subfolders included) and `tags` answer only from those documents.")
    async def _ask(knowledge_base: str, question: str, folders: list[str] | None = None,
                   tags: list[str] | None = None) -> dict[str, Any]:
        who = _caller()
        return await anyio.to_thread.run_sync(lambda: ask(endpoint, who, knowledge_base, question, folders, tags),
                                              limiter=LIMITER)

    server.streamable_http_app(stateless_http=True, json_response=True, transport_security=transport_security())
    return server.session_manager
