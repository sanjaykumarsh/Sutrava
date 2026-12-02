"""PostgreSQL access.

Roles: the console connects as rag_console (BYPASSRLS, not superuser), the worker as rag_ingest
(tenant-isolated), and the query API as rag_app (tenant-isolated AND limited to the documents the
user may see). Every transaction records the actor in app.actor, so the audit log shows who made
each change.

Inside `request_context(tenant, user)`, every transaction first calls rag.set_request_context(),
so row-level security applies the user's tenant and permissions automatically, and it can use a
different connection pool (the API's rag_app pool).
"""
import atexit
import contextvars
from contextlib import contextmanager
from typing import Iterator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import settings

_pools: dict[str, ConnectionPool] = {}
_request: contextvars.ContextVar = contextvars.ContextVar("rag_request", default=None)
_actor: contextvars.ContextVar = contextvars.ContextVar("rag_actor", default=None)
_locked_tenant: contextvars.ContextVar = contextvars.ContextVar("rag_locked_tenant", default=None)


def lock_to_tenant(tenant_id: str):
    """A tenant admin's console request (change 0014): every transaction runs as rag_tenant_admin, which
    row-level security limits to this tenant. Returns a reset token."""
    return _locked_tenant.set(str(tenant_id))


def unlock_tenant(token) -> None:
    try:
        _locked_tenant.reset(token)
    except ValueError:
        _locked_tenant.set(None)


def set_actor(actor: str):
    """Who is acting in the current request (recorded by the audit log). Returns a reset token."""
    return _actor.set(actor)


def reset_actor(token) -> None:
    try:
        _actor.reset(token)
    except ValueError:
        _actor.set(None)


def open_pool(url: str | None = None, timeout: float = 30) -> ConnectionPool:
    """Open the pool for a database URL (default: DATABASE_URL), or a fresh one if it was closed."""
    url = url or settings.database_url
    pool = _pools.get(url)
    if pool is None or pool.closed:
        pool = ConnectionPool(url, min_size=1, max_size=10, kwargs={"row_factory": dict_row}, open=False)
        pool.open(wait=True, timeout=timeout)
        _pools[url] = pool
    return pool


def close_pool(url: str | None = None) -> None:
    pool = _pools.get(url or settings.database_url)
    if pool is not None and not pool.closed:
        pool.close()


@atexit.register
def _close_all_pools() -> None:
    """Close pools before the interpreter shuts down. Python 3.15 can't join the pool's worker threads from the
    pool's __del__ at shutdown, so command-line runs (evals, backup) would end with a PythonFinalizationError trace."""
    for pool in list(_pools.values()):
        if not pool.closed:
            try:
                pool.close(timeout=5)
            except Exception:       # shutting down anyway; never turn a clean exit into a failure
                pass


@contextmanager
def request_context(tenant_id: str, user_key: str, database_url: str | None = None, channel: str | None = None,
                    scope: dict | None = None):
    """Run the enclosed database work as this user (tenant isolation + document permissions).

    channel="mcp" (change 0026): the request came over MCP, so row-level security limits it to public-access
    documents the knowledge base lets cloud models read, and ignores the user's groups.
    scope (change 0027): a saved filter, {"folders": [...], "tags": [...], "id": ..., "name": ...}; row-level
    security then hides everything outside those folders and tags (it only ever narrows)."""
    token = _request.set({"tenant_id": str(tenant_id), "user_key": user_key, "url": database_url, "channel": channel,
                          "scope": scope})
    try:
        yield
    finally:
        _request.reset(token)


def current_channel() -> str | None:
    """The channel of the current request context ("mcp"), or None."""
    ctx = _request.get()
    return ctx.get("channel") if ctx else None


def current_scope() -> dict | None:
    """The search scope (saved filter) of the current request context, or None."""
    ctx = _request.get()
    return ctx.get("scope") if ctx else None


@contextmanager
def tx(actor: str | None = None, tenant_id: str | None = None) -> Iterator[Connection]:
    ctx = _request.get()
    actor = actor or _actor.get() or "admin:console"
    with open_pool(ctx["url"] if ctx else None).connection() as conn:
        with conn.transaction():
            if ctx:
                # sets app.tenant_id, app.actor and app.principals (the user's groups) for this transaction
                conn.execute("SELECT rag.set_request_context(%s, %s, true, %s)",
                             (ctx["tenant_id"], ctx["user_key"], ctx.get("channel")))
                if ctx.get("scope") is not None:
                    conn.execute("SELECT rag.set_search_scope(%s, %s)",
                                 (list(ctx["scope"].get("folders") or []), list(ctx["scope"].get("tags") or [])))
            elif _locked_tenant.get():
                conn.execute("SET LOCAL ROLE rag_tenant_admin")
                conn.execute("SELECT set_config('app.actor', %s, true), set_config('app.tenant_id', %s, true)",
                             (actor, _locked_tenant.get()))
            else:
                conn.execute("SELECT set_config('app.actor', %s, true)", (actor,))
                if tenant_id:
                    conn.execute("SELECT set_config('app.tenant_id', %s, true)", (str(tenant_id),))
            yield conn


def all_rows(sql: str, params=None, **kw) -> list[dict]:
    with tx(**kw) as conn:
        return conn.execute(sql, params).fetchall()


def one(sql: str, params=None, **kw) -> dict | None:
    with tx(**kw) as conn:
        return conn.execute(sql, params).fetchone()
