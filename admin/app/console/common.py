"""Helpers shared by the console's pages (change 0051).

Rule: code that two or more console files need lives here once; code the worker or the API needs too
goes in app/utility.py.
"""
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from uuid import UUID

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from psycopg.types.json import Jsonb

from .. import accounts, cache, chunkers, db, guard, ingest
from ..config import settings
from ..utility import is_loopback, public_api_url


log = logging.getLogger("rag.admin")
BASE = Path(__file__).resolve().parent.parent   # app/
ZERO = "00000000-0000-0000-0000-000000000000"


KINDS = ["upload", "filesystem", "s3", "azure_blob", "gcs", "sharepoint", "google_drive",
         "confluence", "web", "database", "api", "email", "wiki"]
JOB_TYPES = ["sync_source", "parse", "chunk", "enrich", "embed", "extract_entities",
             "compile_wiki", "lint_wiki", "reindex", "delete", "permission_sync", "run_eval"]
JOB_STATUSES = ["queued", "running", "succeeded", "failed", "cancelled"]


# The query/ingest API as people's browsers reach it (the sidebar's "API docs" link, the API keys page, help pages):
# PUBLIC_API_URL when set, otherwise http://localhost:<API_PORT> (change 0056)
API_URL = public_api_url()
# Whether the console's own port is published on this computer only (CONSOLE_BIND_ADDRESS); the sidebar says so
CONSOLE_LOCAL = is_loopback(os.environ.get("CONSOLE_BIND_ADDRESS", "127.0.0.1"))


# Help pages (change 0014): slug -> tab label; templates/help/<slug>.html
HELP_PAGES = {"overview": "Overview", "architecture": "Architecture", "user-guide": "User guide",
              "admin-guide": "Admin guide", "api": "API"}


def _filesize(n) -> str:
    n = float(n or 0)
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


templates = Jinja2Templates(directory=BASE / "templates")
templates.env.filters["pretty"] = lambda v: json.dumps(v, indent=2, ensure_ascii=False, default=str)
templates.env.filters["filesize"] = _filesize
templates.env.globals.update(METHODS=chunkers.METHODS, KINDS=KINDS, JOB_TYPES=JOB_TYPES,
                             JOB_STATUSES=JOB_STATUSES, DEFAULT_PARAMS=chunkers.DEFAULT_PARAMS,
                             API_URL=API_URL, HELP_PAGES=HELP_PAGES, CONSOLE_LOCAL=CONSOLE_LOCAL)


def forbidden(request: Request, message: str) -> Response:
    if request.headers.get("HX-Request"):
        return Response(message, status_code=403)
    return templates.TemplateResponse(request, "forbidden.html", {"message": message, "user": request.session.get("user"),
                                      "path": request.url.path, "tenants": [], "tenant_id": None,
                                      "is_platform_admin": False, "tenant_name": None, "msg": None, "err": message},
                                      status_code=403)


class FormError(Exception):
    pass


def tenant_of(request: Request) -> str:
    return request.session.get("tenant_id") or settings.default_tenant_id


def redirect(url: str, msg: str | None = None, err: str | None = None) -> RedirectResponse:
    q = {k: v for k, v in (("msg", msg), ("err", err)) if v}
    if q:
        base, hash_, fragment = url.partition("#")      # the query goes before a #fragment, or the page never sees it
        url = base + ("&" if "?" in base else "?") + urlencode(q) + hash_ + fragment
    return RedirectResponse(url, status_code=303)


def page(request: Request, name: str, status_code: int = 200, **ctx) -> HTMLResponse:
    ctx.setdefault("msg", request.query_params.get("msg"))
    ctx.setdefault("err", request.query_params.get("err"))
    tenants = db.all_rows("SELECT id::text, slug, name FROM rag.tenants ORDER BY name")   # a tenant admin sees one
    t = tenant_of(request)
    ctx.update(tenants=tenants, tenant_id=t, user=request.session.get("user"), path=request.url.path,
               is_platform_admin=getattr(request.state, "is_platform_admin", False),
               tenant_name=next((x["name"] for x in tenants if x["id"] == t), None))
    return templates.TemplateResponse(request, name, ctx, status_code=status_code)


def parse_json(text: str | None, label: str) -> dict:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError as exc:
        raise FormError(f"{label} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})")
    if not isinstance(value, dict):
        raise FormError(f"{label} must be a JSON object, like {{\"key\": \"value\"}}")
    return value


def parse_list(text: str | None) -> list[str]:
    return [x.strip() for x in (text or "").split(",") if x.strip()]


def opt_uuid(value: str | None) -> str | None:
    if not value:
        return None
    return str(UUID(value))


def strategies_for(tenant_id: str) -> list[dict]:
    return db.all_rows("""
        SELECT id::text, name, method, tenant_id IS NULL AS is_global, is_default
        FROM rag.chunking_strategies WHERE tenant_id IS NULL OR tenant_id = %s
        ORDER BY tenant_id NULLS FIRST, name""", (tenant_id,))


def queue_chunk_jobs(conn, tenant_id: str, where: str, params: dict, reason: str) -> int:
    """Queue one 'chunk' job per matching document, skipping documents that already have one pending."""
    cur = conn.execute(f"""
        INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, payload)
        SELECT d.tenant_id, d.id, 'chunk',
               jsonb_build_object('reason', %(reason)s::text,
                                  'strategy_id', rag.effective_chunking_strategy(d.id))
        FROM rag.documents d
        WHERE d.tenant_id = %(tenant)s AND d.status <> 'deleted' AND ({where})
          AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j
                          WHERE j.document_id = d.id AND j.job_type = 'chunk'
                            AND j.status IN ('queued', 'running'))""",
                       {**params, "tenant": tenant_id, "reason": reason})
    return cur.rowcount


def bump_kbs_using_strategy(conn, strategy_id: str) -> None:
    rows = conn.execute("""
        SELECT id FROM rag.knowledge_bases WHERE chunking_strategy_id = %(s)s
        UNION SELECT knowledge_base_id FROM rag.sources WHERE chunking_strategy_id = %(s)s""",
                        {"s": strategy_id}).fetchall()
    for r in rows:
        cache.bump_config_version(r["id"])


def _model_pins() -> list[dict]:
    """Local models against the versions they're pinned to (change 0018): Ollama digests and guard commits."""
    from .. import model_pins
    rows = model_pins.check_all()
    g = guard.status()
    for repo, want in (g.get("pinned") or {}).items():
        have = (g.get("revisions") or {}).get(repo)
        rows.append({"model": repo, "pinned": want[:12], "installed": (have or "")[:12] or None, "ok": have == want,
                     "problem": None if have == want else ("not downloaded yet" if not have else "different commit")})
    if not g.get("pinned"):
        rows.append({"model": "guard models", "pinned": None, "installed": None, "ok": False,
                     "problem": "guard not reachable or still loading"})
    return rows


def _wiki_review(kb_id) -> dict:
    """Open findings for the knowledge base's wiki pages, held pages first (metadata only: titles, scores,
    document names; the unsupported sentence is the wiki page's own text)."""
    rows = db.all_rows("""
        SELECT f.id::text, f.kind, f.details, f.created_at, p.id::text AS page_id, p.title, p.page_type,
               p.support_score, p.status AS page_status
        FROM rag.wiki_lint_findings f JOIN rag.wiki_pages p ON p.id = f.page_id
        WHERE p.knowledge_base_id = %s AND f.status = 'open'
        ORDER BY array_position(ARRAY['held', 'contradiction', 'unsupported', 'stale_source', 'orphan', 'missing_citation',
                                      'broken_link'], f.kind), p.title LIMIT 300""", (kb_id,))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    scores = db.one("""SELECT count(*) FILTER (WHERE page_type = 'summary' AND status = 'published') AS summaries,
                              avg(support_score) FILTER (WHERE status = 'published') AS avg_support,
                              count(*) FILTER (WHERE support_score IS NOT NULL AND status = 'published') AS checked
                       FROM rag.wiki_pages WHERE knowledge_base_id = %s""", (kb_id,))
    return {"findings": rows, "counts": counts, **scores}


def _set_groups(conn, tenant_id: str, principal_key: str, group_keys: list[str]) -> None:
    member = conn.execute("SELECT id FROM rag.principals WHERE tenant_id = %s AND key = %s",
                          (tenant_id, principal_key)).fetchone()["id"]
    conn.execute("DELETE FROM rag.principal_memberships WHERE member_id = %s", (member,))
    if group_keys:
        conn.execute("""INSERT INTO rag.principal_memberships (tenant_id, group_id, member_id)
                        SELECT %s, g.id, %s FROM rag.principals g
                        WHERE g.tenant_id = %s AND g.kind = 'group' AND g.key = ANY(%s)""",
                     (tenant_id, member, tenant_id, group_keys))


def _insert_user(conn, tenant_id: str, username: str, display_name: str, email: str, role: str,
                 groups: list[str]) -> str:
    """A new account with a one-time password (returned). Never a platform admin: that is granted separately."""
    temp = accounts.temporary_password()
    principal = f"user:{username}"
    conn.execute("""INSERT INTO rag.principals (tenant_id, kind, key, display_name) VALUES (%s, 'user', %s, %s)
                    ON CONFLICT (tenant_id, key) DO UPDATE SET display_name = EXCLUDED.display_name""",
                 (tenant_id, principal, display_name.strip() or username))
    conn.execute("""INSERT INTO rag.users (tenant_id, username, display_name, email, password_hash, role,
                                           principal_key, must_change_password)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, true)""",
                 (tenant_id, username, display_name.strip() or None, email.strip() or None,
                  accounts.hash_password(temp), role, principal))
    _set_groups(conn, tenant_id, principal, groups)
    return temp


def _backup_status() -> dict | None:
    """The newest backup.json from the read-only backup folder, with its age."""
    from datetime import datetime
    from .. import backup
    try:
        latest = json.loads((backup.ROOT / "latest.json").read_text())
    except (OSError, ValueError):
        return None
    try:
        age = datetime.now() - datetime.fromisoformat(latest["finished_at"])
        latest["age_hours"] = round(age.total_seconds() / 3600, 1)
    except (KeyError, ValueError):
        latest["age_hours"] = None
    latest["stale"] = latest["age_hours"] is None or latest["age_hours"] > 26
    try:
        latest["pending"] = bool(cache.r.exists(backup.REQUEST_KEY))
    except Exception:
        latest["pending"] = False
    return latest


def _create_kb(conn, tenant_id, slug, name, description, model_id, strategy_id) -> str:
    if model_id is None:
        model_id = conn.execute("SELECT id FROM rag.embedding_models WHERE status = 'active' ORDER BY id LIMIT 1"
                                ).fetchone()["id"]
    kb_id = conn.execute("""
        INSERT INTO rag.knowledge_bases (tenant_id, slug, name, description, embedding_model_id, chunking_strategy_id, config)
        VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id::text""",
                         (tenant_id, slug, name, description or None, model_id, strategy_id,
                          Jsonb({"retrieval": {"candidates": 50, "top_k": 8, "rrf_k": 60},
                                 "wiki": {"enabled": False}}))).fetchone()["id"]
    conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name, default_acl) VALUES
                    (%(t)s, %(kb)s, 'upload', 'Uploads', '{public}'), (%(t)s, %(kb)s, 'wiki', 'LLM Wiki', '{}')""",
                 {"t": tenant_id, "kb": kb_id})
    return kb_id


def _get_kb(kb_id, tenant_id) -> dict | None:
    return db.one("SELECT *, id::text AS id FROM rag.knowledge_bases WHERE id = %s AND tenant_id = %s",
                  (kb_id, tenant_id))


CLASSIFICATIONS = ingest.CLASSIFICATIONS


def _principal_keys(tenant_id: str) -> list[str]:
    """Keys that can go in a permission list: public, then the tenant's groups, people and programs."""
    rows = db.all_rows("SELECT key FROM rag.principals WHERE tenant_id = %s AND is_active "
                       "ORDER BY kind = 'group' DESC, kind = 'user' DESC, key", (tenant_id,))
    return ["public"] + [r["key"] for r in rows]


def _unknown_keys_in_kb(tenant_id: str, kb_id) -> list[str]:
    """Permission keys on this knowledge base's documents that match nobody (often an old typo), so the bulk
    permission picker can offer to remove them (change 0028)."""
    return [r["k"] for r in db.all_rows(
        """SELECT DISTINCT k FROM rag.documents d, unnest(d.acl) k
           WHERE d.tenant_id = %s AND d.knowledge_base_id = %s AND d.status <> 'deleted' AND k NOT IN ('public', 'nobody')
             AND NOT EXISTS (SELECT 1 FROM rag.principals p WHERE p.tenant_id = d.tenant_id AND p.key = k)
           ORDER BY k LIMIT 50""", (tenant_id, kb_id))]


def _api_keys_page(request: Request, new_key: str | None = None):
    t = tenant_of(request)
    rows = db.all_rows("""SELECT id::text, name, principal_key, key_prefix, scopes, created_at, last_used_at, revoked_at
                          FROM rag.api_keys WHERE tenant_id = %s ORDER BY revoked_at NULLS FIRST, created_at DESC""",
                       (t,))
    users = db.all_rows("SELECT key, display_name FROM rag.principals WHERE tenant_id = %s AND kind = 'user' "
                        "ORDER BY key", (t,))
    return page(request, "api_keys.html", rows=rows, users=users, new_key=new_key,
                api_url=API_URL)
