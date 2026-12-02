"""Help pages (change 0014)."""
import hashlib
import re
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse

from .. import db
from .common import API_URL, HELP_PAGES, _api_keys_page, page, redirect, tenant_of

router = APIRouter()


@router.get("/help", response_class=HTMLResponse)
@router.get("/help/{slug}", response_class=HTMLResponse)
def help_page(request: Request, slug: str = "overview"):
    if slug not in HELP_PAGES:
        raise HTTPException(404, "No such help page")
    return page(request, f"help/{slug}.html", chat_url=f"{API_URL}/chat")


@router.post("/api-keys", response_class=HTMLResponse)
def api_keys_create(request: Request, name: str = Form(...), principal_key: str = Form(...),
                    scopes: list[str] = Form(["query"])):
    import re
    import secrets
    t = tenant_of(request)
    principal_key = principal_key.strip()
    scopes = sorted({s for s in scopes if s in ("query", "ingest")})
    if not scopes:
        return redirect("/api-keys", err="Choose at least one permission for the key.")
    if not re.fullmatch(r"(user|service):[A-Za-z0-9._@-]{1,80}", principal_key):
        return redirect("/api-keys", err="The user must look like user:alex or service:chat-page.")
    key = "rag_" + secrets.token_urlsafe(32)
    with db.tx() as conn:
        conn.execute("""INSERT INTO rag.principals (tenant_id, kind, key, display_name) VALUES (%s, %s, %s, %s)
                        ON CONFLICT (tenant_id, key) DO NOTHING""",
                     (t, principal_key.split(":")[0], principal_key, principal_key.split(":", 1)[1]))
        conn.execute("""INSERT INTO rag.api_keys (tenant_id, principal_key, name, key_prefix, key_hash, scopes)
                        VALUES (%s, %s, %s, %s, %s, %s)""",
                     (t, principal_key, name.strip()[:100], key[:12], hashlib.sha256(key.encode()).hexdigest(),
                      scopes))
    return _api_keys_page(request, new_key=key)


@router.post("/api-keys/{key_id}/revoke")
def api_keys_revoke(request: Request, key_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        n = conn.execute("UPDATE rag.api_keys SET revoked_at = now() WHERE id = %s AND tenant_id = %s "
                         "AND revoked_at IS NULL", (key_id, t)).rowcount
    return redirect("/api-keys", msg="Key revoked. Requests using it are now refused." if n else None,
                    err=None if n else "Key not found or already revoked.")
