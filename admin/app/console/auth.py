"""Sign-in, own password, health check and tenant switching."""
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from .. import accounts, cache, db, storage
from .common import opt_uuid, page, redirect, templates

router = APIRouter()


@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request, next: str = "/"):
    return templates.TemplateResponse(request, "login.html", {"next": next, "err": None})


@router.post("/login")
def login(request: Request, username: str = Form(...), password: str = Form(...), next: str = Form("/")):
    def fail(message: str, status: int = 401):
        return templates.TemplateResponse(request, "login.html", {"next": next, "err": message}, status_code=status)
    try:
        user = accounts.authenticate(username, password, request.client.host if request.client else "unknown")
    except accounts.LoginError as exc:
        return fail(str(exc))
    if user.role != "admin":
        return fail("This account can use the chat page, but not the admin console.", 403)
    request.session.clear()
    request.session.update(user=user.username, user_id=user.user_id, sv=user.session_version,
                           tenant_id=user.tenant_id)
    if user.must_change_password:
        return RedirectResponse("/account/password", status_code=303)
    safe_next = next if next.startswith("/") and not next.startswith("//") else "/"
    return RedirectResponse(safe_next, status_code=303)


@router.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


def _me(request: Request) -> accounts.SignedIn:
    row = db.one("SELECT * FROM rag.login_lookup(%s)", (request.session.get("user"),))
    return accounts.SignedIn(str(row["user_id"]), str(row["tenant_id"]), request.session["user"], row["principal_key"],
                             row["role"], row["display_name"], row["must_change_password"], row["session_version"])


@router.get("/account/password", response_class=HTMLResponse)
def account_password_form(request: Request):
    return page(request, "account_password.html", must_change=_me(request).must_change_password)


@router.post("/account/password")
def account_password(request: Request, current: str = Form(...), new: str = Form(...), confirm: str = Form(...)):
    me = _me(request)
    if new != confirm:
        return redirect("/account/password", err="The new passwords don't match.")
    try:
        version = accounts.change_own_password(me, current, new,
                                               request.client.host if request.client else "unknown")
    except accounts.LoginError as exc:
        return redirect("/account/password", err=str(exc))
    request.session["sv"] = version          # this session continues; all others have ended
    return redirect("/", msg="Password changed. You were signed out on other devices.")


@router.get("/health")
def health():
    try:
        db.one("SELECT 1 AS ok")
        db_ok = True
    except Exception:
        db_ok = False
    return JSONResponse({"postgres": db_ok, "redis": cache.health(), "minio": storage.health()})


@router.get("/switch-tenant")
def switch_tenant(request: Request, tenant_id: str, back: str = "/"):
    if db.one("SELECT 1 AS ok FROM rag.tenants WHERE id = %s", (opt_uuid(tenant_id),)):
        request.session["tenant_id"] = tenant_id
    safe_back = back if back.startswith("/") and not back.startswith("//") else "/"
    # pages for a specific object belong to the old tenant, so go to the section list instead
    section = "/" + safe_back.strip("/").split("/")[0] if safe_back != "/" else "/"
    return redirect(section, msg="Switched tenant.")
