"""Users."""
import re
from uuid import UUID

import psycopg
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import accounts, db
from .common import FormError, _insert_user, _set_groups, page, redirect, tenant_of

router = APIRouter()


def _groups(tenant_id: str) -> list[dict]:
    return db.all_rows("""SELECT p.id::text, p.key, coalesce(p.display_name, p.key) AS name,
                                 (SELECT count(*) FROM rag.principal_memberships m WHERE m.group_id = p.id) AS members
                          FROM rag.principals p WHERE p.tenant_id = %s AND p.kind = 'group' ORDER BY p.key""",
                       (tenant_id,))


def _users_page(request: Request, new_password: dict | None = None):
    t = tenant_of(request)
    rows = db.all_rows("""
        SELECT u.id::text, u.username, u.display_name, u.email, u.role, u.is_platform_admin, u.is_active, u.must_change_password,
               u.last_login_at, u.locked_until > now() AS locked, u.created_at,
               coalesce((SELECT array_agg(g.key ORDER BY g.key) FROM rag.principal_memberships m
                         JOIN rag.principals p ON p.id = m.member_id AND p.key = u.principal_key AND p.tenant_id = u.tenant_id
                         JOIN rag.principals g ON g.id = m.group_id), '{}') AS groups
        FROM rag.users u WHERE u.tenant_id = %s ORDER BY u.username""", (t,))
    return page(request, "users.html", rows=rows, groups=_groups(t), new_password=new_password,
                me=request.session.get("user"))


@router.get("/users", response_class=HTMLResponse)
def users_list(request: Request):
    return _users_page(request)


@router.post("/users", response_class=HTMLResponse)
def users_create(request: Request, username: str = Form(...), display_name: str = Form(""), email: str = Form(""),
                 role: str = Form("member"), groups: list[str] = Form([]), tenant_id: str = Form("")):
    import re
    t = tenant_of(request)
    if tenant_id and tenant_id != t:       # the form was for another tenant (switched in another tab)
        return redirect("/users", err="The selected tenant changed since this form was opened. Check the tenant and try again.")
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9._-]{2,40}", username):
        return redirect("/users", err="Usernames use 2-40 lowercase letters, numbers, dots, dashes or underscores.")
    if role not in ("admin", "member"):
        return redirect("/users", err="Unknown role.")
    try:
        with db.tx() as conn:
            temp = _insert_user(conn, t, username, display_name, email, role, groups)
    except psycopg.errors.UniqueViolation:
        return redirect("/users", err=f"The username '{username}' is already taken.")
    return _users_page(request, new_password={"username": username, "password": temp, "new": True})


def _target_user(conn, user_id: UUID, tenant_id: str, request: Request) -> dict:
    row = conn.execute("SELECT * FROM rag.users WHERE id = %s AND tenant_id = %s FOR UPDATE",
                       (user_id, tenant_id)).fetchone()
    if not row:
        raise FormError("User not found in this tenant.")
    if row["is_platform_admin"] and not getattr(request.state, "is_platform_admin", False):
        raise FormError("Only a platform admin can change a platform admin's account.")
    return row


def _other_active_admins(conn, user_id, tenant_id: str) -> int:
    """Other active admins of the same tenant: every tenant keeps at least one."""
    return conn.execute("SELECT count(*) AS n FROM rag.users WHERE role = 'admin' AND is_active AND id <> %s "
                        "AND tenant_id = %s", (user_id, tenant_id)).fetchone()["n"]


def _other_platform_admins(conn, user_id) -> int:
    return conn.execute("SELECT count(*) AS n FROM rag.users WHERE is_platform_admin AND is_active AND id <> %s",
                        (user_id,)).fetchone()["n"]


@router.post("/users/{user_id}")
def users_update(request: Request, user_id: UUID, display_name: str = Form(""), email: str = Form(""),
                 role: str = Form("member"), is_active: str | None = Form(None), groups: list[str] = Form([]),
                 is_platform_admin: str | None = Form(None)):
    t = tenant_of(request)
    active = bool(is_active)
    if role not in ("admin", "member"):
        return redirect("/users", err="Unknown role.")
    try:
        with db.tx() as conn:
            user = _target_user(conn, user_id, t, request)
            # only a platform admin's form has the box; for anyone else the flag stays as it was (always false)
            platform = bool(is_platform_admin) if getattr(request.state, "is_platform_admin", False) \
                else user["is_platform_admin"]
            if platform and role != "admin":
                raise FormError("A platform admin needs the admin role.")
            removing_admin = user["role"] == "admin" and user["is_active"] and (role != "admin" or not active)
            removing_platform = user["is_platform_admin"] and user["is_active"] and (not platform or not active)
            if (removing_admin or removing_platform) and user["username"] == request.session.get("user"):
                raise FormError("You can't remove your own admin access or disable your own account.")
            if removing_admin and not _other_active_admins(conn, user_id, t):
                raise FormError("This is the tenant's last active admin. Make someone else an admin first.")
            if removing_platform and not _other_platform_admins(conn, user_id):
                raise FormError("This is the last platform admin. Make someone else a platform admin first.")
            ends_sessions = (not active and user["is_active"]) or role != user["role"] \
                or platform != user["is_platform_admin"]
            conn.execute("""UPDATE rag.users SET display_name = %s, email = %s, role = %s, is_active = %s,
                                   is_platform_admin = %s, session_version = session_version + %s WHERE id = %s""",
                         (display_name.strip() or None, email.strip() or None, role, active, platform,
                          1 if ends_sessions else 0, user_id))
            _set_groups(conn, t, user["principal_key"], groups)
    except FormError as exc:
        return redirect("/users", err=str(exc))
    return redirect("/users", msg=f"Saved {user['username']}." + (" They were signed out everywhere." if ends_sessions else ""))


@router.post("/users/{user_id}/reset-password", response_class=HTMLResponse)
def users_reset_password(request: Request, user_id: UUID):
    t = tenant_of(request)
    temp = accounts.temporary_password()
    try:
        with db.tx() as conn:
            user = _target_user(conn, user_id, t, request)
            conn.execute("""UPDATE rag.users SET password_hash = %s, must_change_password = true, failed_attempts = 0,
                                   locked_until = NULL, session_version = session_version + 1,
                                   password_changed_at = now() WHERE id = %s""",
                         (accounts.hash_password(temp), user_id))
    except FormError as exc:
        return redirect("/users", err=str(exc))
    return _users_page(request, new_password={"username": user["username"], "password": temp, "new": False})


@router.post("/users/{user_id}/sign-out")
def users_sign_out(request: Request, user_id: UUID):
    t = tenant_of(request)
    try:
        with db.tx() as conn:
            user = _target_user(conn, user_id, t, request)
            conn.execute("UPDATE rag.users SET session_version = session_version + 1 WHERE id = %s", (user_id,))
    except FormError as exc:
        return redirect("/users", err=str(exc))
    return redirect("/users", msg=f"{user['username']} was signed out on every device.")
