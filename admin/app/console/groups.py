"""Groups (change 0016)."""
import re
from uuid import UUID

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import db
from .common import FormError, page, redirect, tenant_of

router = APIRouter()


_GROUP_USE = """
    SELECT (SELECT count(*) FROM rag.documents d WHERE d.tenant_id = %(t)s AND d.status <> 'deleted'
              AND %(k)s = ANY(d.acl)) AS documents,
           (SELECT count(*) FROM rag.sources s WHERE s.tenant_id = %(t)s AND %(k)s = ANY(s.default_acl)) AS sources,
           (SELECT count(*) FROM rag.structured_datasets x WHERE x.tenant_id = %(t)s AND %(k)s = ANY(x.acl)) AS tables,
           (SELECT count(*) FROM rag.wiki_pages w WHERE w.tenant_id = %(t)s AND %(k)s = ANY(w.acl)) AS wiki_pages"""


def _group(conn, group_id: UUID, tenant_id: str) -> dict:
    g = conn.execute("""SELECT id::text, key, coalesce(display_name, key) AS name, created_at FROM rag.principals
                        WHERE id = %s AND tenant_id = %s AND kind = 'group'""", (group_id, tenant_id)).fetchone()
    if not g:
        raise FormError("Group not found in this tenant.")
    return g


@router.get("/groups", response_class=HTMLResponse)
def groups_list(request: Request):
    t = tenant_of(request)
    rows = db.all_rows("""
        SELECT p.id::text, p.key, coalesce(p.display_name, p.key) AS name,
               (SELECT count(*) FROM rag.principal_memberships m JOIN rag.principals u ON u.id = m.member_id
                 WHERE m.group_id = p.id AND u.kind <> 'group') AS people,
               (SELECT count(*) FROM rag.principal_memberships m JOIN rag.principals u ON u.id = m.member_id
                 WHERE m.group_id = p.id AND u.kind = 'group') AS subgroups,
               (SELECT count(*) FROM rag.documents d WHERE d.tenant_id = p.tenant_id AND d.status <> 'deleted'
                 AND p.key = ANY(d.acl)) AS documents
        FROM rag.principals p WHERE p.tenant_id = %s AND p.kind = 'group' ORDER BY lower(coalesce(p.display_name, p.key))""",
                       (t,))
    return page(request, "groups.html", rows=rows)


@router.post("/groups")
def groups_create(request: Request, name: str = Form(...)):
    import re
    t = tenant_of(request)
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")[:40]
    if not slug:
        return redirect("/groups", err="Give the group a name.")
    with db.tx() as conn:
        row = conn.execute("""INSERT INTO rag.principals (tenant_id, kind, key, display_name) VALUES (%s, 'group', %s, %s)
                              ON CONFLICT (tenant_id, key) DO NOTHING RETURNING id::text""",
                           (t, f"group:{slug}", name.strip())).fetchone()
    if not row:
        return redirect("/groups", err=f"The group group:{slug} already exists.")
    return redirect(f"/groups/{row['id']}", msg=f"Group group:{slug} created. Add members, then use the key in permissions.")


@router.get("/groups/{group_id}", response_class=HTMLResponse)
def group_detail(request: Request, group_id: UUID):
    t = tenant_of(request)
    try:
        with db.tx() as conn:
            g = _group(conn, group_id, t)
            members = conn.execute("""
                SELECT u.id::text, u.kind, u.key, coalesce(u.display_name, u.key) AS name
                FROM rag.principal_memberships m JOIN rag.principals u ON u.id = m.member_id
                WHERE m.group_id = %s ORDER BY u.kind DESC, u.key""", (group_id,)).fetchall()
            member_of = conn.execute("""
                SELECT p.id::text, p.key, coalesce(p.display_name, p.key) AS name
                FROM rag.principal_memberships m JOIN rag.principals p ON p.id = m.group_id
                WHERE m.member_id = %s ORDER BY p.key""", (group_id,)).fetchall()
            in_group = {m["id"] for m in members}
            candidates = [c for c in conn.execute("""
                SELECT id::text, kind, key, coalesce(display_name, key) AS name FROM rag.principals
                WHERE tenant_id = %s AND kind IN ('user', 'group', 'service') AND id <> %s AND is_active
                ORDER BY kind DESC, key""", (t, group_id)).fetchall() if c["id"] not in in_group]
            use = conn.execute(_GROUP_USE, {"t": t, "k": g["key"]}).fetchone()
            sources = conn.execute("SELECT id::text, name FROM rag.sources WHERE tenant_id = %s AND %s = ANY(default_acl) "
                                   "ORDER BY name", (t, g["key"])).fetchall()
    except FormError as exc:
        return redirect("/groups", err=str(exc))
    return page(request, "group.html", g=g, members=members, member_of=member_of, candidates=candidates,
                use=use, sources=sources, in_use=any(use.values()))


@router.post("/groups/{group_id}/rename")
def group_rename(request: Request, group_id: UUID, name: str = Form(...)):
    t = tenant_of(request)
    if not name.strip():
        return redirect(f"/groups/{group_id}", err="Give the group a name.")
    try:
        with db.tx() as conn:
            g = _group(conn, group_id, t)
            conn.execute("UPDATE rag.principals SET display_name = %s, updated_at = now() WHERE id = %s",
                         (name.strip()[:120], group_id))
    except FormError as exc:
        return redirect("/groups", err=str(exc))
    return redirect(f"/groups/{group_id}", msg=f"Renamed. The key {g['key']} stays the same, so permissions keep working.")


@router.post("/groups/{group_id}/members")
def group_add_member(request: Request, group_id: UUID, member_id: UUID = Form(...)):
    t = tenant_of(request)
    try:
        with db.tx() as conn:
            g = _group(conn, group_id, t)
            m = conn.execute("SELECT id, kind, key FROM rag.principals WHERE id = %s AND tenant_id = %s",
                             (member_id, t)).fetchone()
            if not m or str(m["id"]) == g["id"]:
                raise FormError("Choose a person, program or another group of this tenant.")
            # a group can't end up inside itself: refuse if this group is already (indirectly) a member of the new one
            loop = conn.execute("""
                WITH RECURSIVE inside(id) AS (
                    SELECT member_id FROM rag.principal_memberships WHERE group_id = %(m)s
                    UNION SELECT pm.member_id FROM rag.principal_memberships pm JOIN inside i ON pm.group_id = i.id)
                SELECT 1 FROM inside WHERE id = %(g)s""", {"m": member_id, "g": group_id}).fetchone()
            if loop:
                raise FormError(f"{m['key']} already contains {g['key']}, so it can't also be inside it.")
            conn.execute("""INSERT INTO rag.principal_memberships (tenant_id, group_id, member_id) VALUES (%s, %s, %s)
                            ON CONFLICT DO NOTHING""", (t, group_id, member_id))
    except FormError as exc:
        return redirect(f"/groups/{group_id}", err=str(exc))
    return redirect(f"/groups/{group_id}", msg=f"Added {m['key']}. They can read what {g['key']} can read from their next question.")


@router.post("/groups/{group_id}/members/{member_id}/remove")
def group_remove_member(request: Request, group_id: UUID, member_id: UUID):
    t = tenant_of(request)
    try:
        with db.tx() as conn:
            g = _group(conn, group_id, t)
            n = conn.execute("DELETE FROM rag.principal_memberships WHERE group_id = %s AND member_id = %s AND tenant_id = %s",
                             (group_id, member_id, t)).rowcount
    except FormError as exc:
        return redirect("/groups", err=str(exc))
    return redirect(f"/groups/{group_id}", msg="Removed from the group." if n else None,
                    err=None if n else "That member wasn't in the group.")


@router.post("/groups/{group_id}/delete")
def group_delete(request: Request, group_id: UUID, confirm: str = Form("")):
    t = tenant_of(request)
    try:
        with db.tx() as conn:
            g = _group(conn, group_id, t)
            if confirm.strip() != g["key"]:
                raise FormError(f"Type {g['key']} to confirm deleting the group.")
            use = conn.execute(_GROUP_USE, {"t": t, "k": g["key"]}).fetchone()
            if any(use.values()):
                raise FormError(f"{g['key']} is still used in permissions ({use['documents']} documents, {use['sources']} "
                                f"sources, {use['tables']} spreadsheet tables, {use['wiki_pages']} wiki pages). "
                                "Take it out of those permissions first.")
            conn.execute("DELETE FROM rag.principals WHERE id = %s", (group_id,))     # memberships go with it
    except FormError as exc:
        return redirect(f"/groups/{group_id}", err=str(exc))
    return redirect("/groups", msg=f"Deleted {g['key']}.")
