"""Permissions in bulk (change 0017)."""
from uuid import UUID

from fastapi import APIRouter, Form, Request

from .. import cache, db, ingest
from .common import opt_uuid, parse_list, redirect, tenant_of

router = APIRouter()


def _unknown_keys(conn, tenant_id: str, keys: list[str]) -> list[str]:
    known = {r["key"] for r in conn.execute("SELECT key FROM rag.principals WHERE tenant_id = %s AND key = ANY(%s)",
                                            (tenant_id, keys)).fetchall()}
    return [k for k in keys if k != "public" and k not in known]


ACL_MODES = {"add": "added to", "remove": "removed from", "replace": "set on"}


@router.post("/kbs/{kb_id}/permissions")
def kb_permissions(request: Request, kb_id: UUID, mode: str = Form(...), keys: str = Form(""),
                   target: str = Form("ticked"), folder: str = Form(""), document_ids: list[str] = Form([])):
    """Add, remove or set permission keys on ticked documents, or on every document in a folder (and its sub-folders)."""
    t = tenant_of(request)
    back = f"/kbs/{kb_id}#documents"
    key_list = list(dict.fromkeys(parse_list(keys)))
    if mode not in ACL_MODES:
        return redirect(back, err="Choose add, remove or replace.")
    if not key_list:
        return redirect(back, err="Give at least one permission key, e.g. group:finance.")
    with db.tx() as conn:
        bad = ingest.acl_problem(conn, t, key_list) if mode != "remove" else None
    if bad:
        return redirect(back, err=bad)
    where, params = "d.knowledge_base_id = %(kb)s AND d.tenant_id = %(t)s AND d.status <> 'deleted'", {"kb": kb_id, "t": t}
    if target == "folder":
        folder = folder.strip().strip("/")
        if not folder:
            return redirect(back, err="Choose a folder.")
        where += " AND d.external_id LIKE %(prefix)s"
        params["prefix"] = folder.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
        scope = f"document(s) in folder {folder}"
    else:
        ids = [opt_uuid(d) for d in document_ids if d]
        if not ids:
            return redirect(back, err="Tick at least one document first, or choose a folder.")
        where += " AND d.id = ANY(%(ids)s::uuid[])"
        params["ids"] = ids
        scope = "ticked document(s)"
    params["keys"] = key_list
    with db.tx() as conn:
        if not conn.execute("SELECT 1 FROM rag.knowledge_bases WHERE id = %s AND tenant_id = %s", (kb_id, t)).fetchone():
            return redirect("/kbs", err="Knowledge base not found in this tenant.")
        skipped = 0
        if mode == "replace":
            n = conn.execute(f"UPDATE rag.documents d SET acl = %(keys)s WHERE {where} AND d.acl <> %(keys)s", params).rowcount
        elif mode == "add":
            n = conn.execute(f"""UPDATE rag.documents d SET acl = d.acl || ARRAY(SELECT k FROM unnest(%(keys)s::text[]) k
                                                                         WHERE k <> ALL(d.acl))
                                 WHERE {where} AND NOT d.acl @> %(keys)s""", params).rowcount
        else:   # remove, but never leave a document readable by nobody
            skipped = conn.execute(f"SELECT count(*) AS n FROM rag.documents d WHERE {where} AND d.acl <@ %(keys)s",
                                   params).fetchone()["n"]
            n = conn.execute(f"""UPDATE rag.documents d SET acl = ARRAY(SELECT k FROM unnest(d.acl) k WHERE k <> ALL(%(keys)s))
                                 WHERE {where} AND d.acl && %(keys)s AND NOT d.acl <@ %(keys)s""", params).rowcount
        unknown = _unknown_keys(conn, t, key_list) if mode != "remove" else []
    cache.bump_config_version(kb_id)                        # cached answers may cite them under the old rules
    msg = f"{', '.join(key_list)} {ACL_MODES[mode]} {n} {scope}. Passages, wiki pages and spreadsheet " \
          "tables follow automatically."
    if skipped:
        msg += f" {skipped} document(s) were left alone: removing would leave nobody able to read them."
    if unknown:
        msg += f" Note: {', '.join(unknown)} doesn't exist yet, so it gives nobody access until it's created."
    return redirect(back, msg=msg)


@router.post("/sources/{source_id}/acl")
def source_acl(request: Request, source_id: UUID, default_acl: str = Form(""), apply_existing: str | None = Form(None)):
    """A source's default permissions for documents it brings in later; optionally set them on its documents now."""
    t = tenant_of(request)
    keys = list(dict.fromkeys(parse_list(default_acl)))
    with db.tx() as conn:
        src = conn.execute("SELECT name, knowledge_base_id FROM rag.sources WHERE id = %s AND tenant_id = %s",
                           (source_id, t)).fetchone()
        if not src:
            return redirect("/kbs", err="Source not found in this tenant.")
        back = f"/kbs/{src['knowledge_base_id']}"
        if not keys:
            return redirect(back, err="Give at least one permission key, e.g. public or group:hr.")
        if bad := ingest.acl_problem(conn, t, keys):
            return redirect(back, err=bad)
        conn.execute("UPDATE rag.sources SET default_acl = %s WHERE id = %s", (keys, source_id))
        n = conn.execute("UPDATE rag.documents SET acl = %s WHERE source_id = %s AND tenant_id = %s "
                         "AND status <> 'deleted' AND acl <> %s", (keys, source_id, t, keys)).rowcount if apply_existing else 0
        unknown = _unknown_keys(conn, t, keys)
    if n:
        cache.bump_config_version(src["knowledge_base_id"])
    msg = f"Default permissions of {src['name']} are now {', '.join(keys)}."
    msg += f" Also set on {n} of its existing document(s)." if apply_existing else " Existing documents keep theirs."
    if unknown:
        msg += f" Note: {', '.join(unknown)} doesn't exist yet, so it gives nobody access until it's created."
    return redirect(back, msg=msg)
