"""Saved filters (change 0027): each person's named folders and tags per knowledge base.

Everything here runs inside the caller's request context, so row-level security keeps each person to their own
filters (rag.saved_filters, policy own_rows). A filter becomes the request's search scope via
db.request_context(..., scope=...), and the database then hides everything outside it (db/init/36-saved-filters.sql).
"""
from __future__ import annotations

import uuid

from psycopg.errors import UniqueViolation

from . import db

MAX_NAME = 80
MAX_ITEMS = 50
MAX_FOLDER = 500
MAX_TAG = 100
MAX_FILTERS = 50


def _uuid(value: str | None) -> str | None:
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError):
        return None


def clean_scope(folders: list[str] | None, tags: list[str] | None) -> tuple[list[str], list[str]]:
    """Trimmed, de-duplicated folders (without leading or trailing '/') and tags. Raises ValueError on a limit."""
    out_f, out_t = [], []
    for raw in folders or []:
        f = str(raw).strip().strip("/").strip()
        if len(f) > MAX_FOLDER:
            raise ValueError(f"A folder can be at most {MAX_FOLDER} characters.")
        if f and f not in out_f:
            out_f.append(f)
    for raw in tags or []:
        t = str(raw).strip()
        if len(t) > MAX_TAG:
            raise ValueError(f"A tag can be at most {MAX_TAG} characters.")
        if t and t not in out_t:
            out_t.append(t)
    if len(out_f) > MAX_ITEMS or len(out_t) > MAX_ITEMS:
        raise ValueError(f"A filter can have at most {MAX_ITEMS} folders and {MAX_ITEMS} tags.")
    return out_f, out_t


def clean(name: str, folders: list[str] | None, tags: list[str] | None) -> tuple[str, list[str], list[str]]:
    """A valid filter's name, folders and tags. Raises ValueError with a message for people."""
    name = " ".join(str(name or "").split())
    if not 1 <= len(name) <= MAX_NAME:
        raise ValueError(f"Give the filter a name of 1 to {MAX_NAME} characters.")
    f, t = clean_scope(folders, tags)
    if not f and not t:
        raise ValueError("Choose at least one folder or tag.")
    return name, f, t


def _row(r: dict) -> dict:
    return {"id": str(r["id"]), "knowledge_base_id": str(r["knowledge_base_id"]), "name": r["name"],
            "folders": list(r["folders"]), "tags": list(r["tags"]),
            "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None}


def list_filters(kb_id: str | None) -> list[dict]:
    rows = db.all_rows("""SELECT * FROM rag.saved_filters WHERE (%s::uuid IS NULL OR knowledge_base_id = %s::uuid)
                          ORDER BY lower(name)""", (kb_id, kb_id))
    return [_row(r) for r in rows]


def create(tenant_id: str, user_key: str, kb_id: str, name: str, folders, tags) -> dict:
    name, folders, tags = clean(name, folders, tags)
    with db.tx() as conn:
        n = conn.execute("SELECT count(*) AS n FROM rag.saved_filters WHERE knowledge_base_id = %s",
                         (kb_id,)).fetchone()["n"]
        if n >= MAX_FILTERS:
            raise ValueError(f"You can save at most {MAX_FILTERS} filters per knowledge base. Delete one first.")
        try:
            with conn.transaction():
                row = conn.execute("""INSERT INTO rag.saved_filters (tenant_id, knowledge_base_id, principal_key, name,
                                                                     folders, tags)
                                      VALUES (%s, %s, %s, %s, %s, %s) RETURNING *""",
                                   (tenant_id, kb_id, user_key, name, folders, tags)).fetchone()
        except UniqueViolation:
            raise ValueError(f'You already have a filter called "{name}" here.')
    return _row(row)


def update(filter_id: str, name: str, folders, tags) -> dict:
    """Raises LookupError for an unknown id (or someone else's: row-level security hides it)."""
    fid = _uuid(filter_id)
    if not fid:
        raise LookupError(filter_id)
    name, folders, tags = clean(name, folders, tags)
    try:
        row = db.one("""UPDATE rag.saved_filters SET name = %s, folders = %s, tags = %s, updated_at = now()
                        WHERE id = %s RETURNING *""", (name, folders, tags, fid))
    except UniqueViolation:
        raise ValueError(f'You already have a filter called "{name}" here.')
    if not row:
        raise LookupError(filter_id)
    return _row(row)


def delete(filter_id: str) -> bool:
    fid = _uuid(filter_id)
    return bool(fid and db.one("DELETE FROM rag.saved_filters WHERE id = %s RETURNING 1 AS x", (fid,)))


def resolve(kb_id: str, filter_ref: str | None, folders: list[str] | None = None,
            tags: list[str] | None = None) -> dict | None:
    """The search scope for a request: a saved filter of the caller in this knowledge base (by id or name), or the
    folders and tags given directly, or None. Raises LookupError for an unknown filter, ValueError for both at once
    or a limit."""
    given = bool(folders) or bool(tags)
    if filter_ref and given:
        raise ValueError("Send either a saved filter or folders and tags, not both.")
    if filter_ref:
        fid = _uuid(filter_ref)
        row = db.one("""SELECT * FROM rag.saved_filters WHERE knowledge_base_id = %s
                          AND (id = %s::uuid OR (%s::uuid IS NULL AND name = %s))
                        LIMIT 1""", (kb_id, fid, fid, filter_ref))
        if not row:
            raise LookupError(filter_ref)
        return {"id": str(row["id"]), "name": row["name"], "folders": list(row["folders"]), "tags": list(row["tags"])}
    if given:
        f, t = clean_scope(folders, tags)
        if f or t:
            return {"id": None, "name": None, "folders": f, "tags": t}
    return None


def folder_tree(kb_id: str) -> dict:
    """Every folder (and parent folder) holding an active, non-wiki document the caller may read, and their tags."""
    rows = db.all_rows("""SELECT external_id, tags FROM rag.documents
                          WHERE knowledge_base_id = %s AND status = 'active'
                            AND coalesce(metadata->>'wiki', '') <> 'true'""", (kb_id,))
    folders, tags = set(), set()
    for r in rows:
        parts = (r["external_id"] or "").split("/")[:-1]
        for i in range(1, len(parts) + 1):
            folders.add("/".join(parts[:i]))
        tags.update(r["tags"] or [])
    return {"folders": sorted(folders), "tags": sorted(tags)}
