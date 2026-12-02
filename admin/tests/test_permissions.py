"""Permissions in bulk (change 0017): ticked documents or a folder, add / remove / replace keys, and a source's
editable default permissions. Documents are inserted straight into a test source; everything is removed at the end."""
import os
import uuid
from urllib.parse import unquote_plus

import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
TENANT = "00000000-0000-0000-0000-000000000001"
KB_ID = "00000000-0000-0000-0000-0000000000b1"
GROUP = f"group:perm-{SUFFIX}"
PATHS = [f"perm-{SUFFIX}/x/a.md", f"perm-{SUFFIX}/x/sub/b.md", f"perm-{SUFFIX}/y/c.md"]


@pytest.fixture(scope="module")
def console():
    with TestClient(app) as c:
        r = c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]},
                   follow_redirects=False)
        assert r.status_code == 303
        c.post(f"/kbs/{KB_ID}/sources", data={"kind": "upload", "name": f"perm src {SUFFIX}", "default_acl": "public"})
        with db.tx() as conn:
            src = conn.execute("SELECT id FROM rag.sources WHERE name = %s", (f"perm src {SUFFIX}",)).fetchone()["id"]
            for p in PATHS:
                conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title, acl, status)
                                VALUES (%s, %s, %s, %s, %s, '{public}', 'active')""", (TENANT, KB_ID, src, p, p))
            conn.execute("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'group', %s)", (TENANT, GROUP))
        try:
            yield c
        finally:
            with db.tx() as conn:
                conn.execute("DELETE FROM rag.documents WHERE external_id LIKE %s", (f"perm-{SUFFIX}/%",))
                conn.execute("DELETE FROM rag.sources WHERE name = %s", (f"perm src {SUFFIX}",))
                conn.execute("DELETE FROM rag.principals WHERE tenant_id = %s AND key = %s", (TENANT, GROUP))


def _acl(path):
    return db.one("SELECT acl FROM rag.documents WHERE external_id = %s", (path,))["acl"]


def _apply(console, **data):
    r = console.post(f"/kbs/{KB_ID}/permissions", data=data, follow_redirects=False)
    assert r.status_code == 303
    return unquote_plus(r.headers["location"])


def test_the_kb_page_offers_folders_and_known_keys(console):
    page = console.get(f"/kbs/{KB_ID}").text
    assert f'<option value="perm-{SUFFIX}/x">' in page and f'<option value="perm-{SUFFIX}/x/sub">' in page
    # change 0028: keys are ticked in a picker of real keys (a checkbox per key), not suggested in a datalist
    assert f'type="checkbox" value="{GROUP}"' in page and 'action="/kbs/' in page and "/permissions" in page


def test_add_to_a_folder_includes_sub_folders_only(console):
    msg = _apply(console, target="folder", folder=f"perm-{SUFFIX}/x", mode="add", keys=f"{GROUP}, user:nobody-{SUFFIX}")
    assert "2 document(s) in folder" in msg and f"user:nobody-{SUFFIX} doesn't exist yet" in msg
    assert _acl(PATHS[0]) == ["public", GROUP, f"user:nobody-{SUFFIX}"] and GROUP in _acl(PATHS[1])
    assert _acl(PATHS[2]) == ["public"]


def test_remove_never_leaves_a_document_readable_by_nobody(console):
    _apply(console, target="folder", folder=f"perm-{SUFFIX}/x", mode="remove", keys=f"public, user:nobody-{SUFFIX}")
    assert _acl(PATHS[0]) == [GROUP] and _acl(PATHS[1]) == [GROUP]
    msg = _apply(console, target="folder", folder=f"perm-{SUFFIX}/x", mode="remove", keys=GROUP)
    assert "2 document(s) were left alone" in msg and _acl(PATHS[0]) == [GROUP]


def test_replace_on_ticked_documents(console):
    c_id = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (PATHS[2],))["id"]
    _apply(console, target="ticked", document_ids=[c_id], mode="replace", keys=GROUP)
    assert _acl(PATHS[2]) == [GROUP] and _acl(PATHS[0]) == [GROUP]
    assert "Tick at least one" in _apply(console, target="ticked", mode="add", keys=GROUP)


def test_bad_keys_are_refused(console):
    assert "isn't a permission key" in _apply(console, target="folder", folder=f"perm-{SUFFIX}", mode="add", keys="finance")


def test_a_sources_default_permissions_can_be_edited_and_applied(console):
    src = db.one("SELECT id::text FROM rag.sources WHERE name = %s", (f"perm src {SUFFIX}",))["id"]
    r = console.post(f"/sources/{src}/acl", data={"default_acl": f"{GROUP}, public"}, follow_redirects=False)
    assert "Existing documents keep theirs" in unquote_plus(r.headers["location"])
    assert db.one("SELECT default_acl FROM rag.sources WHERE id = %s", (src,))["default_acl"] == [GROUP, "public"]
    assert _acl(PATHS[2]) == [GROUP]
    r = console.post(f"/sources/{src}/acl", data={"default_acl": "public", "apply_existing": "on"}, follow_redirects=False)
    assert "Also set on 3" in unquote_plus(r.headers["location"])
    assert all(_acl(p) == ["public"] for p in PATHS)


def test_an_unknown_or_other_tenants_source_is_not_found(console):
    r = console.post(f"/sources/{uuid.uuid4()}/acl", data={"default_acl": "public"}, follow_redirects=False)
    assert "not+found" in r.headers["location"].lower()
