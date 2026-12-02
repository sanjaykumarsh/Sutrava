"""The Groups pages (change 0016): create, rename, members (people and nested groups), where used, delete."""
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
TENANT = "00000000-0000-0000-0000-000000000001"
KB_ID = "00000000-0000-0000-0000-0000000000b1"
PERSON = f"user:grp-person-{SUFFIX}"


@pytest.fixture(scope="module")
def console():
    with TestClient(app) as c:
        r = c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]},
                   follow_redirects=False)
        assert r.status_code == 303
        with db.tx() as conn:
            conn.execute("INSERT INTO rag.principals (tenant_id, kind, key, display_name) VALUES (%s, 'user', %s, 'Grp person')",
                         (TENANT, PERSON))
        try:
            yield c
        finally:
            with db.tx() as conn:
                conn.execute("DELETE FROM rag.sources WHERE name LIKE %s", (f"%{SUFFIX}%",))
                conn.execute("DELETE FROM rag.principals WHERE tenant_id = %s AND key LIKE %s", (TENANT, f"%{SUFFIX}%"))


def _create(console, name):
    r = console.post("/groups", data={"name": name}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/groups/"), r.headers["location"]
    return r.headers["location"].split("?")[0].rsplit("/", 1)[1]


def _id(key):
    return db.one("SELECT id::text FROM rag.principals WHERE tenant_id = %s AND key = %s", (TENANT, key))["id"]


def test_groups_page_is_in_the_sidebar_and_lists_groups(console):
    gid = _create(console, f"Finance {SUFFIX}")
    page = console.get("/groups").text
    assert 'href="/groups"' in page and f"group:finance-{SUFFIX}" in page and f"/groups/{gid}" in page
    assert console.post("/groups", data={"name": f"finance {SUFFIX}"}, follow_redirects=False).headers["location"] \
        .startswith("/groups?err=")                                     # same key twice


def test_rename_keeps_the_key(console):
    gid = _create(console, f"Rename me {SUFFIX}")
    console.post(f"/groups/{gid}/rename", data={"name": f"Renamed {SUFFIX}"})
    row = db.one("SELECT key, display_name FROM rag.principals WHERE id = %s", (gid,))
    assert row["key"] == f"group:rename-me-{SUFFIX}" and row["display_name"] == f"Renamed {SUFFIX}"


def test_members_people_and_nested_groups_without_loops(console):
    outer = _create(console, f"Outer {SUFFIX}")
    inner = _create(console, f"Inner {SUFFIX}")
    person = _id(PERSON)
    console.post(f"/groups/{inner}/members", data={"member_id": person})
    console.post(f"/groups/{outer}/members", data={"member_id": inner})
    page = console.get(f"/groups/{outer}").text
    assert f"group:inner-{SUFFIX}" in page and "Members (1)" in page
    assert f"group:outer-{SUFFIX}" in console.get(f"/groups/{inner}").text      # "inside" list
    # the person now reaches the outer group's documents through the inner group
    with db.tx() as conn:
        conn.execute("SELECT rag.set_request_context(%s, %s)", (TENANT, PERSON))
        principals = conn.execute("SELECT current_setting('app.principals') AS p").fetchone()["p"]
    assert f"group:outer-{SUFFIX}" in principals
    r = console.post(f"/groups/{inner}/members", data={"member_id": outer}, follow_redirects=False)
    assert "err=" in r.headers["location"] and "can%27t+also+be+inside" in r.headers["location"]
    console.post(f"/groups/{inner}/members/{person}/remove")
    assert "Members (0)" in console.get(f"/groups/{inner}").text


def test_a_group_in_use_cant_be_deleted_and_needs_confirmation(console):
    gid = _create(console, f"Used {SUFFIX}")
    key = f"group:used-{SUFFIX}"
    console.post(f"/kbs/{KB_ID}/sources", data={"kind": "upload", "name": f"src {SUFFIX}", "default_acl": key})
    page = console.get(f"/groups/{gid}").text
    assert "1 source(s)" in page and f"src {SUFFIX}" in page
    r = console.post(f"/groups/{gid}/delete", data={"confirm": key}, follow_redirects=False)
    assert "still+used" in r.headers["location"]
    with db.tx() as conn:
        conn.execute("DELETE FROM rag.sources WHERE name = %s", (f"src {SUFFIX}",))
    r = console.post(f"/groups/{gid}/delete", data={"confirm": "wrong"}, follow_redirects=False)
    assert "Type+" in r.headers["location"]
    r = console.post(f"/groups/{gid}/delete", data={"confirm": key}, follow_redirects=False)
    assert r.headers["location"].startswith("/groups?msg=")
    assert not db.one("SELECT 1 AS ok FROM rag.principals WHERE id = %s", (gid,))


def test_another_tenants_group_is_not_found(console):
    r = console.get(f"/groups/{uuid.uuid4()}", follow_redirects=False)
    assert r.status_code == 303 and "not+found" in r.headers["location"].lower()
