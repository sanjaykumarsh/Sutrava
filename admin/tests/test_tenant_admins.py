"""Platform admins and tenant admins (change 0014).

A platform admin creates a tenant with its first admin; that tenant admin then signs in and must see only
their own tenant, in the pages and in the database itself. Everything created here is removed at the end.
"""
import os
import re
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
SLUG = f"t-{SUFFIX}"
ADMIN = f"tadmin-{SUFFIX}"
NEW_PASSWORD = f"Lantern-orbit-{SUFFIX}-77"
DEMO_TENANT = "00000000-0000-0000-0000-000000000001"
DEMO_KB = "00000000-0000-0000-0000-0000000000b1"


@pytest.fixture(scope="module")
def clients():
    with TestClient(app) as platform, TestClient(app) as tenant_admin:
        r = platform.post("/login", data={"username": os.environ["ADMIN_USER"],
                                          "password": os.environ["ADMIN_PASSWORD"]}, follow_redirects=False)
        assert r.status_code == 303
        r = platform.post("/tenants", data={"name": f"Test tenant {SUFFIX}", "slug": SLUG, "admin_username": ADMIN,
                                            "create_kb": "on"})
        assert r.status_code == 200 and ADMIN in r.text
        temp = re.search(r"One-time password:\s*<code>([^<]+)</code>", r.text).group(1)
        platform.get(f"/switch-tenant?tenant_id={DEMO_TENANT}")          # back to the demo tenant

        r = tenant_admin.post("/login", data={"username": ADMIN, "password": temp}, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/account/password"
        r = tenant_admin.post("/account/password", data={"current": temp, "new": NEW_PASSWORD,
                                                          "confirm": NEW_PASSWORD}, follow_redirects=False)
        assert r.status_code == 303
        r = tenant_admin.post("/login", data={"username": ADMIN, "password": NEW_PASSWORD}, follow_redirects=False)
        assert r.status_code == 303
        try:
            yield platform, tenant_admin
        finally:
            with db.tx() as conn:
                conn.execute("DELETE FROM rag.tenants WHERE slug = %s", (SLUG,))


def _tenant_id():
    return db.one("SELECT id::text FROM rag.tenants WHERE slug = %s", (SLUG,))["id"]


def test_platform_admin_creates_a_tenant_with_its_first_admin(clients):
    platform, _ = clients
    row = db.one("SELECT role, is_platform_admin, must_change_password, tenant_id::text FROM rag.users "
                 "WHERE username = %s", (ADMIN,))
    assert row["role"] == "admin" and not row["is_platform_admin"] and row["tenant_id"] == _tenant_id()
    page = platform.get("/tenants").text
    assert ADMIN in page and "Platform" in page and "/switch-tenant" in page


def test_tenant_admin_sees_only_their_tenant(clients):
    _, ta = clients
    page = ta.get("/").text
    assert "Tenant admin" in page and f"Test tenant {SUFFIX}" in page
    assert "/switch-tenant" not in page and 'href="/tenants"' not in page and 'href="/models"' not in page
    kbs = ta.get("/kbs").text
    demo_kbs = [r["name"] for r in db.all_rows(       # (both tenants have a "Default knowledge base")
        "SELECT name FROM rag.knowledge_bases WHERE tenant_id = %s AND name NOT IN "
        "(SELECT name FROM rag.knowledge_bases WHERE tenant_id <> %s)", (DEMO_TENANT, DEMO_TENANT))]
    assert demo_kbs and all(name not in kbs for name in demo_kbs)
    users = ta.get("/users").text
    assert os.environ["ADMIN_USER"] not in re.findall(r"<strong>([^<]+)</strong>", users)


@pytest.mark.parametrize("path", ["/tenants", "/models", "/backups", f"/switch-tenant?tenant_id={DEMO_TENANT}"])
def test_platform_pages_are_refused(clients, path):
    _, ta = clients
    r = ta.get(path, follow_redirects=False)
    assert r.status_code == 403 and "platform admin" in r.text.lower()


def test_another_tenants_objects_are_not_reachable_by_id(clients):
    _, ta = clients
    r = ta.get(f"/kbs/{DEMO_KB}", follow_redirects=False)
    assert r.status_code == 303 and "not+found" in r.headers["location"].lower()
    doc = db.one("SELECT id::text FROM rag.documents WHERE tenant_id = %s LIMIT 1", (DEMO_TENANT,))
    if doc:
        r = ta.get(f"/documents/{doc['id']}", follow_redirects=False)
        assert r.status_code in (303, 404)


def test_the_database_keeps_a_tenant_admin_inside_their_tenant(clients):
    token = db.lock_to_tenant(_tenant_id())
    try:
        assert db.one("SELECT count(*) AS n FROM rag.documents WHERE tenant_id = %s", (DEMO_TENANT,))["n"] == 0
        assert db.one("SELECT count(*) AS n FROM rag.users WHERE tenant_id = %s", (DEMO_TENANT,))["n"] == 0
        assert [r["slug"] for r in db.all_rows("SELECT slug FROM rag.tenants")] == [SLUG]
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with db.tx() as conn:
                conn.execute("INSERT INTO rag.retention_rules (tenant_id, kind, days) "
                             "VALUES (%s, 'conversations', 400)", (DEMO_TENANT,))
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with db.tx() as conn:
                conn.execute("UPDATE rag.embedding_models SET notes = notes")
    finally:
        db.unlock_tenant(token)


def test_tenant_admin_cannot_touch_platform_admins_or_grant_platform_access(clients):
    platform, ta = clients
    me = db.one("SELECT id::text FROM rag.users WHERE username = %s", (ADMIN,))["id"]
    r = ta.post(f"/users/{me}", data={"role": "admin", "is_active": "on", "is_platform_admin": "on"},
                follow_redirects=False)
    assert r.status_code == 303
    assert not db.one("SELECT is_platform_admin FROM rag.users WHERE id = %s", (me,))["is_platform_admin"]
    boss = db.one("SELECT id::text FROM rag.users WHERE username = %s", (os.environ["ADMIN_USER"],))["id"]
    r = ta.post(f"/users/{boss}", data={"role": "member"}, follow_redirects=False)
    assert "not+found" in r.headers["location"].lower()                     # not in their tenant at all
    assert db.one("SELECT role FROM rag.users WHERE id = %s", (boss,))["role"] == "admin"


def test_the_last_platform_admin_and_a_tenants_last_admin_are_kept(clients):
    platform, ta = clients
    boss = db.one("SELECT id::text FROM rag.users WHERE username = %s", (os.environ["ADMIN_USER"],))["id"]
    r = platform.post(f"/users/{boss}", data={"role": "admin", "is_active": "on"}, follow_redirects=False)
    assert "err=" in r.headers["location"]                                   # can't drop your own platform access
    assert db.one("SELECT is_platform_admin FROM rag.users WHERE id = %s", (boss,))["is_platform_admin"]
    me = db.one("SELECT id::text FROM rag.users WHERE username = %s", (ADMIN,))["id"]
    r = ta.post(f"/users/{me}", data={"role": "member", "is_active": "on"}, follow_redirects=False)
    assert "err=" in r.headers["location"]


def test_global_strategies_can_be_used_but_not_changed(clients):
    _, ta = clients
    g = db.one("SELECT id::text FROM rag.chunking_strategies WHERE tenant_id IS NULL LIMIT 1")
    assert g and g["id"] in ta.get("/strategies").text
    r = ta.post(f"/strategies/{g['id']}/delete", follow_redirects=False)
    assert r.status_code in (303, 403)
    assert db.one("SELECT 1 AS ok FROM rag.chunking_strategies WHERE id = %s", (g["id"],))


def test_users_page_says_which_tenant_a_new_user_joins(clients):
    platform, ta = clients
    page = platform.get("/users").text
    assert 'name="tenant_id"' in page and "The user is added to this tenant" in page
    page = ta.get("/users").text
    assert f"The user is added to your tenant, <strong>Test tenant {SUFFIX}</strong>" in page
    assert "/switch-tenant" not in page


def test_a_user_form_for_another_tenant_is_refused(clients):
    platform, _ = clients
    r = platform.post("/users", data={"username": f"stale-{SUFFIX}", "role": "member", "tenant_id": _tenant_id()},
                      follow_redirects=False)                      # the platform admin is on the demo tenant
    assert r.status_code == 303 and "tenant+changed" in r.headers["location"]
    assert not db.one("SELECT 1 AS ok FROM rag.users WHERE username = %s", (f"stale-{SUFFIX}",))
