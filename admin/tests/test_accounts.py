"""Local accounts: passwords, lockout, console access, chat sign-in sessions, CSRF, sign-out everywhere."""
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from app import accounts, cache, db
from app.api import app as api_app
from app.main import app as console_app

SUFFIX = uuid.uuid4().hex[:6]
TENANT = "00000000-0000-0000-0000-000000000001"
CHAT = {"X-Requested-With": "rag-chat"}


# --------------------------------------------------------------------------- unit

def test_password_rules():
    assert accounts.password_problems("short", "x")
    assert any("username" in p for p in accounts.password_problems("priya-secret-123", "priya"))
    assert accounts.password_problems("aaaaaaaaaaaa")
    assert accounts.password_problems("password123")
    assert accounts.password_problems("Harbour lamps glow at dusk") == []


def test_hashing_and_temporary_passwords():
    h = accounts.hash_password("Harbour lamps glow at dusk")
    assert h.startswith("$argon2id$") and "Harbour" not in h
    temp = accounts.temporary_password()
    assert len(temp) >= 14 and temp != accounts.temporary_password()


# --------------------------------------------------------------------------- integration

@pytest.fixture(scope="module")
def env():
    cache.r.delete("rag:login:addr:testclient")
    with TestClient(console_app) as console:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        yield {"console": console}
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.users WHERE username LIKE %s", (f"%{SUFFIX}",))
            conn.execute("DELETE FROM rag.principals WHERE key LIKE %s", (f"%{SUFFIX}",))
    cache.r.delete("rag:login:addr:testclient")


def create_user(env, name, role="member", groups=()):
    page = env["console"].post("/users", data={"username": f"{name}{SUFFIX}", "display_name": name.title(),
                                               "role": role, "groups": list(groups)}).text
    return f"{name}{SUFFIX}", page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()


def user_id(username):
    return db.one("SELECT id::text FROM rag.users WHERE username = %s", (username,))["id"]


def chat_login(username, password):
    client = TestClient(api_app)
    client.__enter__()
    r = client.post("/auth/login", json={"username": username, "password": password}, headers=CHAT)
    return client, r


def test_first_admin_was_created_from_the_old_shared_login(env):
    admin = db.one("SELECT role, is_active, password_hash FROM rag.users WHERE username = %s",
                   (os.environ["ADMIN_USER"].lower(),))
    assert admin["role"] == "admin" and admin["is_active"] and admin["password_hash"].startswith("$argon2id$")
    assert env["console"].get("/users").status_code == 200


def test_member_must_set_password_then_can_chat_but_not_use_console(env):
    username, temp = create_user(env, "priya")
    console_attempt = TestClient(console_app).post("/login", data={"username": username, "password": temp})
    assert console_attempt.status_code == 403 and "not the admin console" in console_attempt.text

    client, r = chat_login(username, temp)
    assert r.status_code == 200 and r.json()["must_change_password"] is True
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/v1/me").status_code == 403                      # must choose a password first

    weak = client.post("/auth/password", json={"current": temp, "new": "short"}, headers=CHAT)
    assert weak.status_code == 400
    ok = client.post("/auth/password", json={"current": temp, "new": "Lotus pond at sunrise"}, headers=CHAT)
    assert ok.status_code == 200
    me = client.get("/v1/me").json()
    assert me["user"] == f"user:{username}" and me["signed_in_with"] == "session" and me["display_name"] == "Priya"


def test_cookie_requests_need_the_chat_header(env):
    username, temp = create_user(env, "ravi")
    client, _ = chat_login(username, temp)
    client.post("/auth/password", json={"current": temp, "new": "Lotus pond at sunrise"}, headers=CHAT)
    body = {"knowledge_base": "default", "query": "anything"}
    assert client.post("/v1/search", json=body).status_code == 403          # another site can't do this
    assert client.post("/v1/search", json=body, headers=CHAT).status_code == 200
    assert TestClient(api_app).post("/auth/login", json={"username": username, "password": "x"}).status_code == 403


def test_wrong_passwords_lock_the_account_and_reset_unlocks(env):
    username, temp = create_user(env, "meena")
    client = TestClient(api_app)
    for _ in range(5):
        assert client.post("/auth/login", json={"username": username, "password": "nope-nope-nope"},
                           headers=CHAT).status_code == 401
    locked = client.post("/auth/login", json={"username": username, "password": temp}, headers=CHAT)
    assert locked.status_code == 401 and "locked" in locked.json()["detail"]
    page = env["console"].post(f"/users/{user_id(username)}/reset-password").text
    new_temp = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
    assert client.post("/auth/login", json={"username": username, "password": new_temp}, headers=CHAT).status_code == 200


def test_unknown_user_gets_the_same_message(env):
    r = TestClient(api_app).post("/auth/login", json={"username": "nobody-" + SUFFIX, "password": "whatever-123"},
                                 headers=CHAT)
    assert r.status_code == 401 and r.json()["detail"] == accounts.GENERIC_FAILURE


def test_disable_and_sign_out_everywhere_end_sessions(env):
    username, temp = create_user(env, "anil")
    client, _ = chat_login(username, temp)
    client.post("/auth/password", json={"current": temp, "new": "Lotus pond at sunrise"}, headers=CHAT)
    assert client.get("/v1/me").status_code == 200
    env["console"].post(f"/users/{user_id(username)}/sign-out")
    assert client.get("/v1/me").status_code == 401

    client2, _ = chat_login(username, "Lotus pond at sunrise")
    assert client2.get("/v1/me").status_code == 200
    env["console"].post(f"/users/{user_id(username)}", data={"role": "member"})       # is_active unticked
    assert client2.get("/v1/me").status_code == 401
    assert chat_login(username, "Lotus pond at sunrise")[1].status_code == 401


def test_groups_give_document_access(env):
    env["console"].post("/groups", data={"name": f"Governors {SUFFIX}"})
    group = f"group:governors-{SUFFIX}"
    username, temp = create_user(env, "kavita", groups=[group])
    client, _ = chat_login(username, temp)
    client.post("/auth/password", json={"current": temp, "new": "Lotus pond at sunrise"}, headers=CHAT)
    assert group in client.get("/v1/me").json()["access"]


def test_cannot_remove_own_admin_or_last_admin(env):
    me = user_id(os.environ["ADMIN_USER"].lower())
    r = env["console"].post(f"/users/{me}", data={"role": "member", "is_active": "on"})
    assert "can&#39;t remove your own admin" in r.text or "can't remove your own admin" in r.text
    assert db.one("SELECT role FROM rag.users WHERE id = %s", (me,))["role"] == "admin"


def test_admin_password_change_and_audit_has_no_hashes(env):
    username, temp = create_user(env, "deepa", role="admin")
    console = TestClient(console_app)
    r = console.post("/login", data={"username": username, "password": temp}, follow_redirects=False)
    assert r.headers["location"] == "/account/password"
    assert console.get("/kbs", follow_redirects=False).headers["location"] == "/account/password"
    r = console.post("/account/password", data={"current": temp, "new": "Lotus pond at sunrise",
                                                "confirm": "Lotus pond at sunrise"})
    assert "Password changed" in r.text and console.get("/kbs").status_code == 200
    audit = db.all_rows("SELECT details::text AS d FROM rag.audit_log WHERE object_type = 'users' AND object_id = %s",
                        (user_id(username),))
    assert audit and not any(re.search(r"\$argon2", a["d"]) for a in audit)
