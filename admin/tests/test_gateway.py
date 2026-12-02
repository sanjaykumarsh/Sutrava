"""The APISIX gateway in front of the query API (change 0019). These tests go through the gateway container, as the
browser and scripts do, so they need the full Compose stack running."""
import os
import time
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app as console_app

GATEWAY = os.environ.get("GATEWAY_URL", "http://gateway:9080")
SUFFIX = uuid.uuid4().hex[:8]


@pytest.fixture(scope="module")
def gateway():
    try:
        httpx.get(f"{GATEWAY}/health", timeout=5)
    except httpx.HTTPError:
        pytest.skip("the gateway container isn't running")
    with httpx.Client(base_url=GATEWAY, timeout=60) as c:
        yield c


def test_the_gateway_serves_the_api_without_naming_its_version(gateway):
    r = gateway.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.headers.get("server") == "APISIX"                         # no version number
    page = gateway.get("/chat")
    assert page.status_code == 200 and "content-security-policy" in page.headers   # the app's headers pass through


def test_sign_in_attempts_are_limited_per_address(gateway):
    codes = [gateway.post("/auth/login", json={"username": f"nobody-{SUFFIX}", "password": "wrong-password-1"},
                          headers={"X-Requested-With": "rag-chat"}).status_code for _ in range(12)]
    assert set(codes) <= {401, 429} and codes[-1] == 429      # an earlier run in the same minute may already count
    r = gateway.post("/auth/login", json={"username": f"nobody-{SUFFIX}", "password": "x"})
    assert r.status_code == 429 and "Too many sign-in attempts" in r.text


def test_a_client_cannot_name_its_own_address(gateway):
    # change 0056: the API trusts X-Forwarded-For, so the gateway must replace one the client wrote; otherwise the
    # app's per-address sign-in limit could be dodged by sending a new made-up address each time
    from app import cache
    fake = f"203.0.113.{uuid.uuid4().int % 250 + 1}"
    r = gateway.post("/auth/login", json={"username": f"nobody-xff-{SUFFIX}", "password": "wrong-password-1"},
                     headers={"X-Requested-With": "rag-chat", "X-Forwarded-For": f"{fake}, 198.51.100.7"})
    assert r.status_code in (401, 429)
    counted = [k.decode() if isinstance(k, bytes) else k for k in cache.r.scan_iter("rag:login:addr:*")]
    assert not any(fake in k or "198.51.100.7" in k for k in counted), counted


def test_large_uploads_reach_the_api(gateway):
    # 20 MB of JSON to an endpoint that reads the whole body before answering (a rejected key alone may be
    # answered early, and the connection then closes mid-upload); the gateway must pass it rather than answer 413
    body = b'{"question": "' + b"x" * (20 * 1024 * 1024) + b'", "knowledge_base": "default"}'
    r = gateway.post("/v1/search", content=body, headers={"Authorization": "Bearer not-a-real-key",
                                                            "Content-Type": "application/json"})
    assert r.status_code in (401, 422)                                  # the API answered, not the gateway (413)


def test_answers_stream_through_the_gateway(gateway):
    with TestClient(console_app) as console:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        page = console.post("/api-keys", data={"name": f"gateway test {SUFFIX}", "principal_key": f"user:gw-{SUFFIX}"}).text
        key = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
    try:
        kb = gateway.get("/v1/knowledge-bases", headers={"Authorization": f"Bearer {key}"}).json()
        kb_id = (kb.get("knowledge_bases") if isinstance(kb, dict) else kb)[0]["id"]
        arrivals = []
        with gateway.stream("POST", "/v1/chat", headers={"Authorization": f"Bearer {key}"},
                            json={"knowledge_base": kb_id, "question": f"gateway streaming check {SUFFIX}",
                                  "stream": True}) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            for _ in r.iter_lines():
                arrivals.append(time.monotonic())
        assert len(arrivals) >= 2                                       # events, not one buffered blob
    finally:
        from app import db
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.api_keys WHERE name = %s", (f"gateway test {SUFFIX}",))
            conn.execute("DELETE FROM rag.conversations WHERE principal_key = %s", (f"user:gw-{SUFFIX}",))
