"""The dashboard's Questions section (change 0021): the last 7 days of questions at a glance."""
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db
from app.console.common import _create_kb
from app.console.dashboard import _dashboard_questions
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
TENANT = "00000000-0000-0000-0000-000000000001"


@pytest.fixture(scope="module")
def kb():
    with db.tx() as conn:
        kb_id = str(_create_kb(conn, TENANT, f"dash-{SUFFIX}", f"Dashboard test {SUFFIX}", "", None, None))
        conv = conn.execute("""INSERT INTO rag.conversations (tenant_id, knowledge_base_id, principal_key, title)
                               VALUES (%s, %s, %s, 'd') RETURNING id""", (TENANT, kb_id, f"user:dash-{SUFFIX}")).fetchone()["id"]
        for i in range(3):
            conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content) VALUES (%s, %s, 'user', 'q')""",
                         (TENANT, conv))
            conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content, model, route,
                                                      privacy_mode, latency_ms)
                            VALUES (%s, %s, 'assistant', 'a', %s, 'documents', %s, 1200)""",
                         (TENANT, conv, "ollama:qwen2.5:3b" if i == 0 else "gemini:test",
                          "local_only" if i == 0 else "standard"))
    try:
        yield kb_id
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.conversations WHERE knowledge_base_id = %s", (kb_id,))
            conn.execute("DELETE FROM rag.knowledge_bases WHERE id = %s", (kb_id,))


def test_the_dashboard_summarises_the_last_7_days_of_questions(kb):
    q = _dashboard_questions(TENANT)
    assert q["questions"] >= 3 and q["today"] >= 3 and len(q["daily"]) == 14
    assert {"id": kb, "name": f"Dashboard test {SUFFIX}", "questions": 3} in [dict(b) for b in q["busiest"]] \
        or len(q["busiest"]) == 5                                         # it's among the 5 busiest, or crowded out
    assert 0 <= q["local_share"] <= 1
    with TestClient(app) as c:
        c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        page = c.get("/").text
    assert 'id="questions"' in page and "people asking" in page and "median answer time" in page
    assert "Questions per day" in page and 'href="/usage"' in page


def test_it_works_for_a_tenant_admin(kb):
    token = db.lock_to_tenant(TENANT)
    try:
        assert _dashboard_questions(TENANT)["questions"] >= 3
    finally:
        db.unlock_tenant(token)
