"""The Security page's reports (change 0020): permission warnings, privacy routing per knowledge base and the
OWASP LLM Top 10 status. Data is created in a throwaway knowledge base and removed at the end."""
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from app import db, security_report
from app.console.common import _create_kb
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
TENANT = "00000000-0000-0000-0000-000000000001"


@pytest.fixture(scope="module")
def setup():
    with db.tx() as conn:
        kb = str(_create_kb(conn, TENANT, f"sec-{SUFFIX}", f"Security test {SUFFIX}", "", None, None))
        src = conn.execute("SELECT id FROM rag.sources WHERE knowledge_base_id = %s LIMIT 1", (kb,)).fetchone()["id"]
        conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title, acl,
                                                   classification, status)
                        VALUES (%s, %s, %s, %s, %s, %s, 'confidential', 'active'),
                               (%s, %s, %s, %s, %s, %s, 'internal', 'active')""",
                     (TENANT, kb, src, f"sec-{SUFFIX}/open.md", f"Open secret {SUFFIX}", ["public"],
                      TENANT, kb, src, f"sec-{SUFFIX}/typo.md", f"Typo {SUFFIX}", [f"group:finanse-{SUFFIX}"]))
        conn.execute("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'group', %s)",
                     (TENANT, f"group:empty-{SUFFIX}"))
        conv = conn.execute("""INSERT INTO rag.conversations (tenant_id, knowledge_base_id, principal_key, title)
                               VALUES (%s, %s, %s, 'sec test') RETURNING id""",
                            (TENANT, kb, f"user:sec-{SUFFIX}")).fetchone()["id"]
        for model, mode, flags in (("ollama:qwen2.5:3b", "local_only", {"budget": "x"}),
                                   ("gemini:test", "standard", {"withheld": 2, "dlp": {"answer": 1}}),
                                   ("gemini:test", "standard", None)):
            conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content, model, privacy_mode, flags)
                            VALUES (%s, %s, 'assistant', 'x', %s, %s, %s)""",
                         (TENANT, conv, model, mode, Jsonb(flags) if flags else None))
    try:
        yield kb
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.conversations WHERE knowledge_base_id = %s", (kb,))
            conn.execute("DELETE FROM rag.documents WHERE knowledge_base_id = %s", (kb,))
            conn.execute("DELETE FROM rag.knowledge_bases WHERE id = %s", (kb,))
            conn.execute("DELETE FROM rag.principals WHERE tenant_id = %s AND key = %s", (TENANT, f"group:empty-{SUFFIX}"))


def test_permission_warnings_find_exposed_documents_unknown_keys_and_empty_groups(setup):
    w = security_report.permission_warnings(TENANT)
    assert f"Open secret {SUFFIX}" in [d["title"] for d in w["exposed"]]
    assert {"key": f"group:finanse-{SUFFIX}", "documents": 1, "sources": 0, "suggestion": None} in [dict(k) for k in w["unknown"]]
    assert f"group:empty-{SUFFIX}" in [g["key"] for g in w["empty_groups"]]


def test_privacy_routing_counts_local_cloud_withheld_masked_and_budget(setup):
    row = next(k for k in security_report.privacy_by_kb(TENANT) if k["id"] == setup)
    assert (row["confidential"], row["internal"]) == (1, 1) and row["cloud"] == "public_internal"
    assert (row["answers"], row["local"], row["cloud_answers"]) == (3, 1, 2)
    assert (row["withheld"], row["masked"], row["budget"]) == (2, 1, 1)


def test_owasp_status_has_one_card_per_risk_and_flags_exposure(setup):
    w = security_report.permission_warnings(TENANT)
    cards = security_report.owasp_status(TENANT, True, w, security_report.privacy_by_kb(TENANT),
                                         {"quarantined": 0, "flagged": 0, "passages": 0, "scanned": 0}, [])
    assert [c["id"] for c in cards] == [f"LLM{n:02d}" for n in range(1, 11)]
    llm02 = next(c for c in cards if c["id"] == "LLM02")
    assert llm02["state"] == "bad" and "readable by everyone" in llm02["summary"]
    assert all(c["state"] in ("ok", "warn", "bad", "info") for c in cards)


def test_the_security_page_shows_the_reports(setup):
    with TestClient(app) as c:
        c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        page = c.get("/security").text
    for part in ("OWASP Top 10 for LLM applications", "LLM10", "Permission warnings", f"Open secret {SUFFIX}",
                 f"group:finanse-{SUFFIX}", "Privacy routing by knowledge base", f"Security test {SUFFIX}"):
        assert part in page, part


def test_a_tenant_admin_only_sees_their_own_tenant():
    other = str(uuid.uuid4())
    with db.tx() as conn:
        conn.execute("INSERT INTO rag.tenants (id, slug, name) VALUES (%s, %s, %s)", (other, f"sec-{SUFFIX}", "Sec other"))
    token = db.lock_to_tenant(other)
    try:
        w = security_report.permission_warnings(TENANT)        # asks for the demo tenant, sees nothing of it
        assert not w["exposed"] and not w["unknown"] and security_report.privacy_by_kb(TENANT) == []
    finally:
        db.unlock_tenant(token)
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.tenants WHERE id = %s", (other,))


def test_the_reports_work_under_the_tenant_admin_role(setup):
    token = db.lock_to_tenant(TENANT)
    try:
        w = security_report.permission_warnings(TENANT)
        cards = security_report.owasp_status(TENANT, False, w, security_report.privacy_by_kb(TENANT),
                                             {"quarantined": 0, "flagged": 0, "passages": 0, "scanned": 0}, None)
        assert len(cards) == 10 and f"Open secret {SUFFIX}" in [d["title"] for d in w["exposed"]]
        assert next(c for c in cards if c["id"] == "LLM03")["state"] == "info"     # pins: platform admins only
    finally:
        db.unlock_tenant(token)
