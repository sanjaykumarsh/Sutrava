"""Retention, legal holds, masking and erasure (change 0011). Runs in a throwaway tenant, so retention can't
touch real data."""
import uuid

import psycopg
import pytest
from psycopg.types.json import Jsonb

from app import db, dlp, guard, retention

SUFFIX = uuid.uuid4().hex[:8]
DEFAULT_KB = "00000000-0000-0000-0000-0000000000b1"


@pytest.fixture()
def tenant():
    with db.tx() as conn:
        t = str(conn.execute("INSERT INTO rag.tenants (slug, name) VALUES (%s, %s) RETURNING id",
                             (f"ret-{SUFFIX}", f"Retention {SUFFIX}")).fetchone()["id"])
        kb = str(conn.execute("""INSERT INTO rag.knowledge_bases (tenant_id, slug, name, embedding_model_id, fallback_embedding_model_id)
                                 SELECT %s, %s, 'Ret KB', embedding_model_id, fallback_embedding_model_id
                                 FROM rag.knowledge_bases WHERE id = %s RETURNING id""",
                              (t, f"ret-{SUFFIX}", DEFAULT_KB)).fetchone()["id"])
        src = str(conn.execute("INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name) VALUES (%s, %s, 'upload', 'up') "
                               "RETURNING id", (t, kb)).fetchone()["id"])
    yield {"tenant": t, "kb": kb, "source": src}
    with db.tx() as conn:
        conn.execute("DELETE FROM rag.tenants WHERE id = %s", (t,))


def _conversation(t, kb, who, days_old):
    with db.tx() as conn:
        c = conn.execute("""INSERT INTO rag.conversations (tenant_id, knowledge_base_id, principal_key, title, created_at, updated_at)
                            VALUES (%s, %s, %s, 'x', now() - make_interval(days => %s), now() - make_interval(days => %s))
                            RETURNING id""", (t, kb, who, days_old, days_old)).fetchone()["id"]
        conn.execute("INSERT INTO rag.messages (tenant_id, conversation_id, role, content) VALUES (%s, %s, 'user', 'q')", (t, c))
    return str(c)


def _alive(conv) -> bool:
    return bool(db.one("SELECT 1 AS ok FROM rag.conversations WHERE id = %s", (conv,)))


def test_retention_removes_old_conversations_but_not_held_or_recent_ones(tenant):
    t, kb = tenant["tenant"], tenant["kb"]
    old = _conversation(t, kb, "user:ann", 400)
    held = _conversation(t, kb, "user:ben", 400)
    recent = _conversation(t, kb, "user:ann", 10)
    db.one("INSERT INTO rag.legal_holds (tenant_id, scope, target, reason) VALUES (%s, 'user', 'user:ben', 'dispute') RETURNING 1", (t,))
    removed = retention.run_tenant(t)
    assert removed["conversations"] == 1
    assert not _alive(old) and _alive(held) and _alive(recent)
    run = db.one("SELECT removed FROM rag.retention_runs WHERE tenant_id = %s", (t,))
    assert run["removed"]["conversations"] == 1
    # a shorter rule applies on the next run; a knowledge-base hold keeps everything in it
    db.one("INSERT INTO rag.retention_rules (tenant_id, kind, days) VALUES (%s, 'conversations', 5) RETURNING 1", (t,))
    db.one("INSERT INTO rag.legal_holds (tenant_id, scope, target, reason) VALUES (%s, 'knowledge_base', %s, 'audit') RETURNING 1", (t, kb))
    retention.run_tenant(t)
    assert _alive(recent)


def test_audit_entries_are_kept_at_least_a_year(tenant):
    with pytest.raises(psycopg.errors.RaiseException):
        db.one("SELECT rag.prune_audit_log(%s, 30) AS n", (tenant["tenant"],))
    with pytest.raises(psycopg.errors.CheckViolation):
        db.one("INSERT INTO rag.retention_rules (tenant_id, kind, days) VALUES (%s, 'audit_log', 100) RETURNING 1",
               (tenant["tenant"],))


def test_a_held_document_cannot_be_deleted_by_anyone(tenant):
    t = tenant["tenant"]
    doc = str(db.one("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, status, acl)
                        VALUES (%s, %s, %s, 'held.md', 'active', '{public}') RETURNING id""",
                     (t, tenant["kb"], tenant["source"]))["id"])
    hold = db.one("INSERT INTO rag.legal_holds (tenant_id, scope, target, reason) VALUES (%s, 'document', %s, 'keep') RETURNING id",
                  (t, doc))["id"]
    with pytest.raises(psycopg.errors.RaiseException, match="legal hold"):
        db.one("UPDATE rag.documents SET status = 'deleted' WHERE id = %s RETURNING 1", (doc,))
    db.one("UPDATE rag.legal_holds SET released_at = now() WHERE id = %s RETURNING 1", (hold,))
    assert db.one("UPDATE rag.documents SET status = 'deleted' WHERE id = %s RETURNING 1", (doc,))


def test_erasing_a_person_removes_their_data_unless_held(tenant):
    t, kb = tenant["tenant"], tenant["kb"]
    key = f"user:cara-{SUFFIX}"
    with db.tx() as conn:
        conn.execute("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'user', %s)", (t, key))
        conn.execute("""INSERT INTO rag.users (tenant_id, username, password_hash, principal_key)
                        VALUES (%s, %s, 'x', %s)""", (t, f"cara-{SUFFIX}", key))
    conv = _conversation(t, kb, key, 1)
    hold = db.one("INSERT INTO rag.legal_holds (tenant_id, scope, target, reason) VALUES (%s, 'user', %s, 'x') RETURNING id",
                  (t, key))["id"]
    with pytest.raises(retention.OnHold):
        retention.erase_user(t, f"cara-{SUFFIX}", "admin:test")
    db.one("UPDATE rag.legal_holds SET released_at = now() WHERE id = %s RETURNING 1", (hold,))
    counts = retention.erase_user(t, f"cara-{SUFFIX}", "admin:test")
    assert counts["conversations"] == 1 and not _alive(conv)
    assert not db.one("SELECT 1 AS x FROM rag.users WHERE username = %s", (f"cara-{SUFFIX}",))
    assert not db.one("SELECT 1 AS x FROM rag.principals WHERE key = %s", (key,))
    entry = db.one("SELECT details, object_id FROM rag.audit_log WHERE tenant_id = %s AND action = 'erase'", (t,))
    assert entry and f"cara-{SUFFIX}" not in str(entry)                     # recorded without the name


def test_sensitive_values_are_masked_unless_the_group_may_see_them(monkeypatch):
    seen = []

    def fake(texts, entities=None, timeout=30):
        seen.append(entities)
        return [t.replace("12345678", "<redacted>") for t in texts]
    monkeypatch.setattr(guard, "redact", fake)
    cfg = {"dlp": {"allow": {"US_BANK_NUMBER": ["group:treasurers"]}}}
    kinds = dlp.types_for(cfg, {"user:ann", "public"})
    assert "US_BANK_NUMBER" in kinds and "CREDIT_CARD" in kinds
    assert "US_BANK_NUMBER" not in dlp.types_for(cfg, {"user:ann", "group:treasurers"})
    assert dlp.types_for({"dlp": {"enabled": False}}, set()) == []

    sources = [{"content": "Account 12345678 at First County Bank.", "matched_child": "Account 12345678"},
               {"content": "Nothing sensitive."}]
    masked, changed = dlp.mask_sources(sources, kinds)
    assert changed == 1 and "12345678" not in masked[0]["content"] and "12345678" not in masked[0]["matched_child"]
    assert sources[0]["content"].startswith("Account 12345678")             # the originals are untouched
    text, n = dlp.mask_answer("The account is 12345678 [1].", kinds)
    assert text == "The account is <redacted> [1]." and n == 1
    assert dlp.mask_sources(sources, []) == (sources, 0)
