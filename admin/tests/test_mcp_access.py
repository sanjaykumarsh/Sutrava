"""Change 0026: what a request arriving over MCP may read, enforced by row-level security.

MCP reads only documents whose access includes `public` and whose classification the knowledge base lets cloud
models read (never confidential or restricted). Entities, relations and spreadsheet tables are hidden. The test
writes four small documents into the test knowledge base, turns MCP on for it, and puts everything back afterwards.
"""
import json
import os
import uuid

import pytest

from app import answer, db

KB_ID = "00000000-0000-0000-0000-0000000000b1"
KB_SLUG = "default"
TENANT = "00000000-0000-0000-0000-000000000001"
SUFFIX = uuid.uuid4().hex[:6]
GROUP = f"group:mcp-{SUFFIX}"
USER = f"user:mcp-{SUFFIX}"
WORD = f"lanternfish{SUFFIX}"
DOCS = {   # title: (acl, classification)
    "pub-internal": (["public"], "internal"),
    "pub-confidential": (["public"], "confidential"),
    "pub-restricted": (["public"], "restricted"),
    "group-internal": ([GROUP], "internal"),
}


@pytest.fixture(scope="module")
def f():
    with db.tx() as conn:
        old = conn.execute("SELECT config FROM rag.knowledge_bases WHERE id = %s", (KB_ID,)).fetchone()["config"]
        conn.execute("""UPDATE rag.knowledge_bases SET config = config || '{"mcp": {"enabled": true}}'::jsonb
                        WHERE id = %s""", (KB_ID,))
        conn.execute("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'group', %s), (%s, 'user', %s)",
                     (TENANT, GROUP, TENANT, USER))
        conn.execute("""INSERT INTO rag.principal_memberships (tenant_id, group_id, member_id)
                        SELECT %s, g.id, u.id FROM rag.principals g, rag.principals u
                        WHERE g.tenant_id = %s AND u.tenant_id = %s AND g.key = %s AND u.key = %s""",
                     (TENANT, TENANT, TENANT, GROUP, USER))
        source = conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name)
                                 VALUES (%s, %s, 'upload', %s) RETURNING id""",
                              (TENANT, KB_ID, f"mcp-{SUFFIX}")).fetchone()["id"]
        chunks = {}
        for title, (acl, cls) in DOCS.items():
            d = conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title,
                                                          status, acl, classification)
                                VALUES (%s, %s, %s, %s, %s, 'active', %s, %s) RETURNING id""",
                             (TENANT, KB_ID, source, f"{title}-{SUFFIX}.md", title, acl, cls)).fetchone()["id"]
            chunks[title] = conn.execute(
                """INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content, acl,
                                           classification)
                   VALUES (%s, %s, %s, 0, %s, %s, %s) RETURNING id""",
                (TENANT, KB_ID, d, f"The {WORD} festival is held every spring ({title}).", acl, cls)).fetchone()["id"]
        etype = conn.execute("SELECT id FROM rag.entity_types WHERE tenant_id = %s LIMIT 1", (TENANT,)).fetchone()["id"]
        ent = conn.execute("""INSERT INTO rag.entities (tenant_id, knowledge_base_id, type_id, canonical_name, description, acl)
                              VALUES (%s, %s, %s, %s, 'test entity', '{public}') RETURNING id""",
                           (TENANT, KB_ID, etype, f"Lanternfish Festival {SUFFIX}")).fetchone()["id"]
        conn.execute("INSERT INTO rag.entity_mentions (entity_id, chunk_id, tenant_id) VALUES (%s, %s, %s)",
                     (ent, chunks["pub-internal"], TENANT))
    try:
        yield {"source": str(source), "chunks": {k: str(v) for k, v in chunks.items()}, "config": old}
    finally:
        with db.tx() as conn:
            conn.execute("UPDATE rag.knowledge_bases SET config = %s WHERE id = %s", (json.dumps(old), KB_ID))
            conn.execute("DELETE FROM rag.documents WHERE source_id = %s", (source,))
            conn.execute("DELETE FROM rag.sources WHERE id = %s", (source,))
            conn.execute("DELETE FROM rag.entities WHERE id = %s", (ent,))
            conn.execute("DELETE FROM rag.principals WHERE key IN (%s, %s)", (GROUP, USER))


@pytest.fixture
def kb_config(f):
    """Merge a patch into the test knowledge base's config for one test."""
    def patch(p: dict):
        db.one("UPDATE rag.knowledge_bases SET config = %s::jsonb || %s::jsonb WHERE id = %s RETURNING 1",
               (json.dumps(f["config"]), json.dumps(p), KB_ID))
    yield patch
    db.one("""UPDATE rag.knowledge_bases SET config = %s::jsonb || '{"mcp": {"enabled": true}}'::jsonb
              WHERE id = %s RETURNING 1""", (json.dumps(f["config"]), KB_ID))


def as_user(channel):
    return db.request_context(TENANT, USER, os.environ["API_DATABASE_URL"], channel=channel)


def visible(channel) -> set[str]:
    with as_user(channel):
        rows = db.all_rows("""SELECT d.title FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
                              WHERE c.content LIKE %s""", (f"%{WORD}%",))
    return {r["title"] for r in rows}


def entity_count(channel) -> int:
    with as_user(channel):
        return db.one("SELECT count(*) AS n FROM rag.entities WHERE canonical_name LIKE %s",
                      (f"% {SUFFIX}",))["n"]


def kb_visible(channel) -> bool:
    with as_user(channel):
        return bool(db.one("SELECT 1 FROM rag.knowledge_bases WHERE id = %s", (KB_ID,)))


def test_mcp_sees_only_public_access_cloud_allowed_documents(f):
    assert visible("mcp") == {"pub-internal"}


def test_without_the_channel_the_user_sees_their_group_document_too(f):
    assert visible(None) == set(DOCS)


def test_mcp_ignores_the_callers_groups(f):
    with as_user("mcp"):
        assert db.one("SELECT rag.current_principals() AS p")["p"] == ["public"]
        assert db.one("SELECT rag.current_actor() AS a")["a"] == USER


def test_mcp_hides_entities(f):
    assert entity_count("mcp") == 0 and entity_count(None) >= 1


def test_mcp_off_hides_the_knowledge_base(f, kb_config):
    kb_config({"mcp": {"enabled": False}})
    assert visible("mcp") == set() and not kb_visible("mcp")
    assert kb_visible(None)


def test_nothing_leaves_this_machine_offers_nothing(f, kb_config):
    kb_config({"mcp": {"enabled": True}, "privacy": {"questions_local": True}})
    assert visible("mcp") == set() and not kb_visible("mcp")


def test_public_only_cloud_setting_hides_internal(f, kb_config):
    kb_config({"mcp": {"enabled": True},
               "privacy": {"local_only_classifications": ["internal", "confidential", "restricted"]}})
    assert visible("mcp") == set()


def test_cache_key_differs_by_channel(f):
    """A reader with no groups resolves to {public} on both channels, so only the channel can tell the keys apart."""
    kb = {"id": KB_ID, "config": {}}
    nobody, url = f"user:nobody-{SUFFIX}", os.environ["API_DATABASE_URL"]
    with db.request_context(TENANT, nobody, url):
        plain = answer.answer_cache_key(kb, TENANT, "q")
    with db.request_context(TENANT, nobody, url, channel="mcp"):
        mcp = answer.answer_cache_key(kb, TENANT, "q")
    assert plain != mcp
