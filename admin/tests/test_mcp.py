"""Change 0026: the /mcp endpoint end to end (real database as rag_app, real search).

Talks JSON-RPC to the query API in-process. The test documents come from test_mcp_access.py's fixture: four
passages with the same rare word, of which only `pub-internal` may be read over MCP.
"""
import json
import os

import pytest
from fastapi.testclient import TestClient

from app import accounts, cache, db
from app.api import app as api_app
from app.main import app as console_app
from test_mcp_access import DOCS, KB_SLUG, SUFFIX, TENANT, USER, WORD, f, kb_config  # noqa: F401 (fixtures)

ACCEPT = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "rag-tests", "version": "1"}}}
CHAT_USER = f"mcpchat{SUFFIX}"


@pytest.fixture(scope="module")
def keys(f):
    with TestClient(console_app) as console:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        made = {}
        for name, scopes in (("query", ["query"]), ("ingest", ["ingest"])):
            page = console.post("/api-keys", data={"name": f"mcp test {SUFFIX}", "principal_key": USER,
                                                   "scopes": scopes}).text
            made[name] = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
        page = console.post("/users", data={"username": CHAT_USER, "display_name": "Mcp chat", "role": "member",
                                            "groups": []}).text
        made["chat_password"] = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
    try:
        yield made
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.api_keys WHERE name = %s", (f"mcp test {SUFFIX}",))
            conn.execute("DELETE FROM rag.conversations WHERE principal_key = %s", (USER,))
            conn.execute("DELETE FROM rag.users WHERE username = %s", (CHAT_USER,))
            conn.execute("DELETE FROM rag.principals WHERE key = %s", (f"user:{CHAT_USER}",))
        cache.r.delete(f"rag:ratelimit:{TENANT}:{USER}")


@pytest.fixture(scope="module")
def c(keys):
    # the SDK accepts only localhost Host headers (DNS-rebinding protection), as a real client on this PC sends
    with TestClient(api_app, base_url="http://127.0.0.1:5530") as client:
        yield client


@pytest.fixture(autouse=True)
def _fresh_rate_limit():
    cache.r.delete(f"rag:ratelimit:{TENANT}:{USER}")


def bearer(key):
    return {**ACCEPT, "Authorization": f"Bearer {key}"}


def rpc(c, key, method, params=None):
    init = c.post("/mcp", json=INIT, headers=bearer(key))
    assert init.status_code == 200, init.status_code
    version = init.json()["result"]["protocolVersion"]
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}},
               headers={**bearer(key), "MCP-Protocol-Version": version})
    assert r.status_code == 200, r.status_code
    return r.json()


def call(c, key, tool, **arguments):
    result = rpc(c, key, "tools/call", {"name": tool, "arguments": arguments})["result"]
    assert not result.get("isError"), [x.get("text", "")[:200] for x in result.get("content", [])]
    data = result.get("structuredContent")
    if data is None:
        data = json.loads(result["content"][0]["text"])
    return data["result"] if isinstance(data, dict) and set(data) == {"result"} else data


def test_no_key_is_refused(c):
    r = c.post("/mcp", json=INIT, headers=ACCEPT)
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_a_wrong_key_is_refused(c):
    assert c.post("/mcp", json=INIT, headers=bearer("rag_not-a-key")).status_code == 401


def test_session_cookie_is_refused(c, keys):
    signed_in = TestClient(api_app, base_url="http://127.0.0.1:5530")
    signed_in.__enter__()
    try:
        chat = {"X-Requested-With": "rag-chat"}
        assert signed_in.post("/auth/login", json={"username": CHAT_USER, "password": keys["chat_password"]},
                              headers=chat).status_code == 200
        assert signed_in.post("/auth/password", json={"current": keys["chat_password"], "new": "Lotus pond at sunrise"},
                              headers=chat).status_code == 200
        assert signed_in.get("/v1/me").status_code == 200                 # the cookie works on the REST API
        assert signed_in.post("/mcp", json=INIT, headers={**ACCEPT, **chat}).status_code == 401
    finally:
        signed_in.__exit__(None, None, None)


def test_key_without_query_scope_is_refused(c, keys):
    assert c.post("/mcp", json=INIT, headers=bearer(keys["ingest"])).status_code == 403


def test_another_sites_host_is_refused(c, keys):
    r = c.post("/mcp", json=INIT, headers={**bearer(keys["query"]), "Host": "evil.example"})
    assert r.status_code in (400, 421)


def test_the_public_address_is_allowed_alongside_localhost():
    from app.mcp_server import transport_security
    local = transport_security("http://localhost:5530")
    assert "localhost:*" in local.allowed_hosts and not any("example" in h for h in local.allowed_hosts)
    published = transport_security("https://User:pw@RAG.example.org")
    assert "rag.example.org" in published.allowed_hosts and "https://rag.example.org" in published.allowed_origins
    assert not any("pw" in h or "@" in h for h in published.allowed_hosts + published.allowed_origins)
    lan = transport_security("http://192.168.1.20:5530")
    assert "192.168.1.20:5530" in lan.allowed_hosts and "http://192.168.1.20:5530" in lan.allowed_origins
    assert "evil.example" not in lan.allowed_hosts


def test_tools_are_the_three_read_only_ones(c, keys):
    tools = rpc(c, keys["query"], "tools/list")["result"]["tools"]
    assert {t["name"] for t in tools} == {"list_knowledge_bases", "search", "ask"}
    assert all(t["annotations"]["readOnlyHint"] for t in tools)


def test_list_shows_the_knowledge_base_with_mcp_on(c, keys):
    listed = {k["slug"]: k for k in call(c, keys["query"], "list_knowledge_bases")}
    assert KB_SLUG in listed and listed[KB_SLUG]["documents"] >= 1


def test_list_omits_knowledge_bases_with_mcp_off(c, keys, kb_config):
    kb_config({"mcp": {"enabled": False}})
    assert KB_SLUG not in {k["slug"] for k in call(c, keys["query"], "list_knowledge_bases")}


def test_search_finds_only_the_mcp_visible_document(c, keys):
    found = call(c, keys["query"], "search", knowledge_base=KB_SLUG, query=f"{WORD} festival", k=10)
    titles = {r["title"] for r in found}
    assert "pub-internal" in titles and not titles & (set(DOCS) - {"pub-internal"})


def test_search_returns_no_notes(c, keys):
    found = call(c, keys["query"], "search", knowledge_base=KB_SLUG, query=f"{WORD} festival", k=10)
    assert found and all(set(r) == {"title", "file", "section", "page", "text", "document_id"} for r in found)


def test_search_k_is_capped(c, keys):
    assert len(call(c, keys["query"], "search", knowledge_base=KB_SLUG, query="festival", k=500)) <= 10


def test_a_knowledge_base_with_mcp_off_cant_be_searched(c, keys, kb_config):
    kb_config({"mcp": {"enabled": False}})
    result = rpc(c, keys["query"], "tools/call",
                 {"name": "search", "arguments": {"knowledge_base": KB_SLUG, "query": WORD}})["result"]
    assert result["isError"]


def test_ask_cites_only_the_mcp_visible_document(c, keys):
    out = call(c, keys["query"], "ask", knowledge_base=KB_SLUG, question=f"When is the {WORD} festival held?")
    assert set(out) == {"answer", "citations", "supported", "refused"}
    assert {x["title"] for x in out["citations"]} <= {"pub-internal"}
    trace = db.one("""SELECT t.strategy FROM rag.retrieval_traces t JOIN rag.messages m ON m.id = t.message_id
                      JOIN rag.conversations cv ON cv.id = m.conversation_id
                      WHERE cv.principal_key = %s ORDER BY t.created_at DESC LIMIT 1""", (USER,))
    assert trace and trace["strategy"]["channel"] == "mcp"


# --------------------------------------------------------------------------- final review fixes

CARD = "4111 1111 1111 1111"      # a payment provider's published test card number


@pytest.fixture
def card_passage(f):
    with db.tx() as conn:
        d = conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title,
                                                      status, acl, classification)
                            VALUES (%s, '00000000-0000-0000-0000-0000000000b1', %s, %s, 'pub-card', 'active',
                                    '{public}', 'internal') RETURNING id""",
                         (TENANT, f["source"], f"pub-card-{SUFFIX}.md")).fetchone()["id"]
        conn.execute("""INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content, acl,
                                                classification)
                        VALUES (%s, '00000000-0000-0000-0000-0000000000b1', %s, 0, %s, '{public}', 'internal')""",
                     (TENANT, d, f"The {WORD} raffle is paid with card {CARD}."))
    yield
    db.one("DELETE FROM rag.documents WHERE id = %s RETURNING 1", (d,))


def test_search_masks_sensitive_values_before_they_reach_the_tool(c, keys, card_passage):
    """The AI tool's model is usually a cloud model, so DLP masking applies to search results as it does to ask."""
    found = call(c, keys["query"], "search", knowledge_base=KB_SLUG, query=f"{WORD} raffle card", k=10)
    card = [r for r in found if r["title"] == "pub-card"]
    assert card and CARD not in card[0]["text"] and "<redacted>" in card[0]["text"]


def test_internal_errors_dont_reach_the_tool(c, keys, monkeypatch):
    from app import search as search_mod

    def broken(*a, **k):
        raise RuntimeError("db-host-7.internal said: relation rag.secret_table does not exist")
    monkeypatch.setattr(search_mod, "search", broken)
    result = rpc(c, keys["query"], "tools/call",
                 {"name": "search", "arguments": {"knowledge_base": KB_SLUG, "query": WORD}})["result"]
    text = json.dumps(result)
    assert result["isError"] and "db-host-7" not in text and "secret_table" not in text


def test_tools_run_on_their_own_small_thread_pool(c, keys, monkeypatch):
    """Slow MCP asks must not use up the threads the chat page and REST API share."""
    import anyio
    from app import mcp_server
    seen = []
    real = anyio.to_thread.run_sync

    async def spy(fn, *args, **kw):
        seen.append(kw.get("limiter"))
        return await real(fn, *args, **kw)
    monkeypatch.setattr(anyio.to_thread, "run_sync", spy)
    call(c, keys["query"], "list_knowledge_bases")
    assert mcp_server.LIMITER.total_tokens <= 8
    assert seen and seen[-1] is mcp_server.LIMITER
