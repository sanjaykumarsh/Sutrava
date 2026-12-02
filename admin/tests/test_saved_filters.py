"""Change 0027: saved filters. A filter is a search scope (folders and/or tags) enforced by row-level security.

Documents are written straight into the test knowledge base (no worker), with one passage each containing a rare
word, and removed afterwards.
"""
import json
import os
import uuid

import pytest

from app import db

KB_ID = "00000000-0000-0000-0000-0000000000b1"
TENANT = "00000000-0000-0000-0000-000000000001"
SFX = uuid.uuid4().hex[:6]
WORD = f"marmoset{SFX}"
USER, OTHER = f"user:flt-{SFX}", f"user:flt2-{SFX}"
GROUP, SECRET_GROUP = f"group:flt-{SFX}", f"group:other-{SFX}"
DOCS = {   # external_id: (acl, tags, metadata)
    "Minutes/Board/2025/a.md": (["public"], [], {}),
    "Minutes/Board2024/b.md": (["public"], [], {}),
    "Minutes/Staff/c.md": (["public"], ["finance"], {}),
    "Finance/d.md": (["public"], ["finance"], {}),
    "Odd%_Name/e.md": (["public"], [], {}),
    "OddXYName/f.md": (["public"], [], {}),
    "Minutes/Board/secret.md": ([SECRET_GROUP], [], {}),
    f"Hidden{SFX}/g.md": ([SECRET_GROUP], [], {}),
    "wiki/marmoset.md": (["public"], [], {"wiki": True}),
}
ALL_READABLE = {d for d, (acl, _, _) in DOCS.items() if acl == ["public"]}


@pytest.fixture(scope="module")
def f():
    ids = {}
    with db.tx() as conn:
        conn.execute("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'user', %s), (%s, 'user', %s), "
                     "(%s, 'group', %s)", (TENANT, USER, TENANT, OTHER, TENANT, GROUP))
        source = conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name)
                                 VALUES (%s, %s, 'upload', %s) RETURNING id""", (TENANT, KB_ID, f"flt-{SFX}")).fetchone()["id"]
        for ext, (acl, tags, meta) in DOCS.items():
            d = conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title,
                                                          status, acl, classification, tags, metadata)
                                VALUES (%s, %s, %s, %s, %s, 'active', %s, 'internal', %s, %s) RETURNING id""",
                             (TENANT, KB_ID, source, f"{ext}" if ext.startswith("wiki/") else ext, f"{ext} {SFX}",
                              acl, tags, json.dumps(meta))).fetchone()["id"]
            conn.execute("""INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content,
                                                    acl, classification, tags)
                            VALUES (%s, %s, %s, 0, %s, %s, 'internal', %s)""",
                         (TENANT, KB_ID, d, f"The {WORD} colony lives in {ext}.", acl, tags))
            ids[ext] = str(d)
        page = conn.execute("""INSERT INTO rag.wiki_pages (tenant_id, knowledge_base_id, document_id, slug, title,
                                                          page_type, content_md, status, acl, classification)
                               VALUES (%s, %s, %s, %s, 'Marmoset', 'concept', 'x', 'published', '{public}', 'internal')
                               RETURNING id""", (TENANT, KB_ID, ids["wiki/marmoset.md"], f"marmoset-{SFX}")).fetchone()["id"]
    try:
        yield {"source": str(source), "docs": ids, "page": str(page)}
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.wiki_pages WHERE id = %s", (page,))
            conn.execute("DELETE FROM rag.saved_filters WHERE principal_key IN (%s, %s)", (USER, OTHER))
            conn.execute("DELETE FROM rag.conversations WHERE principal_key IN (%s, %s)", (USER, OTHER))
            conn.execute("DELETE FROM rag.documents WHERE source_id = %s", (source,))
            conn.execute("DELETE FROM rag.sources WHERE id = %s", (source,))
            conn.execute("DELETE FROM rag.principals WHERE key LIKE %s", (f"%{SFX}",))


def ctx(scope, user=USER):
    return db.request_context(TENANT, user, os.environ["API_DATABASE_URL"], scope=scope)


def visible(scope) -> set[str]:
    with ctx(scope):
        rows = db.all_rows("SELECT external_id FROM rag.documents WHERE source_id IN "
                           "(SELECT id FROM rag.sources WHERE name = %s)", (f"flt-{SFX}",))
    return {r["external_id"] for r in rows}


def chunk_docs(scope) -> set[str]:
    with ctx(scope):
        rows = db.all_rows("""SELECT d.external_id FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
                              WHERE c.content LIKE %s""", (f"%{WORD}%",))
    return {r["external_id"] for r in rows}


def chunk_count(scope) -> int:
    with ctx(scope):
        return db.one("SELECT count(*) AS n FROM rag.chunks WHERE content LIKE %s", (f"%{WORD}%",))["n"]


def wiki_page_count(scope) -> int:
    with ctx(scope):
        return db.one("SELECT count(*) AS n FROM rag.wiki_pages WHERE slug = %s", (f"marmoset-{SFX}",))["n"]


def test_no_scope_sees_everything_readable(f):
    assert visible(None) == ALL_READABLE
    assert wiki_page_count(None) == 1


def test_folder_scope_includes_subfolders(f):
    assert visible({"folders": ["Minutes/Board"], "tags": []}) == {"Minutes/Board/2025/a.md"}


def test_folder_prefix_needs_a_slash(f):
    assert "Minutes/Board2024/b.md" not in visible({"folders": ["Minutes/Board"], "tags": []})
    assert visible({"folders": ["Minutes/Board2024/b.md"], "tags": []}) == {"Minutes/Board2024/b.md"}


def test_folder_names_match_literally(f):
    assert visible({"folders": ["Odd%_Name"], "tags": []}) == {"Odd%_Name/e.md"}


def test_tags_alone_and_folders_with_tags(f):
    assert visible({"folders": [], "tags": ["finance"]}) == {"Minutes/Staff/c.md", "Finance/d.md"}
    assert visible({"folders": ["Minutes"], "tags": ["finance"]}) == {"Minutes/Staff/c.md"}
    assert visible({"folders": ["Minutes", "Finance"], "tags": []}) == {
        "Minutes/Board/2025/a.md", "Minutes/Board2024/b.md", "Minutes/Staff/c.md", "Finance/d.md"}


def test_filter_never_widens_access(f):
    assert "Minutes/Board/secret.md" not in visible({"folders": ["Minutes/Board"], "tags": []})


def test_wiki_documents_and_pages_are_left_out(f):
    assert visible({"folders": ["wiki"], "tags": []}) == set()
    assert chunk_count({"folders": ["wiki"], "tags": []}) == 0
    assert wiki_page_count({"folders": ["Minutes"], "tags": []}) == 0


def test_chunks_follow_their_document(f):
    assert chunk_docs({"folders": ["Finance"], "tags": []}) == {"Finance/d.md"}


def test_current_scope_is_readable_in_python(f):
    assert db.current_scope() is None
    with ctx({"folders": ["A"], "tags": [], "name": "N"}):
        assert db.current_scope()["name"] == "N"


def test_saved_filters_are_private_to_their_owner(f):
    with ctx(None):
        fid = db.one("""INSERT INTO rag.saved_filters (tenant_id, knowledge_base_id, principal_key, name, folders)
                        VALUES (%s, %s, %s, 'Mine', '{Minutes}') RETURNING id::text""", (TENANT, KB_ID, USER))["id"]
    with ctx(None, user=OTHER):
        assert db.one("SELECT count(*) AS n FROM rag.saved_filters WHERE id = %s", (fid,))["n"] == 0
        assert db.one("UPDATE rag.saved_filters SET name = 'taken' WHERE id = %s RETURNING 1", (fid,)) is None
        with pytest.raises(Exception):
            db.one("""INSERT INTO rag.saved_filters (tenant_id, knowledge_base_id, principal_key, name)
                      VALUES (%s, %s, %s, 'Forged') RETURNING 1""", (TENANT, KB_ID, USER))
    with ctx(None):
        assert db.one("SELECT name FROM rag.saved_filters WHERE id = %s", (fid,))["name"] == "Mine"


class _Rollback(Exception):
    pass


def test_feedback_on_a_filtered_answer_drafts_no_eval_case(f):
    seen = {}
    try:
        with db.tx() as conn:
            conn.execute("UPDATE rag.eval_datasets SET collect_feedback = false WHERE knowledge_base_id = %s", (KB_ID,))
            ds = conn.execute("""INSERT INTO rag.eval_datasets (tenant_id, knowledge_base_id, name, collect_feedback)
                                 VALUES (%s, %s, %s, true) RETURNING id""", (TENANT, KB_ID, f"flt {SFX}")).fetchone()["id"]
            conv = conn.execute("""INSERT INTO rag.conversations (tenant_id, knowledge_base_id, principal_key, title)
                                   VALUES (%s, %s, %s, 't') RETURNING id""", (TENANT, KB_ID, USER)).fetchone()["id"]
            for i, flags in enumerate(({"search_scope": {"name": "Board", "folders": ["Minutes/Board"], "tags": []}}, None)):
                conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content, created_at)
                                VALUES (%s, %s, 'user', %s, clock_timestamp())""", (TENANT, conv, f"Question {i} {SFX}?"))
                msg = conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content, flags, created_at)
                                      VALUES (%s, %s, 'assistant', 'a', %s, clock_timestamp()) RETURNING id""",
                                   (TENANT, conv, json.dumps(flags) if flags else None)).fetchone()["id"]
                conn.execute("""INSERT INTO rag.feedback (tenant_id, message_id, principal_key, rating)
                                VALUES (%s, %s, %s, -1)""", (TENANT, msg, USER))
            seen["drafts"] = [r["question"] for r in conn.execute(
                "SELECT question FROM rag.eval_cases WHERE dataset_id = %s", (ds,)).fetchall()]
            raise _Rollback()
    except _Rollback:
        pass
    assert seen["drafts"] == [f"Question 1 {SFX}?"]


# --------------------------------------------------------------------------- Task 2: answers know their scope

def kb_row():
    return dict(db.one("SELECT * FROM rag.knowledge_bases WHERE id = %s", (KB_ID,)), id=KB_ID)


def test_cache_key_differs_by_scope(f):
    from app import answer
    kb = {"id": KB_ID, "config": {}}
    with ctx(None):
        plain = answer.answer_cache_key(kb, TENANT, "q")
    with ctx({"folders": ["Minutes"], "tags": []}):
        a = answer.answer_cache_key(kb, TENANT, "q")
    with ctx({"folders": ["Finance"], "tags": []}):
        b = answer.answer_cache_key(kb, TENANT, "q")
    with ctx({"folders": ["Finance"], "tags": [], "name": "renamed"}):
        b2 = answer.answer_cache_key(kb, TENANT, "q")
    assert len({plain, a, b}) == 3 and b == b2          # the name doesn't matter, the folders and tags do


def test_a_scope_that_covers_nothing_says_so(f, monkeypatch):
    from app import answer, search
    monkeypatch.setattr(search, "search", lambda *a, **k: pytest.fail("searched"))
    with ctx({"folders": ["Nowhere"], "tags": [], "name": "Empty one", "id": None}):
        events = list(answer.answer(kb_row(), "anything?", USER, TENANT))
    done = events[-1]
    assert done["type"] == "done" and done["citations"] == [] and done["search_scope"]["name"] == "Empty one"
    assert 'filter "Empty one"' in "".join(e.get("text", "") for e in events if e["type"] == "delta")
    meta = next(e for e in events if e["type"] == "meta")
    assert meta["search_scope"]["name"] == "Empty one"
    with ctx(None):
        msg = db.one("SELECT route, flags FROM rag.messages WHERE id = %s", (done["message_id"],))
    assert msg["route"] == "scope_empty" and msg["flags"]["search_scope"]["folders"] == ["Nowhere"]


# --------------------------------------------------------------------------- Task 3: the API and MCP

from fastapi.testclient import TestClient   # noqa: E402

from app import cache   # noqa: E402
from app.api import app as api_app   # noqa: E402
from app.main import app as console_app   # noqa: E402

MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@pytest.fixture(scope="module")
def keys(f):
    made = {}
    with TestClient(console_app) as console:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        for name, who in (("user", USER), ("other", OTHER)):
            page = console.post("/api-keys", data={"name": f"flt test {SFX}", "principal_key": who}).text
            made[name] = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
    try:
        yield made
    finally:
        db.one("DELETE FROM rag.api_keys WHERE name = %s RETURNING 1", (f"flt test {SFX}",))


@pytest.fixture(scope="module")
def api(keys):
    with TestClient(api_app, base_url="http://127.0.0.1:5530") as client:
        yield client


@pytest.fixture(autouse=True)
def _fresh_rate_limit():
    for who in (USER, OTHER):
        cache.r.delete(f"rag:ratelimit:{TENANT}:{who}")


def h(key):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def board_filter(api, keys):
    r = api.post("/v1/filters", json={"knowledge_base": "default", "name": "Board", "folders": ["Minutes/Board"]},
                 headers=h(keys["user"]))
    assert r.status_code == 200, r.text
    yield r.json()
    api.delete(f"/v1/filters/{r.json()['id']}", headers=h(keys["user"]))


def test_filters_crud_is_private(api, keys):
    r = api.post("/v1/filters", json={"knowledge_base": "default", "name": "Tidy",
                                      "folders": ["/Minutes/Board/", "Minutes/Board"], "tags": [" finance "]},
                 headers=h(keys["user"]))
    assert r.status_code == 200 and r.json()["folders"] == ["Minutes/Board"] and r.json()["tags"] == ["finance"]
    fid = r.json()["id"]
    assert [x["name"] for x in api.get("/v1/filters?knowledge_base=default", headers=h(keys["other"])).json()] == []
    assert "Tidy" in [x["name"] for x in api.get("/v1/filters?knowledge_base=default", headers=h(keys["user"])).json()]
    up = api.put(f"/v1/filters/{fid}", json={"name": "Tidier", "folders": ["Finance"], "tags": []},
                 headers=h(keys["user"]))
    assert up.status_code == 200 and up.json()["name"] == "Tidier" and up.json()["folders"] == ["Finance"]
    dup = api.post("/v1/filters", json={"knowledge_base": "default", "name": "Tidier", "folders": ["A"]},
                   headers=h(keys["user"]))
    assert dup.status_code == 422
    assert api.delete(f"/v1/filters/{fid}", headers=h(keys["user"])).status_code == 200
    assert api.delete(f"/v1/filters/{fid}", headers=h(keys["user"])).status_code == 404


def test_someone_elses_filter_is_404(api, keys, board_filter):
    r = api.post("/v1/search", json={"knowledge_base": "default", "query": WORD, "filter": board_filter["id"]},
                 headers=h(keys["other"]))
    assert r.status_code == 404
    assert api.delete(f"/v1/filters/{board_filter['id']}", headers=h(keys["other"])).status_code == 404
    assert api.put(f"/v1/filters/{board_filter['id']}", json={"name": "x", "folders": ["A"]},
                   headers=h(keys["other"])).status_code == 404


def test_filter_of_another_knowledge_base_is_refused(api, keys):
    other_kb = db.one("SELECT id::text, slug FROM rag.knowledge_bases WHERE tenant_id = %s AND id <> %s LIMIT 1",
                      (TENANT, KB_ID))
    if not other_kb:
        pytest.skip("only one knowledge base in the test tenant")
    r = api.post("/v1/filters", json={"knowledge_base": other_kb["slug"], "name": f"Elsewhere {SFX}", "folders": ["A"]},
                 headers=h(keys["user"]))
    assert r.status_code == 200
    try:
        assert api.post("/v1/search", json={"knowledge_base": "default", "query": "x", "filter": f"Elsewhere {SFX}"},
                        headers=h(keys["user"])).status_code == 404
    finally:
        api.delete(f"/v1/filters/{r.json()['id']}", headers=h(keys["user"]))


def test_search_with_a_saved_filter_stays_inside_it(api, keys, board_filter):
    body = {"knowledge_base": "default", "query": f"{WORD} colony", "k": 20}
    r = api.post("/v1/search", json={**body, "filter": "Board"}, headers=h(keys["user"])).json()
    assert {x["file"] for x in r["results"]} == {"Minutes/Board/2025/a.md"} and r["search_scope"]["name"] == "Board"
    by_id = api.post("/v1/search", json={**body, "filter": board_filter["id"]}, headers=h(keys["user"])).json()
    assert {x["file"] for x in by_id["results"]} == {"Minutes/Board/2025/a.md"}


def test_search_with_folders_and_tags_directly(api, keys):
    body = {"knowledge_base": "default", "query": f"{WORD} colony", "k": 20}
    r = api.post("/v1/search", json={**body, "tags": ["finance"]}, headers=h(keys["user"])).json()
    assert {x["file"] for x in r["results"]} == {"Minutes/Staff/c.md", "Finance/d.md"}
    assert r["search_scope"]["name"] is None
    plain = api.post("/v1/search", json=body, headers=h(keys["user"])).json()
    assert plain["search_scope"] is None and len({x["file"] for x in plain["results"]}) > 2


def test_filter_and_folders_together_is_422(api, keys):
    assert api.post("/v1/search", json={"knowledge_base": "default", "query": "x", "filter": "Board", "folders": ["A"]},
                    headers=h(keys["user"])).status_code == 422


def test_limits_are_enforced(api, keys):
    def post(body):
        return api.post("/v1/filters", json={"knowledge_base": "default", **body}, headers=h(keys["user"]))
    assert post({"name": "x" * 81, "folders": ["A"]}).status_code == 422
    assert post({"name": "none"}).status_code == 422
    assert post({"name": "many", "folders": [f"F{i}" for i in range(51)]}).status_code == 422
    assert post({"name": "long", "folders": ["x" * 501]}).status_code == 422
    assert post({"name": "tags", "tags": [f"t{i}" for i in range(51)]}).status_code == 422
    assert api.post("/v1/search", json={"knowledge_base": "default", "query": "x",
                                        "folders": [f"F{i}" for i in range(51)]},
                    headers=h(keys["user"])).status_code == 422


def test_at_most_50_filters_per_person_and_knowledge_base(api, keys):
    with ctx(None, user=OTHER):
        db.one("""INSERT INTO rag.saved_filters (tenant_id, knowledge_base_id, principal_key, name, folders)
                  SELECT %s, %s, %s, 'bulk ' || i, '{A}' FROM generate_series(1, 50) i RETURNING 1""",
               (TENANT, KB_ID, OTHER))
    try:
        r = api.post("/v1/filters", json={"knowledge_base": "default", "name": "one more", "folders": ["A"]},
                     headers=h(keys["other"]))
        assert r.status_code == 422
    finally:
        with ctx(None, user=OTHER):
            db.one("DELETE FROM rag.saved_filters WHERE name LIKE 'bulk %%' RETURNING 1")


def test_folder_tree_lists_only_readable_folders(api, keys):
    tree = api.get("/v1/knowledge-bases/default/folders", headers=h(keys["user"])).json()
    assert {"Minutes", "Minutes/Board", "Minutes/Board/2025", "Finance"} <= set(tree["folders"])
    assert "wiki" not in tree["folders"] and f"Hidden{SFX}" not in tree["folders"]
    assert "finance" in tree["tags"]


def test_reopened_conversation_shows_each_answers_filter(api, keys, board_filter):
    r = api.post("/v1/chat", json={"knowledge_base": "default", "question": f"Where does the {WORD} colony live?",
                                   "filter": "Board"}, headers=h(keys["user"]))
    assert r.status_code == 200 and r.json()["search_scope"]["name"] == "Board"
    assert {c["file"] for c in r.json()["citations"]} <= {"Minutes/Board/2025/a.md"}
    conv = api.get(f"/v1/conversations/{r.json()['conversation_id']}", headers=h(keys["user"])).json()
    answers = [m for m in conv["messages"] if m["role"] == "assistant"]
    assert answers and answers[-1]["search_scope"]["name"] == "Board"


def test_mcp_search_takes_folders_and_tags(api, keys):
    db.one("""UPDATE rag.knowledge_bases SET config = config || '{"mcp": {"enabled": true}}'::jsonb
              WHERE id = %s RETURNING 1""", (KB_ID,))
    try:
        headers = {**MCP_HEADERS, **h(keys["user"])}
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "1"}}}
        version = api.post("/mcp", json=init, headers=headers).json()["result"]["protocolVersion"]
        r = api.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "search", "arguments": {"knowledge_base": "default", "query": f"{WORD} colony", "k": 10,
                                            "folders": ["Minutes"], "tags": ["finance"]}}},
            headers={**headers, "MCP-Protocol-Version": version}).json()["result"]
        assert not r.get("isError")
        assert {x["file"] for x in r["structuredContent"]["result"]} == {"Minutes/Staff/c.md"}
    finally:
        db.one("UPDATE rag.knowledge_bases SET config = config - 'mcp' WHERE id = %s RETURNING 1", (KB_ID,))


# --------------------------------------------------------------------------- Task 4: the chat page

def test_chat_page_has_the_filter_menu(api):
    page = api.get("/chat").text
    for part in ('id="filter"', 'id="filter-panel"', "rag_filter_", "Searched: ", "/v1/filters",
                 "/folders", "New filter", "Manage"):
        assert part in page, part


# --------------------------------------------------------------------------- final review fixes

def test_a_filtered_question_doesnt_change_the_shared_common_title_terms(f):
    """The common-title-terms cache is shared by everyone asking in the knowledge base; a filter must not shape it."""
    from app import answer
    answer._COMMON.clear()
    with ctx(None):
        whole = answer.common_title_terms(KB_ID)
    answer._COMMON.clear()
    with ctx({"folders": ["Finance"], "tags": []}):
        answer.common_title_terms(KB_ID)
    with ctx(None):
        assert answer.common_title_terms(KB_ID) == whole
    answer._COMMON.clear()
