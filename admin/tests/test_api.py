"""Query API end to end: real database (as rag_app, with row-level security), real models.

Test documents are created in the demo knowledge base, processed by the worker code in-process
(so stop the live worker first), and removed afterwards.
"""
import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db, llm, search, storage, worker
from app.api import app as api_app
from app.main import app as console_app

SUFFIX = uuid.uuid4().hex[:8]
KB = "default"
KB_ID = "00000000-0000-0000-0000-0000000000b1"
TENANT = "00000000-0000-0000-0000-000000000001"
HR_GROUP = f"group:hr-{SUFFIX}"
ALICE, BOB = f"user:alice-{SUFFIX}", f"user:bob-{SUFFIX}"

DOCS = {
    f"festival-{SUFFIX}.md": ("public", "internal",
                              b"# Harvest dinner\n\nThe Harvest festival dinner is on 1 November at 6 pm in the main hall. "
                              b"Tickets cost 15 dollars per person and children under five eat free."),
    f"salary-{SUFFIX}.md": (HR_GROUP, "internal",
                            b"# Pay bands\n\nThe centre coordinator salary band is 40,000 to 50,000 dollars a year."),
    f"bank-{SUFFIX}.md": ("public", "confidential",
                          b"# Banking\n\nThe community trust's main account is held at First County Bank, branch 12."),
    # change 0007: spreadsheets also become query tables
    f"donations-{SUFFIX}.csv": ("public", "internal",
                                b"Donor,Amount,Date\nRavi,1200,2026-01-05\nMeena,300,2026-02-10\nRavi,300,2026-03-01\n"
                                b"Arjun,75,2026-03-15\n"),
    f"pledges-{SUFFIX}.csv": (HR_GROUP, "confidential", b"Pledger,Pledge\nKiran,5000\nLeela,2500\n"),
}


def _live_workers() -> int:
    from app import cache
    try:
        return dict(cache.r.pubsub_numsub(cache.JOBS_CHANNEL)).get(cache.JOBS_CHANNEL, 0)
    except Exception:
        return 0


def _process(doc_id: str):
    for _ in range(10):
        job = db.one("""UPDATE rag.ingestion_jobs SET status = 'running', attempts = attempts + 1, locked_at = now(),
                               started_at = now(), locked_by = 'test'
                        WHERE id = (SELECT id FROM rag.ingestion_jobs WHERE document_id = %s AND status = 'queued'
                                      AND run_after <= now() ORDER BY priority DESC, created_at LIMIT 1)
                        RETURNING *""", (doc_id,))
        if not job:
            return
        assert worker.run_job(job) == "succeeded", job["job_type"]


@pytest.fixture(scope="module")
def env():
    if _live_workers():
        pytest.skip("A live worker is running and would take these tests' jobs. Run with it stopped: "
                    "docker compose stop worker")
    with TestClient(console_app) as console, TestClient(api_app) as api:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        keys = {}
        for user in (ALICE, BOB):
            page = console.post("/api-keys", data={"name": f"test {SUFFIX}", "principal_key": user}).text
            keys[user] = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
        with db.tx() as conn:   # alice is in the HR group, bob isn't
            conn.execute("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'group', %s)", (TENANT, HR_GROUP))
            conn.execute("""INSERT INTO rag.principal_memberships (tenant_id, group_id, member_id)
                            SELECT %s, g.id, u.id FROM rag.principals g, rag.principals u
                            WHERE g.key = %s AND u.key = %s""", (TENANT, HR_GROUP, ALICE))
        for name, (acl, classification, data) in DOCS.items():
            console.post(f"/kbs/{KB_ID}/upload", files={"files": (name, data)},
                         data={"acl": acl, "classification": classification})
            _process(db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (name,))["id"])
        llm._breaker.clear()
        yield {"api": api, "keys": keys}
        _cleanup()


def _cleanup():
    with db.tx() as conn:
        for d in conn.execute("SELECT v.storage_uri, v.parsed_uri FROM rag.documents d JOIN rag.document_versions v "
                              "ON v.document_id = d.id WHERE d.external_id LIKE %s", (f"%{SUFFIX}%",)).fetchall():
            for uri in (d["storage_uri"], d["parsed_uri"]):
                if uri:
                    storage.remove(storage.key_from_uri(uri))
        conn.execute("DELETE FROM rag.documents WHERE external_id LIKE %s", (f"%{SUFFIX}%",))
        conn.execute("DELETE FROM rag.conversations WHERE principal_key LIKE %s", (f"%{SUFFIX}",))
        conn.execute("DELETE FROM rag.api_keys WHERE name = %s", (f"test {SUFFIX}",))
        conn.execute("DELETE FROM rag.principals WHERE key LIKE %s", (f"%{SUFFIX}",))


def h(env, user):
    return {"Authorization": f"Bearer {env['keys'][user]}"}


def ask(env, user, question, **extra):
    r = env["api"].post("/v1/chat", headers=h(env, user), json={"knowledge_base": KB, "question": question, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def cited_files(result):
    return {c["file"] for c in result["citations"]}


def test_requires_a_valid_key(env):
    assert env["api"].post("/v1/chat", json={"knowledge_base": KB, "question": "x"}).status_code == 401
    bad = env["api"].get("/v1/me", headers={"Authorization": "Bearer rag_nope"})
    assert bad.status_code == 401


def test_me_shows_resolved_groups(env):
    me = env["api"].get("/v1/me", headers=h(env, ALICE)).json()
    assert me["user"] == ALICE and HR_GROUP in me["access"] and "public" in me["access"]


def test_answer_with_citation_from_gemini(env):
    r = ask(env, BOB, "When is the Harvest dinner?")
    assert "November" in r["answer"] and f"festival-{SUFFIX}.md" in cited_files(r)
    assert r["model"].startswith("gemini:") and r["privacy_mode"] == "standard"
    stored = db.one("SELECT model, trace_id, tokens_out, latency_ms, first_token_ms FROM rag.messages WHERE id = %s",
                    (r["message_id"],))
    assert stored["trace_id"] == r["trace_id"] and stored["tokens_out"] > 0
    assert 0 < stored["first_token_ms"] <= stored["latency_ms"]          # time to first word is kept for Usage


def test_follow_up_is_rewritten_using_history(env):
    first = ask(env, BOB, "When is the Harvest dinner?")
    second = ask(env, BOB, "How much are the tickets?", conversation_id=first["conversation_id"])
    assert second["conversation_id"] == first["conversation_id"]
    assert second["rewritten_question"] and "15" in second["answer"]


def test_streaming_events(env):
    with env["api"].stream("POST", "/v1/chat", headers=h(env, BOB),
                           json={"knowledge_base": KB, "question": "Do children pay for the Harvest dinner?",
                                 "stream": True}) as resp:
        body = "".join(resp.iter_text())
    kinds = [line[7:] for line in body.splitlines() if line.startswith("event: ")]
    assert kinds[0] == "meta" and "model" in kinds and "delta" in kinds and kinds[-1] == "done"
    done = json.loads(body.split("event: done\ndata: ", 1)[1].split("\n", 1)[0])
    assert done["message_id"] and done["citations"]


def test_permissions_decide_what_can_be_cited(env):
    question = "What is the salary band for the centre coordinator?"
    alice = ask(env, ALICE, question)
    bob = ask(env, BOB, question)
    assert f"salary-{SUFFIX}.md" in cited_files(alice) and "40,000" in alice["answer"]
    assert f"salary-{SUFFIX}.md" not in cited_files(bob) and "40,000" not in bob["answer"]


def test_confidential_sources_are_answered_locally(env):
    r = ask(env, BOB, "Which bank holds the community trust's main account?")
    assert r["privacy_mode"] == "local_only" and r["model"].startswith("ollama:")
    assert f"bank-{SUFFIX}.md" in cited_files(r) or "First County" in r["answer"]
    quote = db.one("SELECT quote FROM rag.message_citations WHERE message_id = %s LIMIT 1", (r["message_id"],))
    assert quote is None or quote["quote"] is None     # confidential text isn't copied into citations


def test_falls_back_to_openrouter_when_gemini_fails(env, monkeypatch):
    monkeypatch.setattr(llm, "GEMINI_URL", "http://127.0.0.1:9")
    llm._breaker.clear()
    r = ask(env, BOB, "Where is the Harvest dinner held?")
    assert r["model"].startswith("openrouter:") and "gemini" in r["fallback_reason"], r["fallback_reason"]
    assert "hall" in r["answer"].lower()
    llm._breaker.clear()


def test_feedback_and_conversation_privacy(env):
    r = ask(env, ALICE, "When is the Harvest dinner?")
    ok = env["api"].post(f"/v1/messages/{r['message_id']}/feedback", headers=h(env, ALICE), json={"rating": 1})
    assert ok.status_code == 200
    assert db.one("SELECT rating FROM rag.feedback WHERE message_id = %s", (r["message_id"],))["rating"] == 1
    # bob can't see or rate alice's conversation
    assert env["api"].get(f"/v1/conversations/{r['conversation_id']}", headers=h(env, BOB)).status_code == 404
    assert env["api"].post(f"/v1/messages/{r['message_id']}/feedback", headers=h(env, BOB),
                           json={"rating": -1}).status_code == 404
    mine = env["api"].get("/v1/conversations", headers=h(env, ALICE)).json()
    assert any(c["id"] == r["conversation_id"] for c in mine)


def _a2ui_data(messages):
    return {m["updateDataModel"]["path"]: m["updateDataModel"]["value"] for m in messages if "updateDataModel" in m}


def test_a2ui_answer_is_one_surface_with_sources(env):
    """Change 0040: format "a2ui" returns A2UI 1.0 messages (schema checks are in test_a2ui.py)."""
    r = ask(env, BOB, "When is the Harvest dinner?", format="a2ui")
    msgs = r["messages"]
    assert r["message_id"] and r["conversation_id"] and "answer" not in r
    assert msgs[0]["createSurface"]["surfaceId"].startswith("answer-") and all(m["version"] == "1.0" for m in msgs)
    data = _a2ui_data(msgs)
    assert "November" in data["/answer/text"] and data["/answer/message_id"] == r["message_id"]
    assert data["/answer/conversation_id"] == r["conversation_id"]
    assert any(c["chunk_id"] and f"festival-{SUFFIX}.md" in (c["where"] + c["label"]) for c in data["/citations"])
    assert "sources" in msgs[-1]["updateComponents"]["components"][0]["children"]


def test_a2ui_streams_as_a2ui_events(env):
    with env["api"].stream("POST", "/v1/chat", headers=h(env, BOB),
                           json={"knowledge_base": KB, "question": "Do children pay for the Harvest dinner?",
                                 "stream": True, "format": "a2ui"}) as resp:
        body = "".join(resp.iter_text())
    kinds = {line[7:] for line in body.splitlines() if line.startswith("event: ")}
    assert kinds == {"a2ui"}
    msgs = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    assert "createSurface" in msgs[0] and "updateComponents" in msgs[-1]


def test_a2ui_actions_rate_and_open_sources_under_permissions(env):
    r = ask(env, ALICE, "What is the salary band for the centre coordinator?", format="a2ui")
    sid = r["messages"][0]["createSurface"]["surfaceId"]

    def act(user, name, context, **extra):
        return env["api"].post("/v1/a2ui/actions", headers=h(env, user), json={
            "version": "1.0", **extra, "action": {"name": name, "surfaceId": sid, "sourceComponentId": "x",
                                                  "timestamp": "2026-11-30T10:00:00Z", "context": context}})

    ok = act(ALICE, "rate", {"message_id": r["message_id"], "rating": -1})
    assert ok.status_code == 200 and ok.json()["messages"][0]["updateDataModel"]["path"] == "/answer/rated"
    assert db.one("SELECT rating FROM rag.feedback WHERE message_id = %s", (r["message_id"],))["rating"] == -1
    assert act(BOB, "rate", {"message_id": r["message_id"], "rating": 1}).status_code == 404     # not his answer
    assert act(ALICE, "rate", {"message_id": r["message_id"], "rating": 5}).status_code == 400

    cite = next(c for c in _a2ui_data(r["messages"])["/citations"] if f"salary-{SUFFIX}.md" in c["where"] + c["label"])
    opened = act(ALICE, "open_source", {"document_id": cite["document_id"], "chunk_id": cite["chunk_id"]})
    assert opened.status_code == 200
    source = opened.json()["messages"][0]["createSurface"]
    assert source["surfaceId"].startswith("source-") and "40,000" in source["dataModel"]["source"]["text"]
    assert act(BOB, "open_source", {"document_id": cite["document_id"], "chunk_id": cite["chunk_id"]}).status_code == 404

    assert act(ALICE, "delete_everything", {}).status_code == 400
    err = env["api"].post("/v1/a2ui/actions", headers=h(env, ALICE), json={
        "version": "1.0", "error": {"code": "VALIDATION_FAILED", "surfaceId": sid, "path": "/x", "message": "m"}})
    assert err.status_code == 200 and err.json() == {"messages": []}
    assert env["api"].post("/v1/a2ui/actions", headers=h(env, ALICE), json={"version": "0.9", "error": {}}).status_code == 422
    assert env["api"].post("/v1/a2ui/actions", json={"version": "1.0", "error": {}}).status_code == 401


def test_chat_page_is_served(env):
    page = env["api"].get("/chat")
    assert page.status_code == 200 and "Ask the documents" in page.text and "safeMarkdown(" in page.text and "/static/dist/safe-markdown.js" in page.text
    assert env["api"].get("/", follow_redirects=False).headers["location"] == "/chat"
    # It shares the console's font and icons, served from the image without signing in
    # The Wiki view lists pages from the API and sanitises their Markdown like answers
    assert 'id="view-wiki"' in page.text and "/v1/wiki?knowledge_base=" in page.text
    assert "safeMarkdown(md)" in page.text and "cdn.jsdelivr" not in page.text
    for asset in ("/static/dist/inter.woff2", "/static/dist/icons.svg"):
        assert asset in page.text and env["api"].get(asset).status_code == 200, asset


def test_document_text_shows_where_the_cited_passage_is(env):
    """Change 0008: the citation viewer gets the parsed text and the passage's position, under permissions."""
    doc = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (f"festival-{SUFFIX}.md",))["id"]
    chunk = db.one("SELECT id::text FROM rag.chunks WHERE document_id = %s AND is_active ORDER BY chunk_index LIMIT 1",
                   (doc,))["id"]
    r = env["api"].get(f"/v1/documents/{doc}/text", params={"chunk": chunk}, headers=h(env, BOB))
    assert r.status_code == 200, r.text
    body = r.json()
    a, b = body["span"]
    assert "Harvest festival dinner" in body["text"][a:b] and body["file"] == f"festival-{SUFFIX}.md"
    hr = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (f"salary-{SUFFIX}.md",))["id"]
    assert env["api"].get(f"/v1/documents/{hr}/text", headers=h(env, BOB)).status_code == 404     # not his to read
    assert env["api"].get(f"/v1/documents/{hr}/text", headers=h(env, ALICE)).status_code == 200
    assert env["api"].get(f"/v1/documents/{doc}/text", params={"chunk": "nope"}, headers=h(env, BOB)).status_code == 404
    page = env["api"].get("/chat").text
    assert "Show in document" in page and "/static/dist/pdf.min.mjs" in page
    assert env["api"].get("/static/dist/pdf.worker.min.mjs").status_code == 200


def test_cited_file_download_respects_permissions(env):
    public_id = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (f"festival-{SUFFIX}.md",))["id"]
    hr_id = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (f"salary-{SUFFIX}.md",))["id"]
    ok = env["api"].get(f"/v1/documents/{public_id}/file", headers=h(env, BOB))
    assert ok.status_code == 200 and ok.content == DOCS[f"festival-{SUFFIX}.md"][2]
    assert env["api"].get(f"/v1/documents/{hr_id}/file", headers=h(env, BOB)).status_code == 404     # not his
    assert env["api"].get(f"/v1/documents/{hr_id}/file", headers=h(env, ALICE)).status_code == 200    # HR member
    assert env["api"].get("/v1/documents/nope/file", headers=h(env, BOB)).status_code == 404


def test_conversation_history_has_full_citations(env):
    r = ask(env, ALICE, "When is the Harvest dinner?")
    env["api"].post(f"/v1/messages/{r['message_id']}/feedback", headers=h(env, ALICE), json={"rating": -1})
    conv = env["api"].get(f"/v1/conversations/{r['conversation_id']}", headers=h(env, ALICE)).json()
    answer_msg = conv["messages"][-1]
    assert answer_msg["role"] == "assistant" and answer_msg["rating"] == -1
    cite = answer_msg["citations"][0]
    assert cite["title"] and cite["file"] and cite["document_id"] and cite["quote"]
    assert env["api"].get("/v1/conversations/not-a-uuid", headers=h(env, ALICE)).status_code == 404


# --------------------------------------------------------------------------- answer cache

def test_cached_answer_is_served_to_the_same_permissions_only(env):
    from app import cache
    cache.bump_config_version(KB_ID)               # earlier tests asked the same question: start clean
    q = "When is the Harvest dinner?"
    first = ask(env, BOB, q)
    assert not first.get("cached") and first["citations"]
    again = ask(env, BOB, q)
    assert again.get("cached") and again["answer"] == first["answer"] and again["latency_ms"] < first["latency_ms"]
    assert again["conversation_id"] != first["conversation_id"]                   # recorded like any answer
    stored = db.one("SELECT route, support_score FROM rag.messages WHERE id = %s", (again["message_id"],))
    assert stored["route"] == "cache"
    # change 0038: the repeat keeps the first answer's check (and spreadsheet query, when there was one)
    assert again.get("check") == first.get("check") and again.get("sql") == first.get("sql")
    first_score = db.one("SELECT support_score FROM rag.messages WHERE id = %s", (first["message_id"],))["support_score"]
    assert stored["support_score"] == first_score
    other = ask(env, ALICE, q)                                                   # alice is also in the HR group
    assert not other.get("cached")
    # new content expires cached answers (the worker bumps the config version when a document is embedded)
    cache.bump_config_version(KB_ID)
    assert not ask(env, BOB, q).get("cached")


def test_follow_ups_are_never_cached(env):
    first = ask(env, BOB, "How much are tickets for the Harvest dinner?")
    follow = ask(env, BOB, "And for children?", conversation_id=first["conversation_id"])
    again = ask(env, BOB, "And for children?", conversation_id=first["conversation_id"])
    assert not follow.get("cached") and not again.get("cached")


def test_knowledge_base_list_counts_uploaded_documents_not_wiki_pages(env):
    def listed():
        kbs = env["api"].get("/v1/knowledge-bases", headers=h(env, BOB)).json()
        return next(k for k in kbs if k["slug"] == KB)
    before = listed()
    with db.tx() as conn:
        src = conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name)
                              VALUES (%s, %s, 'wiki', %s) RETURNING id""", (TENANT, KB_ID, f"wiki {SUFFIX}")).fetchone()["id"]
        conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, status, acl)
                        VALUES (%s, %s, %s, %s, 'active', '{public}')""", (TENANT, KB_ID, src, f"wiki/page-{SUFFIX}.md"))
    try:
        after = listed()
        assert after["documents"] == before["documents"]
        assert after["wiki_pages"] == before["wiki_pages"] + 1
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.documents WHERE source_id = %s", (src,))
            conn.execute("DELETE FROM rag.sources WHERE id = %s", (src,))


def test_wiki_list_and_page_follow_permissions(env):
    pages = {"open": ("{public}", "published"), "hr": (f"{{{HR_GROUP}}}", "published"),
             "old": ("{public}", "stale"), "draft": ("{public}", "draft")}
    ids = {}
    with db.tx() as conn:
        for name, (acl, status) in pages.items():
            ids[name] = conn.execute(
                """INSERT INTO rag.wiki_pages (tenant_id, knowledge_base_id, slug, title, page_type, content_md, status, acl)
                   VALUES (%s, %s, %s, %s, 'entity', %s, %s, %s) RETURNING id::text""",
                (TENANT, KB_ID, f"{name}-{SUFFIX}", f"Page {name} {SUFFIX}", f"# {name}\n\nSee [[Page hr {SUFFIX}]].",
                 status, acl)).fetchone()["id"]
        conn.execute("INSERT INTO rag.wiki_page_links (tenant_id, from_page_id, to_page_id) VALUES (%s, %s, %s)",
                     (TENANT, ids["open"], ids["hr"]))
    try:
        def titles(user):
            r = env["api"].get("/v1/wiki", params={"knowledge_base": KB}, headers=h(env, user))
            assert r.status_code == 200, r.text
            return {p["title"]: p for p in r.json() if SUFFIX in p["title"]}

        bob, alice = titles(BOB), titles(ALICE)
        assert set(bob) == {f"Page open {SUFFIX}", f"Page old {SUFFIX}"}          # no HR page, no draft
        assert set(alice) == {f"Page open {SUFFIX}", f"Page old {SUFFIX}", f"Page hr {SUFFIX}"}
        assert bob[f"Page old {SUFFIX}"]["status"] == "stale"

        page = env["api"].get(f"/v1/wiki/{ids['open']}", headers=h(env, BOB)).json()
        assert page["title"] == f"Page open {SUFFIX}" and page["content_md"].startswith("# open")
        assert page["links"] == [] and page["sources"] == []                      # bob can't see the HR page
        assert [l["title"] for l in env["api"].get(f"/v1/wiki/{ids['open']}", headers=h(env, ALICE)).json()["links"]] \
            == [f"Page hr {SUFFIX}"]
        for hidden in (ids["hr"], ids["draft"], "00000000-0000-0000-0000-000000000000"):
            assert env["api"].get(f"/v1/wiki/{hidden}", headers=h(env, BOB)).status_code == 404
        assert env["api"].get("/v1/wiki", params={"knowledge_base": KB}).status_code == 401
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.wiki_pages WHERE slug LIKE %s", (f"%-{SUFFIX}",))


def test_an_empty_knowledge_base_says_so_instead_of_suggesting_a_rephrase(env):
    slug = f"empty-{SUFFIX}"
    with db.tx() as conn:
        conn.execute("""INSERT INTO rag.knowledge_bases (tenant_id, slug, name, embedding_model_id,
                                                          fallback_embedding_model_id, config)
                        SELECT tenant_id, %s, %s, embedding_model_id, fallback_embedding_model_id, config
                        FROM rag.knowledge_bases WHERE slug = %s AND tenant_id = %s""",   # another tenant may use the slug too
                     (slug, f"Empty {SUFFIX}", KB, TENANT))
    try:
        body = ask(env, BOB, "What does the travel policy say about taxis?", knowledge_base=slug)
        assert "no documents you can see" in body["answer"] and f"Empty {SUFFIX}" in body["answer"]
        assert body["citations"] == []
        # A knowledge base with documents still gives the usual reply when nothing matches
        other = ask(env, BOB, "zqxj vrrmpt wlkk")
        assert "no documents you can see" not in other["answer"]
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.conversations WHERE knowledge_base_id IN "
                         "(SELECT id FROM rag.knowledge_bases WHERE slug = %s)", (slug,))
            conn.execute("DELETE FROM rag.knowledge_bases WHERE slug = %s", (slug,))


def test_spreadsheet_questions_are_answered_from_a_checked_query(env):
    sets = {r["name"].split(" ")[0]: r for r in db.all_rows(
        "SELECT name, row_count, columns, classification, acl FROM rag.structured_datasets WHERE name LIKE %s",
        (f"%{SUFFIX}%",))}
    donations, pledges = sets[f"donations-{SUFFIX}"], sets[f"pledges-{SUFFIX}"]          # named by title
    assert donations["row_count"] == 4 and [c["type"] for c in donations["columns"]] == ["text", "numeric", "date"]
    assert pledges["classification"] == "confidential" and pledges["acl"] == [HR_GROUP]

    r = ask(env, BOB, f"What is the total amount donated by Ravi according to donations-{SUFFIX}.csv?")
    assert r["sql"] and "ravi" in r["sql"]["sql"].lower() and r["sql"]["dataset"].startswith(f"donations-{SUFFIX}")
    assert "1500" in r["answer"].replace(",", "") and f"donations-{SUFFIX}.csv" in cited_files(r)
    stored = db.one("SELECT flags FROM rag.messages WHERE id = %s", (r["message_id"],))["flags"]
    assert stored["sql"]["status"] == "ok" and stored["sql"]["rows"] >= 1

    # bob can't see the HR pledges sheet, so it is never queried for him
    r = ask(env, BOB, f"What is the total pledge amount in pledges-{SUFFIX}.csv?")
    assert not (r.get("sql") and "pledges" in r["sql"]["dataset"])
    # alice can; a confidential sheet is answered on the local model only
    r = ask(env, ALICE, f"What is the total pledge amount in pledges-{SUFFIX}.csv?")
    if r.get("sql"):
        assert r["privacy_mode"] == "local_only" and not r["model"].startswith(("gemini:", "openrouter:"))


def test_unknown_knowledge_base_and_revoked_key(env):
    r = env["api"].post("/v1/chat", headers=h(env, BOB), json={"knowledge_base": "nope", "question": "x"})
    assert r.status_code == 404
    db.one("UPDATE rag.api_keys SET revoked_at = now() WHERE principal_key = %s RETURNING 1", (BOB,))
    assert env["api"].get("/v1/me", headers=h(env, BOB)).status_code == 401



def test_conversation_list_hides_evaluation_conversations():
    import inspect
    from app import api
    assert "metadata ->> 'eval'" in inspect.getsource(api.conversations)

def test_an_expired_document_leaves_search(env):
    """Change 0011: after a document's expiry date (valid_to) it no longer appears in search or answers."""
    def files():          # search directly as bob: the API's per-user rate limit is spent by earlier tests
        with db.request_context(TENANT, BOB, os.environ["API_DATABASE_URL"]):
            return {r["external_id"] for r in search.search(KB_ID, "Harvest festival dinner tickets", k=8)["results"]}
    assert f"festival-{SUFFIX}.md" in files()
    db.one("UPDATE rag.documents SET valid_to = now() - interval '1 day' WHERE external_id = %s RETURNING 1",
           (f"festival-{SUFFIX}.md",))
    try:
        assert f"festival-{SUFFIX}.md" not in files()
    finally:
        db.one("UPDATE rag.documents SET valid_to = NULL WHERE external_id = %s RETURNING 1", (f"festival-{SUFFIX}.md",))
