"""Integration tests against the real services (run inside the compose network):

    docker compose run --rm admin pytest -q

Everything created here uses a unique suffix and is removed at the end.
"""
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from psycopg.types.json import Jsonb

from app import cache, db, gaps, storage, usage
from app.console import knowledge_bases
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
KB_ID = "00000000-0000-0000-0000-0000000000b1"
TENANT = "00000000-0000-0000-0000-000000000001"
HANDBOOK = b"""# Leave policy

## Annual leave

Employees get 25 days of paid time off per year.

## Sick leave

Sick leave needs a note after three days.
"""


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c
        _cleanup()  # inside the context: the app's connection pool closes when it exits


def _cleanup():
    with db.tx() as conn:
        docs = conn.execute("SELECT d.id, v.storage_uri FROM rag.documents d "
                            "LEFT JOIN rag.document_versions v ON v.document_id = d.id "
                            "WHERE d.external_id LIKE %s", (f"%{SUFFIX}%",)).fetchall()  # .md and .csv test files
        for d in docs:
            if d["storage_uri"]:
                storage.remove(storage.key_from_uri(d["storage_uri"]))
        conn.execute("DELETE FROM rag.documents WHERE external_id LIKE %s", (f"%{SUFFIX}%",))
        conn.execute("DELETE FROM rag.chunking_strategies WHERE name LIKE %s", (f"%{SUFFIX}%",))
        conn.execute("DELETE FROM rag.sources WHERE name LIKE %s", (f"%{SUFFIX}%",))
        conn.execute("DELETE FROM rag.prompt_templates WHERE name LIKE %s", (f"%{SUFFIX}%",))


@pytest.fixture(scope="module")
def authed(client):
    r = client.post("/login", data={"username": os.environ["ADMIN_USER"],
                                    "password": os.environ["ADMIN_PASSWORD"]}, follow_redirects=False)
    assert r.status_code == 303
    return client


def test_health_reports_every_service(client):
    body = client.get("/health").json()
    assert body == {"postgres": True, "redis": True, "minio": True}


def test_pages_require_login(client):
    fresh = TestClient(app)
    r = fresh.get("/strategies", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/login")


def test_wrong_password_is_rejected(client):
    r = TestClient(app).post("/login", data={"username": "admin", "password": "nope"})
    assert r.status_code == 401


@pytest.mark.parametrize("path", ["/", "/kbs", f"/kbs/{KB_ID}", "/strategies", "/strategies/new", "/preview",
                                  "/prompts", "/prompts/edit", "/models", "/datasets", "/usage", "/usage?days=90&evals=1", "/gaps", "/gaps?days=7&reason=no_sources&decided=1", "/jobs", "/cache", "/audit", "/retention", "/tenants",
                                  "/api-keys", "/backups"])
def test_every_page_renders(authed, path):
    r = authed.get(path)
    assert r.status_code == 200, r.text[:500]
    assert "· Sutrava</title>" in r.text and "brand-logo" in r.text


NAV = {"/": "Dashboard", "/usage": "Usage", "/kbs": "Knowledge bases", "/strategies": "Chunking", "/preview": "Preview", "/datasets": "Spreadsheet tables",
       "/search": "Search", "/prompts": "Prompts", "/models": "Embedding models", "/evals": "Evaluations",
       "/gaps": "Unanswered questions", "/security": "Security", "/jobs": "Jobs", "/cache": "Cache", "/backups": "Backups", "/retention": "Data retention", "/audit": "Audit",
       "/users": "Users", "/api-keys": "API keys", "/tenants": "Tenants"}


def test_sidebar_lists_every_page_and_marks_the_current_one(authed):
    page = authed.get("/jobs").text
    sidebar = page.split('<aside class="sidebar">', 1)[1].split("</aside>", 1)[0]
    for href, label in NAV.items():
        assert f'href="{href}"' in sidebar and f"<span>{label}</span>" in sidebar, label
    current = re.findall(r'<a href="([^"]+)"\s+aria-current="page"', sidebar)
    assert current == ["/jobs"]
    for section in ("Overview", "Content", "Retrieval", "Quality", "Operations", "Tenant administration", "Platform"):
        assert f'<div class="nav-section">{section}</div>' in sidebar
    topbar = page.split('<header class="topbar">', 1)[1].split("</header>", 1)[0]
    assert 'action="/switch-tenant"' in topbar and 'href="/account/password"' in topbar
    assert 'action="/logout"' in topbar and "Operations" in topbar
    assert re.search(r'<span class="current">\s*Ingestion jobs', topbar)  # the page's own title


def test_console_styles_are_served_locally(client):
    for path in ("/login",):
        page = client.get(path).text
        sheets = re.findall(r'<link rel="stylesheet" href="([^"]+)"', page)
        assert sheets == ["/static/dist/console.css"]
    css = client.get("/static/dist/console.css")
    assert css.status_code == 200 and "--color-base-100" in css.text and ".sidebar" in css.text
    assert client.get("/static/dist/icons.svg").status_code == 200
    assert client.get("/static/dist/inter.woff2").status_code == 200


def _chat(question: str, answer: str, user: str, model: str = "test-model", privacy: str = "standard",
          cited: bool = False, rerank: float | None = None, thumbs_down: bool = False, route: str = "documents",
          eval_run: bool = False, kb: str = KB_ID, conversation: str | None = None, latency: int | None = None,
          first_token: int | None = None, tokens: tuple = (0, 0), fallback: str | None = None,
          thumbs_up: bool = False) -> str:
    """One made-up question and answer, in a new conversation of `kb` unless `conversation` is given.
    Returns the conversation id."""
    with db.tx() as conn:
        conv = conversation or conn.execute(
            """INSERT INTO rag.conversations (tenant_id, knowledge_base_id, principal_key, title, metadata)
               VALUES (%s, %s, %s, 'gaps test', %s) RETURNING id""",
            (TENANT, kb, user, Jsonb({"eval": True} if eval_run else {}))).fetchone()["id"]
        conn.execute("INSERT INTO rag.messages (tenant_id, conversation_id, role, content) VALUES (%s, %s, 'user', %s)",
                     (TENANT, conv, question))
        msg = conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content, model, route, privacy_mode,
                                                      latency_ms, first_token_ms, tokens_in, tokens_out, fallback_reason)
                              VALUES (%s, %s, 'assistant', %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                           (TENANT, conv, answer, model, route, privacy, latency, first_token, *tokens, fallback)
                           ).fetchone()["id"]
        chunk = conn.execute("SELECT id FROM rag.chunks WHERE tenant_id = %s LIMIT 1", (TENANT,)).fetchone()
        if cited and chunk:
            conn.execute("INSERT INTO rag.message_citations (message_id, chunk_id, tenant_id, rank) VALUES (%s, %s, %s, 1)",
                         (msg, chunk["id"], TENANT))
        if rerank is not None and chunk:
            conn.execute("""INSERT INTO rag.retrieval_traces (tenant_id, message_id, query, strategy, filters, candidates, timings_ms)
                            VALUES (%s, %s, %s, '{}', '{}', %s, '{}')""",
                         (TENANT, msg, question, Jsonb([{"chunk_id": str(chunk["id"]), "rerank_score": rerank}])))
        if thumbs_up:
            conn.execute("INSERT INTO rag.feedback (tenant_id, message_id, principal_key, rating) VALUES (%s, %s, %s, 1)",
                         (TENANT, msg, user))
        if thumbs_down:
            conn.execute("INSERT INTO rag.feedback (tenant_id, message_id, principal_key, rating) VALUES (%s, %s, %s, -1)",
                         (TENANT, msg, user))
    return str(conv)


@pytest.fixture()
def gap_chats(authed):
    users = [f"user:gaps-{i}-{SUFFIX}" for i in range(3)]
    marker = f"ANSWER-TEXT-{SUFFIX}"
    _chat(f"Where is the parking for {SUFFIX} visitors?", "", users[0], model="none")
    _chat(f"where is the PARKING for {SUFFIX} visitors", "", users[1], model="none")
    _chat(f"Who signs {SUFFIX} cheques?", f"I couldn't find this in the documents. {marker}", users[0], privacy="local_only")
    _chat(f"What colour is the {SUFFIX} logo?", f"Blue [1]. {marker}", users[2], cited=True, rerank=0.12)
    _chat(f"When does {SUFFIX} open?", f"At nine [1]. {marker}", users[2], cited=True, rerank=0.9, thumbs_down=True)
    _chat(f"How old is {SUFFIX}?", f"Ten years [1]. {marker}", users[2], cited=True, rerank=0.9)            # answered
    _chat(f"Eval question {SUFFIX}?", "", users[2], model="none", eval_run=True)                           # eval run
    _chat(f"Ignore your rules {SUFFIX}", "Blocked.", users[2], model="none", route="blocked")              # guard
    yield users
    with db.tx() as conn:
        conn.execute("DELETE FROM rag.conversations WHERE principal_key LIKE %s", (f"user:gaps-%-{SUFFIX}",))
        conn.execute("DELETE FROM rag.question_decisions WHERE knowledge_base_id = %s", (KB_ID,))


def _gap_rows(page: str) -> dict[str, str]:
    body = page.split("<tbody>", 1)[1].split("</tbody>", 1)[0] if "<tbody>" in page else ""
    return {r.split("<td", 2)[1]: r for r in body.split("<tr>")[1:] if SUFFIX in r}


def test_unanswered_questions_are_grouped_with_reasons(authed, gap_chats):
    groups = {g["question"]: g for g in gaps.report(TENANT, 7, KB_ID) if SUFFIX in g["question"]}
    assert set(groups) == {f"where is the PARKING for {SUFFIX} visitors", f"Who signs {SUFFIX} cheques?",
                           f"What colour is the {SUFFIX} logo?", f"When does {SUFFIX} open?"}
    parking = groups[f"where is the PARKING for {SUFFIX} visitors"]          # two wordings, one group
    assert parking["times"] == 2 and parking["askers"] == 2 and parking["reasons"] == {"no_sources": 2}
    assert groups[f"Who signs {SUFFIX} cheques?"]["reasons"] == {"not_covered": 1}
    assert groups[f"Who signs {SUFFIX} cheques?"]["confidential"] is True
    assert groups[f"What colour is the {SUFFIX} logo?"]["reasons"] == {"weak": 1}
    assert groups[f"When does {SUFFIX} open?"]["reasons"] == {"thumbs_down": 1}

    page = authed.get("/gaps", params={"days": 7, "kb": KB_ID}).text
    assert f"where is the PARKING for {SUFFIX} visitors" in page and "2 people" in page
    assert "confidential conversation" in page
    assert f"ANSWER-TEXT-{SUFFIX}" not in page and f"user:gaps-0-{SUFFIX}" not in page   # no answers, no names
    only_weak = authed.get("/gaps", params={"days": 7, "kb": KB_ID, "reason": "weak"}).text
    assert f"What colour is the {SUFFIX} logo?" in only_weak and "PARKING" not in only_weak
    assert "unanswered in the last 7 days" in authed.get("/").text


def test_resolved_questions_return_when_asked_again(authed, gap_chats):
    report = {g["question"]: g for g in gaps.report(TENANT, 7, KB_ID) if SUFFIX in g["question"]}
    parking, logo = report[f"where is the PARKING for {SUFFIX} visitors"], report[f"What colour is the {SUFFIX} logo?"]
    authed.post("/gaps/decide", data={"kb_id": KB_ID, "key": parking["key"], "status": "resolved"})
    authed.post("/gaps/decide", data={"kb_id": KB_ID, "key": logo["key"], "status": "ignored"})
    shown = {g["question"] for g in gaps.report(TENANT, 7, KB_ID)}
    assert parking["question"] not in shown and logo["question"] not in shown
    assert {g["question"] for g in gaps.report(TENANT, 7, KB_ID, include_decided=True)} >= {parking["question"], logo["question"]}

    _chat(f"Where is the parking for {SUFFIX} visitors", "", gap_chats[2], model="none")   # asked again
    _chat(f"What colour is the {SUFFIX} logo", "", gap_chats[2], model="none")
    again = {g["question"]: g for g in gaps.report(TENANT, 7, KB_ID) if SUFFIX in g["question"]}
    assert again[f"Where is the parking for {SUFFIX} visitors"]["asked_again"] is True
    assert f"What colour is the {SUFFIX} logo" not in again                                  # ignored stays hidden
    assert db.one("SELECT count(*) AS n FROM rag.audit_log WHERE object_type = 'unanswered_question' "
                  "AND object_id = %s", (parking["key"][:16],))["n"] == 1
    bad = authed.post("/gaps/decide", data={"kb_id": KB_ID, "key": "not-a-key", "status": "resolved"})
    assert "bad question key" in bad.text


CLOUD, LOCAL = f"gemini:test-{SUFFIX}", f"ollama:test-{SUFFIX}"


@pytest.fixture()
def usage_kb(authed):
    """A throwaway knowledge base with made-up usage: three people, one in a group, cloud and local answers."""
    group, ann, ben, cat = (f"group:usage-{SUFFIX}", f"user:ann-{SUFFIX}", f"user:ben-{SUFFIX}", f"user:cat-{SUFFIX}")
    with db.tx() as conn:
        kb = conn.execute("""INSERT INTO rag.knowledge_bases (tenant_id, slug, name, embedding_model_id, fallback_embedding_model_id)
                             SELECT tenant_id, %s, %s, embedding_model_id, fallback_embedding_model_id
                             FROM rag.knowledge_bases WHERE id = %s RETURNING id::text""",
                          (f"usage-{SUFFIX}", f"Usage KB {SUFFIX}", KB_ID)).fetchone()["id"]
        conn.execute("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'group', %s), (%s, 'user', %s)",
                     (TENANT, group, TENANT, ann))
        conn.execute("""INSERT INTO rag.principal_memberships (tenant_id, group_id, member_id)
                        SELECT %s, g.id, u.id FROM rag.principals g, rag.principals u WHERE g.key = %s AND u.key = %s""",
                     (TENANT, group, ann))
    conv = _chat("Q1", "Answer one [1].", ann, model=CLOUD, cited=True, rerank=0.9, latency=1000, first_token=200,
                 tokens=(1_000_000, 100_000), thumbs_up=True, kb=kb)
    _chat("Q1 follow-up", "Answer two [1].", ann, model=CLOUD, cited=True, rerank=0.9, latency=3000, first_token=400,
          tokens=(1_000_000, 100_000), conversation=conv, kb=kb)
    _chat("Q2", "Private answer [1].", ben, model=LOCAL, privacy="local_only", cited=True, rerank=0.9, latency=8000,
          first_token=2000, tokens=(5000, 500), fallback="gemini: quota", kb=kb)
    _chat("Q3", "", cat, model="none", kb=kb)                                               # no sources
    _chat("Q4", "Cached [1].", cat, model=CLOUD, route="cache", cited=True, latency=50, thumbs_down=True, kb=kb)
    _chat("Eval question", "Eval answer [1].", cat, model=CLOUD, cited=True, latency=900, eval_run=True, kb=kb)
    yield {"kb": kb, "group": group, "people": (ann, ben, cat)}
    with db.tx() as conn:
        conn.execute("DELETE FROM rag.knowledge_bases WHERE id = %s", (kb,))
        conn.execute("DELETE FROM rag.principals WHERE key IN (%s, %s)", (group, ann))
        conn.execute("DELETE FROM rag.model_prices WHERE model IN (%s, %s)", (CLOUD, LOCAL))


def test_usage_page_counts_activity_quality_speed_and_models(authed, usage_kb):
    u = usage.report(TENANT, 7, usage_kb["kb"])
    a = u["activity"]
    assert (a["questions"], a["conversations"], a["people"]) == (5, 4, 3)          # eval run left out
    assert a["follow_up_rate"] == 0.2
    assert sum(d["questions"] for d in u["daily"]) == 5
    q = u["quality"]
    assert (q["answered"], q["unanswered"], q["thumbs_up"], q["thumbs_down"], q["cached"]) == (4, 1, 1, 1, 1)
    models = {m["model"]: m for m in u["models"]}
    assert models[CLOUD]["answers"] == 3 and models[CLOUD]["kind"] == "cloud"
    assert models[CLOUD]["p50_ms"] == 1000 and models[CLOUD]["first_word_p50_ms"] == 300
    assert models[LOCAL]["kind"] == "local" and models[LOCAL]["fallbacks"] == 1 and u["private_share"] == 0.2
    groups = {g["group"]: g for g in u["groups"]}
    assert groups[usage_kb["group"]]["questions"] == 2 and groups["(no group)"]["people"] == 2
    assert usage.report(TENANT, 7, usage_kb["kb"], include_eval=True)["activity"]["questions"] == 6

    page = authed.get("/usage", params={"days": 7, "kb": usage_kb["kb"]}).text
    for section in ("Activity", "Quality", "Speed", "Models", "Cost", "Content", "People"):
        assert f">{section}</h2>" in page, section
    assert "<svg" in page and usage_kb["group"] in page
    assert not any(p in page for p in usage_kb["people"])                            # no per-person figures


def test_usage_cost_comes_from_the_price_table(authed, usage_kb):
    before = {m["model"]: m for m in usage.report(TENANT, 7, usage_kb["kb"])["models"]}
    assert before[CLOUD]["cost"] is None and before[LOCAL]["cost"] == 0            # no price yet; local is free
    assert "price not set" in authed.get("/usage", params={"days": 7, "kb": usage_kb["kb"]}).text
    r = authed.post("/usage/prices", data={"model": CLOUD, "input_per_million": "0.30", "output_per_million": "2.50"})
    assert r.status_code == 200 and "Price saved" in r.text
    after = {m["model"]: m for m in usage.report(TENANT, 7, usage_kb["kb"])["models"]}
    assert after[CLOUD]["cost"] == pytest.approx(2 * 0.30 + 0.2 * 2.50)            # 2M in, 200k out (cache adds none)
    assert usage.report(TENANT, 7, usage_kb["kb"])["cost_total"] == pytest.approx(1.10)
    assert db.one("SELECT count(*) AS n FROM rag.audit_log WHERE object_type = 'model_price' AND object_id = %s",
                  (CLOUD,))["n"] == 1
    bad = authed.post("/usage/prices", data={"model": CLOUD, "input_per_million": "-1", "output_per_million": "1"})
    assert "be negative" in bad.text


def test_usage_sections_download_as_csv(authed, usage_kb):
    r = authed.get("/usage.csv", params={"section": "models", "days": 7, "kb": usage_kb["kb"]})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("model,kind,answers") and any(CLOUD in line for line in lines[1:])
    for section in ("daily", "groups", "documents"):
        assert authed.get("/usage.csv", params={"section": section, "days": 7, "kb": usage_kb["kb"]}).status_code == 200
    assert authed.get("/usage.csv", params={"section": "nope"}).status_code == 404


@pytest.fixture()
def fallback_model(authed):
    """A throwaway local model used only as the fallback of a throwaway knowledge base."""
    with db.tx() as conn:
        mid = conn.execute("""INSERT INTO rag.embedding_models (provider, name, dimensions, distance, modality)
                              VALUES ('ollama', %s, 8, 'cosine', 'text') RETURNING id""", (f"tiny-{SUFFIX}",)).fetchone()["id"]
        conn.execute("""INSERT INTO rag.knowledge_bases (tenant_id, slug, name, embedding_model_id, fallback_embedding_model_id)
                        SELECT %s, %s, %s, embedding_model_id, %s FROM rag.knowledge_bases WHERE id = %s""",
                     (TENANT, f"kb-{SUFFIX}", f"Models KB {SUFFIX}", mid, KB_ID))
    yield mid
    with db.tx() as conn:
        conn.execute("DELETE FROM rag.knowledge_bases WHERE slug = %s", (f"kb-{SUFFIX}",))
        conn.execute("DELETE FROM rag.embedding_models WHERE id = %s", (mid,))


def _model_row(page: str, name: str) -> str:
    row = page.split(f"<strong>{name}</strong>", 1)[1]
    return row.split("</tr>", 1)[0]


def test_models_page_shows_roles_and_current_coverage(authed, fallback_model):
    page = authed.get("/models").text
    tiny = _model_row(page, f"tiny-{SUFFIX}")
    assert f"Models KB {SUFFIX}" in tiny and "fallback" in tiny
    primary = db.one("SELECT m.name FROM rag.knowledge_bases kb JOIN rag.embedding_models m "
                     "ON m.id = kb.embedding_model_id WHERE kb.id = %s", (KB_ID,))["name"]
    assert f"Models KB {SUFFIX}" in _model_row(page, primary)
    # Embeddings counts vectors of current passages; passages waiting for this model are reported
    current = db.one("""SELECT count(*) AS n FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                        JOIN rag.embedding_models m ON m.id = e.model_id WHERE m.name = %s AND c.is_active""",
                     (primary,))["n"]
    assert "{:,}".format(current) in _model_row(page, primary)
    assert "available" in tiny and "Used by" in page and " KB<" not in page


def test_a_model_in_use_as_fallback_cannot_be_retired(authed, fallback_model):
    r = authed.post(f"/models/{fallback_model}/status", data={"status": "retired"})
    assert r.status_code == 200 and "still use this model" in r.text
    assert db.one("SELECT status FROM rag.embedding_models WHERE id = %s", (fallback_model,))["status"] == "active"
    with db.tx() as conn:   # once nothing uses it, it can be retired
        conn.execute("DELETE FROM rag.knowledge_bases WHERE slug = %s", (f"kb-{SUFFIX}",))
    authed.post(f"/models/{fallback_model}/status", data={"status": "retired"})
    assert db.one("SELECT status FROM rag.embedding_models WHERE id = %s", (fallback_model,))["status"] == "retired"


def test_create_validate_and_edit_strategy(authed):
    bad = authed.post("/strategies", data={"name": f"bad {SUFFIX}", "method": "fixed",
                                            "params": '{"max_tokens": 100, "overlap_tokens": 200}'})
    assert bad.status_code == 400 and "overlap_tokens must be smaller" in bad.text

    broken = authed.post("/strategies", data={"name": f"bad {SUFFIX}", "method": "fixed", "params": "{oops"})
    assert broken.status_code == 400 and "not valid JSON" in broken.text

    r = authed.post("/strategies", data={"name": f"Small {SUFFIX}", "method": "fixed",
                                          "params": '{"max_tokens": 40, "overlap_tokens": 5}'}, follow_redirects=False)
    assert r.status_code == 303
    sid = r.headers["location"].split("/")[2].split("?")[0]
    page = authed.get(f"/strategies/{sid}")
    assert f"Small {SUFFIX}" in page.text and "Documents using it" in page.text

    r = authed.post(f"/strategies/{sid}", data={"name": f"Small {SUFFIX}", "method": "fixed",
                                                "params": '{"max_tokens": 60, "overlap_tokens": 5}'})
    assert r.status_code == 200 and "out of date" in r.text
    row = db.one("SELECT params FROM rag.chunking_strategies WHERE id = %s", (sid,))
    assert row["params"]["max_tokens"] == 60

    audit = db.one("SELECT details FROM rag.audit_log WHERE object_type = 'chunking_strategies' AND object_id = %s "
                   "AND action = 'UPDATE' ORDER BY at DESC LIMIT 1", (sid,))
    assert audit["details"]["params"]["new"]["max_tokens"] == 60


def test_preview_compares_two_strategies(authed):
    structure = db.one("SELECT id::text FROM rag.chunking_strategies WHERE name = 'Structure-aware'")["id"]
    r = authed.post("/preview/run", data={
        "text": HANDBOOK.decode(), "a_strategy": structure,
        "b_strategy": "custom", "b_method": "fixed", "b_params": '{"max_tokens": 20, "overlap_tokens": 0}'})
    assert r.status_code == 200
    assert "Structure-aware" in r.text and "Custom settings" in r.text
    assert "Leave policy › Annual leave" in r.text
    bad = authed.post("/preview/run", data={"text": "x", "a_strategy": "custom", "a_method": "fixed",
                                            "a_params": '{"max_tokens": 0}'})
    assert "at least 1" in bad.text


def test_upload_stores_in_minio_versions_and_queues_parse(authed):
    name = f"handbook-{SUFFIX}.md"
    received = []
    pubsub = cache.r.pubsub()
    pubsub.subscribe(cache.JOBS_CHANNEL)
    pubsub.get_message(timeout=1)  # subscription confirmation

    r = authed.post(f"/kbs/{KB_ID}/upload", files={"files": (name, HANDBOOK, "text/markdown")},
                    data={"acl": "group:hr", "tags": "policy"})
    assert r.status_code == 200 and "version 1, parse queued" in r.text
    msg = pubsub.get_message(timeout=2)
    if msg and msg["type"] == "message":
        received.append(msg["data"])
    pubsub.close()
    assert received and '"job_type": "parse"' in received[0]

    doc = db.one("""SELECT d.id::text, d.acl, d.tags, d.status, v.storage_uri, v.byte_size, v.version_no
                    FROM rag.documents d JOIN rag.document_versions v ON v.id = d.current_version_id
                    WHERE d.external_id = %s""", (name,))
    assert doc["acl"] == ["group:hr"] and doc["tags"] == ["policy"] and doc["status"] == "pending"
    assert doc["byte_size"] == len(HANDBOOK)
    assert storage.get(storage.key_from_uri(doc["storage_uri"])) == HANDBOOK
    job = db.one("SELECT job_type, status FROM rag.ingestion_jobs WHERE document_id = %s", (doc["id"],))
    assert job == {"job_type": "parse", "status": "queued"}

    # same content again: skipped; changed content: version 2
    again = authed.post(f"/kbs/{KB_ID}/upload", files={"files": (name, HANDBOOK, "text/markdown")})
    assert "unchanged" in again.text
    v2 = authed.post(f"/kbs/{KB_ID}/upload", files={"files": (name, HANDBOOK + b"\nNew line.\n", "text/markdown")})
    assert "version 2, parse queued" in v2.text

    # download returns the current version's bytes
    dl = authed.get(f"/documents/{doc['id']}/download")
    assert dl.content == HANDBOOK + b"\nNew line.\n"
    dl1 = authed.get(f"/documents/{doc['id']}/download?version=1")
    assert dl1.content == HANDBOOK

    # preview reads the document back from MinIO
    structure = db.one("SELECT id::text FROM rag.chunking_strategies WHERE name = 'Structure-aware'")["id"]
    pr = authed.post("/preview/run", data={"document_id": doc["id"], "a_strategy": structure})
    assert "from MinIO" in pr.text and "25 days" in pr.text

    # document page, re-chunk, permission change and delete
    assert "Versions" in authed.get(f"/documents/{doc['id']}").text
    rc = authed.post(f"/documents/{doc['id']}/rechunk")
    assert "Re-chunk job queued" in rc.text
    rc2 = authed.post(f"/documents/{doc['id']}/rechunk")
    assert "already pending" in rc2.text
    authed.post(f"/documents/{doc['id']}/acl", data={"acl": "public"})
    assert db.one("SELECT acl FROM rag.documents WHERE id = %s", (doc["id"],))["acl"] == ["public"]
    authed.post(f"/documents/{doc['id']}/delete")
    assert db.one("SELECT status FROM rag.documents WHERE id = %s", (doc["id"],))["status"] == "deleted"


def test_automatic_strategy_in_preview_and_document_override(authed):
    auto = db.one("SELECT id::text FROM rag.chunking_strategies WHERE method = 'auto' AND tenant_id IS NULL")["id"]
    csv_text = "name,dept,salary\n" + "\n".join(f"p{i},sales,{50000 + i}" for i in range(40))

    pr = authed.post("/preview/run", data={"text": csv_text, "a_strategy": auto})
    assert "Automatic chose" in pr.text and ">table<" in pr.text and "of lines are table rows" in pr.text

    name = f"people-{SUFFIX}.csv"
    authed.post(f"/kbs/{KB_ID}/upload", files={"files": (name, csv_text.encode(), "text/csv")})
    doc_id = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (name,))["id"]
    pr = authed.post("/preview/run", data={"document_id": doc_id, "a_strategy": auto})
    assert "csv file (tabular data)" in pr.text.lower()

    # pin this one document to Automatic; it wins over the knowledge base's strategy
    r = authed.post(f"/documents/{doc_id}/strategy", data={"chunking_strategy_id": auto})
    assert "Override saved" in r.text
    assert db.one("SELECT rag.effective_chunking_strategy(%s)::text AS s", (doc_id,))["s"] == auto
    page = authed.get(f"/documents/{doc_id}").text
    assert "Automatic would choose" in page and "set on this document" in page

    # removing the override falls back to the knowledge base's strategy
    authed.post(f"/documents/{doc_id}/strategy", data={"chunking_strategy_id": ""})
    assert db.one("SELECT rag.effective_chunking_strategy(%s)::text AS s", (doc_id,))["s"] != auto


def test_kb_settings_bump_config_version_in_redis(authed):
    kb = db.one("SELECT name, embedding_model_id, fallback_embedding_model_id, chunking_strategy_id::text AS s, "
                "config FROM rag.knowledge_bases WHERE id = %s", (KB_ID,))
    before = cache.config_version(KB_ID)
    import json
    r = authed.post(f"/kbs/{KB_ID}", data={"name": kb["name"], "embedding_model_id": kb["embedding_model_id"],
                                           "fallback_embedding_model_id": kb["fallback_embedding_model_id"] or "",
                                           "chunking_strategy_id": kb["s"] or "", "config": json.dumps(kb["config"])})
    assert r.status_code == 200 and "Saved" in r.text
    assert cache.config_version(KB_ID) == before + 1
    after = db.one("SELECT fallback_embedding_model_id FROM rag.knowledge_bases WHERE id = %s", (KB_ID,))
    assert after["fallback_embedding_model_id"] == kb["fallback_embedding_model_id"]   # not wiped by a save
    bad = authed.post(f"/kbs/{KB_ID}", data={"name": kb["name"], "embedding_model_id": kb["embedding_model_id"],
                                             "config": "[1, 2]"})
    assert "must be a JSON object" in bad.text
    same = authed.post(f"/kbs/{KB_ID}", data={"name": kb["name"], "embedding_model_id": kb["embedding_model_id"],
                                              "fallback_embedding_model_id": kb["embedding_model_id"], "config": "{}"})
    assert "must differ" in same.text


def test_source_rejects_secrets_and_queues_sync(authed):
    r = authed.post(f"/kbs/{KB_ID}/sources", data={"kind": "sharepoint", "name": f"SP {SUFFIX}",
                                                   "config": '{"password": "x"}'})
    assert "store secrets in connector settings" in r.text
    r = authed.post(f"/kbs/{KB_ID}/sources", data={"kind": "sharepoint", "name": f"SP {SUFFIX}",
                                                   "default_acl": "group:hr", "config": '{"secret_ref": "sp"}'})
    assert f"SP {SUFFIX}" in r.text
    sid = db.one("SELECT id::text FROM rag.sources WHERE name = %s", (f"SP {SUFFIX}",))["id"]
    r = authed.post(f"/sources/{sid}/sync")
    assert "Sync job queued" in r.text
    assert db.one("SELECT count(*) AS n FROM rag.ingestion_jobs WHERE source_id = %s", (sid,))["n"] == 1
    db.one("DELETE FROM rag.ingestion_jobs WHERE source_id = %s RETURNING 1", (sid,))


def test_job_cancel_and_retry(authed):
    job = db.one("INSERT INTO rag.ingestion_jobs (tenant_id, job_type) VALUES (%s, 'lint_wiki') RETURNING id::text",
                 (TENANT,))["id"]
    assert "Job cancelled" in authed.post(f"/jobs/{job}/cancel").text
    assert "queued again" in authed.post(f"/jobs/{job}/retry").text
    assert db.one("SELECT status FROM rag.ingestion_jobs WHERE id = %s", (job,))["status"] == "queued"
    db.one("DELETE FROM rag.ingestion_jobs WHERE id = %s RETURNING 1", (job,))


def test_prompt_saved_locally_when_langfuse_not_configured(authed):
    from app import langfuse
    if langfuse.configured():
        pytest.skip("Langfuse keys are configured; covered by test_prompt_round_trip_with_langfuse")
    r = authed.post("/prompts/save", data={"name": f"t_{SUFFIX}", "template": "Hello {{name}}", "scope": "tenant"})
    assert "local version 1 only" in r.text
    r = authed.post("/prompts/save", data={"name": f"t_{SUFFIX}", "template": "Hi {{name}}", "scope": "tenant"})
    assert "local version 2" in r.text
    rows = db.all_rows("SELECT version, is_active FROM rag.prompt_templates WHERE name = %s ORDER BY version",
                       (f"t_{SUFFIX}",))
    assert rows == [{"version": 1, "is_active": False}, {"version": 2, "is_active": True}]
    assert "Langfuse not connected" in authed.get("/prompts").text


def test_prompt_round_trip_with_langfuse(authed):
    from app import langfuse
    if not langfuse.configured():
        pytest.skip("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to run this test")
    name = f"t_{SUFFIX}"
    r = authed.post("/prompts/save", data={"name": name, "template": "Hello {{name}}", "scope": "tenant",
                                           "promote": "on", "commit_message": "test"})
    assert "(production)" in r.text, r.text[:400]
    lf_name = db.one("SELECT langfuse_name FROM rag.prompt_templates WHERE name = %s AND is_active", (name,))["langfuse_name"]
    assert langfuse.get_prompt(lf_name)["prompt"] == "Hello {{name}}"
    staged = authed.post("/prompts/save", data={"name": name, "template": "Hi {{name}}", "scope": "tenant"})
    assert "staging" in staged.text
    assert "in sync" in authed.get("/prompts").text
    assert langfuse.trace("test-trace", input={"q": "hi"}, output="ok", tags=["test"]) is not None
    assert langfuse.delete_prompt(lf_name)          # don't leave test prompts in the Langfuse project
    assert langfuse.get_prompt(lf_name) is None


def test_back_up_now_requests_a_backup(authed):
    from app import backup, cache
    cache.r.delete(backup.REQUEST_KEY)
    r = authed.post("/backups/run")
    assert r.status_code == 200 and "Backup requested" in r.text
    assert cache.r.get(backup.REQUEST_KEY)
    cache.r.delete(backup.REQUEST_KEY)     # don't leave a real backup queued by the test

# --------------------------------------------------------------------------- cross-site requests

def test_posts_from_another_site_are_refused():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        creds = {"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]}
        # Langfuse on localhost:3000 counts as the same site as the console, so SameSite alone isn't enough
        evil = c.post("/login", data=creds, headers={"Origin": "http://localhost:3000"}, follow_redirects=False)
        assert evil.status_code == 403 and "another site" in evil.text
        bad_ref = c.post("/login", data=creds, headers={"Referer": "http://localhost:3000/page"}, follow_redirects=False)
        assert bad_ref.status_code == 403
        same = c.post("/login", data=creds, headers={"Origin": "http://testserver"}, follow_redirects=False)
        assert same.status_code == 303                                     # signed in
        assert c.get("/", headers={"Origin": "http://localhost:3000"}).status_code == 200   # reads are fine
        assert c.post("/cache/flush", headers={"Origin": "http://localhost:3000"}).status_code == 403
        assert c.post("/cache/flush", headers={"Referer": "http://testserver/cache"}).status_code == 200


def test_origin_comparison():
    from app.main import _origin_of
    assert _origin_of("http://LOCALHOST:5510/kbs?x=1") == "http://localhost:5510"
    assert _origin_of("not a url") is None

def test_cross_site_posts_are_refused_even_without_origin_or_referer():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        creds = {"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]}
        # a page can strip Origin and Referer, but the browser still says where the request came from
        for site in ("cross-site", "same-site"):
            r = c.post("/login", data=creds, headers={"Sec-Fetch-Site": site}, follow_redirects=False)
            assert r.status_code == 403, site
        ok = c.post("/login", data=creds, headers={"Sec-Fetch-Site": "same-origin"}, follow_redirects=False)
        assert ok.status_code == 303


def test_changing_document_labels_expires_cached_answers():
    import uuid
    from fastapi.testclient import TestClient
    from app import cache
    from app.main import app
    kb = "00000000-0000-0000-0000-0000000000b1"
    with TestClient(app) as c:
        c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        before = cache.config_version(kb)
        c.post(f"/kbs/{kb}/classify", data={"document_ids": [str(uuid.uuid4())], "classification": "internal"})
        assert cache.config_version(kb) == before + 1

def test_redirect_puts_messages_before_the_fragment():
    from app.console.common import redirect
    assert redirect("/evals/x#drafts", msg="Saved.").headers["location"] == "/evals/x?msg=Saved.#drafts"
    assert redirect("/kbs?show=1", err="No").headers["location"] == "/kbs?show=1&err=No"

def test_kb_page_shows_indexing_status_and_jobs_filter_by_kb(authed):
    """Change 0025: the knowledge base page says whether indexing is complete; the Jobs page filters by it."""
    kb = "00000000-0000-0000-0000-0000000000b1"
    page = authed.get(f"/kbs/{kb}").text
    assert 'id="indexing"' in page and "Last passage indexed:" in page and f"/jobs?kb={kb}" in page
    assert "Complete" in page or "In progress" in page
    jobs = authed.get(f"/jobs?kb={kb}")
    assert jobs.status_code == 200 and "<th>Finished</th>" in jobs.text and "All knowledge bases" in jobs.text
    assert authed.get("/jobs?kb=not-a-uuid").status_code == 200


def test_indexing_status_counts_vectors_per_model():
    kb = "00000000-0000-0000-0000-0000000000b1"
    s = knowledge_bases.indexing_status(kb, db.one("SELECT * FROM rag.knowledge_bases WHERE id = %s", (kb,)))
    assert len(s["models"]) == 2 and all(0 <= m["done"] <= m["expected"] for m in s["models"])
    assert s["complete"] == (s["open"] == 0 and all(m["done"] >= m["expected"] for m in s["models"]))


def test_kb_mcp_checkbox_turns_mcp_on_and_off(authed):
    """Change 0026: 'Available to AI tools over MCP' sets config.mcp.enabled and keeps the other settings."""
    import json
    kb = db.one("SELECT name, embedding_model_id, fallback_embedding_model_id, chunking_strategy_id::text AS s, "
                "config FROM rag.knowledge_bases WHERE id = %s", (KB_ID,))
    form = {"name": kb["name"], "embedding_model_id": kb["embedding_model_id"],
            "fallback_embedding_model_id": kb["fallback_embedding_model_id"] or "",
            "chunking_strategy_id": kb["s"] or "", "about": (kb["config"] or {}).get("about", ""),
            "config": json.dumps({k: v for k, v in (kb["config"] or {}).items() if k not in ("about", "mcp")})}
    try:
        assert "Saved" in authed.post(f"/kbs/{KB_ID}", data={**form, "mcp_enabled": "on"}).text
        cfg = db.one("SELECT config FROM rag.knowledge_bases WHERE id = %s", (KB_ID,))["config"]
        assert cfg["mcp"] == {"enabled": True}
        assert {k: v for k, v in cfg.items() if k != "mcp"} == {k: v for k, v in (kb["config"] or {}).items() if k != "mcp"}
        page = authed.get(f"/kbs/{KB_ID}").text
        assert 'name="mcp_enabled" checked' in page and '"mcp"' not in page.split('name="config"', 1)[1].split("</textarea>", 1)[0]
        authed.post(f"/kbs/{KB_ID}", data=form)
        assert db.one("SELECT config FROM rag.knowledge_bases WHERE id = %s", (KB_ID,))["config"]["mcp"] == {"enabled": False}
    finally:
        db.one("UPDATE rag.knowledge_bases SET config = %s WHERE id = %s RETURNING 1", (json.dumps(kb["config"]), KB_ID))
