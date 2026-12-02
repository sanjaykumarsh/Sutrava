"""Knowledge graph and wiki: unit tests, then the real pipeline on test documents (stop the live worker first)."""
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from app import db, graph, search, storage, worker

# --------------------------------------------------------------------------- unit


@pytest.mark.parametrize("raw,expected", [
    ("Shri  Ramesh Patel", "ramesh patel"), ("Dr. A. Kumar", "a kumar"), ("Board of Governors!", "board of governors"),
])
def test_normalise(raw, expected):
    assert graph.normalise(raw) == expected


def test_parse_json_tolerates_fences_and_chatter():
    assert graph.parse_json('```json\n{"entities": []}\n```') == {"entities": []}
    assert graph.parse_json('Here you go: {"a": 1} hope that helps') == {"a": 1}
    with pytest.raises(ValueError):
        graph.parse_json("no json here")


def test_batches_respect_count_and_size():
    chunks = [{"content": "x" * 5000} for _ in range(5)] + [{"content": "y"} for _ in range(20)]
    sizes = [len(b) for b in graph.batches(chunks)]
    assert sum(sizes) == 25 and max(sizes) <= graph.BATCH_CHUNKS and sizes[0] == 2   # 2 x 5000 chars fit


def test_slug_and_graph_merge():
    assert graph.slugify("Board of Governors (2025)") == "board-of-governors-2025"
    results = [{"chunk_id": "a", "score": 0.03}, {"chunk_id": "b", "score": 0.02}]
    merged = search.add_graph(results, [{"chunk_id": "c", "score": 0}, {"chunk_id": "b", "score": 0}])
    assert [r["chunk_id"] for r in merged][0] in ("a", "b") and {r["chunk_id"] for r in merged} == {"a", "b", "c"}


# --------------------------------------------------------------------------- integration

SUFFIX = uuid.uuid4().hex[:6]
KB_ID = "00000000-0000-0000-0000-0000000000b1"
GOVERNORS = (f"# Centre governance {SUFFIX}\n\nThe Board of Governors governs the community trust. Asha Patel is the Treasurer "
            "of the Board of Governors and Vikram Rao is the Chairman of the Board of Governors. The Treasurer reports "
            "to the Chairman. The Board of Governors meets on the first Sunday of every month.\n\n## Events\n\n"
            "The Operations Committee organizes the Harvest Dinner, which is held at the Main Hall. The Operations "
            "Committee is part of the community trust.").encode()
HR_NOTE = (f"# HR note {SUFFIX}\n\nThe Board of Governors approves salaries. The Treasurer of the Board of Governors "
           "signs all payment cheques.").encode()


def _live_workers() -> int:
    from app import cache
    try:
        return dict(cache.r.pubsub_numsub(cache.JOBS_CHANNEL)).get(cache.JOBS_CHANNEL, 0)
    except Exception:
        return 0


def run_jobs(where: str, params: tuple, limit: int = 30) -> list[str]:
    out = []
    for _ in range(limit):
        job = db.one(f"""UPDATE rag.ingestion_jobs SET status = 'running', attempts = attempts + 1, locked_at = now(),
                                started_at = now(), locked_by = 'test'
                         WHERE id = (SELECT id FROM rag.ingestion_jobs WHERE status = 'queued' AND ({where})
                                       ORDER BY priority DESC, created_at LIMIT 1) RETURNING *""", params)
        if not job:
            break
        out.append(f"{job['job_type']}:{worker.run_job(job)}")
    return out


@pytest.fixture(scope="module")
def env():
    if _live_workers():
        pytest.skip("A live worker is running and would take these tests' jobs. Run with it stopped.")
    from app.main import app as console_app
    original = db.one("SELECT config FROM rag.knowledge_bases WHERE id = %s", (KB_ID,))["config"]
    with TestClient(console_app) as console:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        db.one("UPDATE rag.knowledge_bases SET config = %s WHERE id = %s RETURNING 1",
               (Jsonb({**original, "graph": {"enabled": True}, "wiki": {"enabled": True, "min_mentions": 1}}), KB_ID))
        try:
            yield {"console": console}
        finally:
            _cleanup(original)


def _cleanup(original):
    with db.tx() as conn:
        for d in conn.execute("""SELECT v.storage_uri, v.parsed_uri FROM rag.documents d JOIN rag.document_versions v
                                 ON v.document_id = d.id WHERE d.knowledge_base_id = %s""", (KB_ID,)).fetchall():
            for uri in (d["storage_uri"], d["parsed_uri"]):
                if uri:
                    storage.remove(storage.key_from_uri(uri))
        conn.execute("DELETE FROM rag.wiki_pages WHERE knowledge_base_id = %s", (KB_ID,))
        conn.execute("DELETE FROM rag.documents WHERE knowledge_base_id = %s", (KB_ID,))
        conn.execute("SELECT rag.refresh_graph(%s)", (KB_ID,))
        conn.execute("DELETE FROM rag.ingestion_jobs WHERE job_type = 'compile_wiki' AND payload->>'kb_id' = %s", (KB_ID,))
        conn.execute("UPDATE rag.knowledge_bases SET config = %s WHERE id = %s", (Jsonb(original), KB_ID))


def upload(env, name, data, acl="public", classification="internal"):
    env["console"].post(f"/kbs/{KB_ID}/upload", files={"files": (name, data)},
                        data={"acl": acl, "classification": classification, "unzip": "on"})
    return db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (name,))["id"]


def entity(name_like, type_):
    return db.one("""SELECT e.id::text, e.canonical_name, e.acl FROM rag.entities e JOIN rag.entity_types t ON t.id = e.type_id
                     WHERE e.knowledge_base_id = %s AND t.name = %s AND lower(e.canonical_name) LIKE %s
                     ORDER BY length(e.canonical_name) LIMIT 1""", (KB_ID, type_, f"%{name_like}%"))


def test_extraction_builds_the_graph(env):
    doc = upload(env, f"governance-{SUFFIX}.md", GOVERNORS)
    outcomes = run_jobs("document_id = %s", (doc,))
    assert outcomes[:4] == ["parse:succeeded", "chunk:succeeded", "embed:succeeded", "extract_entities:succeeded"], outcomes
    board = entity("board of governors", "Committee")
    asha = entity("asha patel", "Person")
    assert board and asha, "expected the Board of Governors and Asha Patel to be extracted"
    rels = db.all_rows("""SELECT rt.name, s.canonical_name AS s, t.canonical_name AS t FROM rag.relations r
                          JOIN rag.relation_types rt ON rt.id = r.type_id JOIN rag.entities s ON s.id = r.source_entity_id
                          JOIN rag.entities t ON t.id = r.target_entity_id WHERE r.knowledge_base_id = %s""", (KB_ID,))
    assert len(rels) >= 3 and all(r["name"] for r in rels)
    assert any("Asha" in r["s"] for r in rels)
    assert board["acl"] == ["public"]                                  # follows the passages that mention it
    page = env["console"].get(f"/entities/{board['id']}")
    assert page.status_code == 200 and "Board of Governors" in page.text


def test_wiki_page_is_compiled_with_citations_and_permissions(env):
    assert run_jobs("job_type = 'compile_wiki' AND payload->>'kb_id' = %s", (KB_ID,)) == ["compile_wiki:succeeded"]
    page = db.one("""SELECT w.id::text, w.title, w.content_md, w.acl, w.status, w.document_id::text
                     FROM rag.wiki_pages w JOIN rag.entities e ON e.id = w.entity_id
                     WHERE w.knowledge_base_id = %s AND lower(w.title) LIKE '%%board of governors%%'""", (KB_ID,))
    assert page and page["status"] == "published" and page["acl"] == ["public"]
    assert "[1]" in page["content_md"] and "## Sources" in page["content_md"] and f"governance-{SUFFIX}.md" in page["content_md"]
    # the page is a document too: it gets parsed, chunked and embedded, then it's searchable
    assert run_jobs("document_id = %s", (page["document_id"],))[-1] == "embed:succeeded"
    assert env["console"].get(f"/wiki/{page['id']}").status_code == 200
    graph_page = env["console"].get(f"/kbs/{KB_ID}/graph").text
    assert "Board of Governors" in graph_page


def test_search_uses_the_graph(env):
    result = search.search(KB_ID, "Who is on the Board of Governors?", k=6)
    assert any("Knowledge graph" in n for n in result["notes"])
    assert any("Asha Patel" in r["content"] for r in result["results"])


def test_search_follows_graph_relations_one_hop(env):
    """Change 0006: relations of an entity named in the question add their evidence passages."""
    related = db.one("""SELECT count(*) AS n FROM rag.relations r JOIN rag.entities e
                          ON e.id IN (r.source_entity_id, r.target_entity_id)
                        WHERE r.knowledge_base_id = %s AND r.evidence_chunk_id IS NOT NULL
                          AND lower(e.canonical_name) LIKE '%%board of governors%%'""", (KB_ID,))["n"]
    if not related:
        pytest.skip("extraction found no relations for the Board of Governors this time")
    rows, linked = search.graph_hop_candidates(KB_ID, "Who is on the Board of Governors?")
    assert rows and linked and all(r["chunk_id"] for r in rows)
    result = search.search(KB_ID, "Who is on the Board of Governors?", k=6)
    assert any("followed relations" in n for n in result["notes"])


def test_wiki_permissions_are_the_intersection_of_sources(env):
    hr = upload(env, f"hr-{SUFFIX}.md", HR_NOTE, acl=f"group:hr-{SUFFIX}")
    run_jobs("document_id = %s", (hr,))
    db.one("UPDATE rag.ingestion_jobs SET run_after = now() WHERE job_type = 'compile_wiki' AND status = 'queued' "
           "AND payload->>'kb_id' = %s RETURNING 1", (KB_ID,))
    run_jobs("job_type = 'compile_wiki' AND payload->>'kb_id' = %s", (KB_ID,))
    page = db.one("""SELECT w.acl, (SELECT count(DISTINCT c.document_id) FROM rag.wiki_page_sources s
                                    JOIN rag.chunks c ON c.id = s.chunk_id WHERE s.page_id = w.id) AS docs
                     FROM rag.wiki_pages w WHERE w.knowledge_base_id = %s AND lower(w.title) LIKE '%%board of governors%%'""",
                  (KB_ID,))
    if page["docs"] > 1:          # built from both the public and the HR-only document
        assert "public" not in page["acl"]


BANK = (b"# Bank\n\nThe community trust banks with First County Bank. "
        b"Asha Patel signs for the trust at First County Bank.")


def test_confidential_documents_are_left_out_of_the_graph_by_default(env):
    doc = upload(env, f"bank-{SUFFIX}.md", BANK, classification="confidential")
    outcomes = run_jobs("document_id = %s", (doc,))
    assert "embed:succeeded" in outcomes and not any(o.startswith("extract_entities") for o in outcomes), outcomes
    assert not db.one("SELECT 1 AS x FROM rag.entity_mentions WHERE document_id = %s", (doc,))


def test_confidential_documents_use_only_the_local_model_when_included(env):
    cfg = db.one("SELECT config FROM rag.knowledge_bases WHERE id = %s", (KB_ID,))["config"]
    db.one("UPDATE rag.knowledge_bases SET config = %s WHERE id = %s RETURNING 1",
           (Jsonb({**cfg, "graph": {**cfg["graph"], "include_confidential": True}}), KB_ID))
    doc = upload(env, f"bank2-{SUFFIX}.md", BANK + b" The branch is on Palm Avenue.", classification="confidential")
    run_jobs("document_id = %s", (doc,))
    result = db.one("SELECT result FROM rag.ingestion_jobs WHERE document_id = %s AND job_type = 'extract_entities'",
                    (doc,))["result"]
    assert result["models"] and all(m.startswith("ollama:") for m in result["models"])


@pytest.mark.parametrize("acls,expected", [
    ([["public"], ["public"]], {"public"}),
    ([["public"], ["group:hr"]], {"group:hr"}),                       # was {} (nobody, not even HR)
    ([["public", "group:x"], ["group:hr", "group:board"], ["group:hr"]], {"group:hr"}),
    ([["group:hr"], ["group:finance"]], set()),                       # no shared key: hidden (safe)
    ([], set()),
])
def test_wiki_acl_treats_public_as_everyone(acls, expected):
    assert graph.wiki_acl(acls) == expected


class _Rollback(Exception):
    pass


def test_database_wiki_acl_matches_python():
    """rag.refresh_wiki_page_acl applies the same rule (checked on a throwaway page, rolled back)."""
    seen = {}
    try:
        with db.tx() as conn:
            chunks = conn.execute("SELECT id, tenant_id FROM rag.chunks WHERE is_active LIMIT 2").fetchall()
            if len(chunks) < 2:
                pytest.skip("needs two passages")
            tenant = chunks[0]["tenant_id"]
            kb = conn.execute("SELECT knowledge_base_id FROM rag.chunks WHERE id = %s", (chunks[0]["id"],)).fetchone()
            page = conn.execute("""INSERT INTO rag.wiki_pages (tenant_id, knowledge_base_id, slug, title, page_type, content_md)
                                   VALUES (%s, %s, %s, 'acl test', 'entity', 'x') RETURNING id""",
                                (tenant, kb["knowledge_base_id"], f"acl-test-{SUFFIX}")).fetchone()["id"]
            conn.execute("UPDATE rag.chunks SET acl = '{public}' WHERE id = %s", (chunks[0]["id"],))
            conn.execute("UPDATE rag.chunks SET acl = '{group:hr}' WHERE id = %s", (chunks[1]["id"],))
            for c in chunks:
                conn.execute("INSERT INTO rag.wiki_page_sources (page_id, chunk_id, tenant_id) VALUES (%s, %s, %s)",
                             (page, c["id"], tenant))
            seen["acl"] = conn.execute("SELECT acl FROM rag.wiki_pages WHERE id = %s", (page,)).fetchone()["acl"]
            raise _Rollback()                 # leave no trace
    except _Rollback:
        pass
    assert seen["acl"] == ["group:hr"]

def test_wiki_page_permissions_cover_every_passage_the_model_saw(monkeypatch):
    """An uncited restricted passage, or a relationship from a document outside the page's passages, must not
    reach a page wider than its sources (fakes stand in for the database and the model)."""
    from contextlib import contextmanager
    from app import ingest, llm
    evidence = [{"id": "c-public", "content": "The Board meets monthly.", "context_prefix": None, "acl": ["public"],
                 "title": "Minutes", "classification": "internal", "external_id": "minutes.docx", "weight": 3},
                {"id": "c-hr", "content": "Board members are paid a stipend.", "context_prefix": None, "acl": ["group:hr"],
                 "title": "Pay", "classification": "internal", "external_id": "pay.docx", "weight": 1}]
    seen = {"queries": [], "sources": None, "acl": None}

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def fetchall(self):
            return self.rows

        def fetchone(self):
            return self.rows[0] if self.rows else None

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def executemany(self, sql, rows):
            seen["sources"] = sorted(r[1] for r in rows)

    class Conn:
        def execute(self, sql, params=None):
            seen["queries"].append((sql, params))
            if "FROM rag.entity_mentions" in sql:
                return Result(evidence)
            if "FROM rag.relations" in sql:
                return Result([])
            if "INSERT INTO rag.wiki_pages" in sql:
                return Result([{"id": "page-1"}])
            return Result([])

        def cursor(self):
            return Cursor()

    @contextmanager
    def tx():
        yield Conn()
    monkeypatch.setattr(graph, "prompt_text", lambda conn, name, default: (default, None))
    monkeypatch.setattr(llm, "complete", lambda *a, **k: {"text": "The Board meets monthly [1].", "model": "fake"})
    monkeypatch.setattr(graph, "REDACT_WIKI", False)

    class Stored:
        document_id = "doc-1"

    def store(conn, tenant, kb, source, path, data, mime, opts):
        seen["acl"] = opts.acl
        return Stored()
    monkeypatch.setattr(ingest, "store_file", store)
    subject = {"id": "e1", "canonical_name": "Board", "type": "Committee"}
    assert graph._compile_page(tx, "t", "kb", {"id": "s"}, subject, ["Board"], set(), True) == "built"
    rel_sql, rel_params = next(q for q in seen["queries"] if "FROM rag.relations" in q[0])
    assert "evidence_chunk_id" in rel_sql and sorted(rel_params[2]) == ["c-hr", "c-public"]
    assert seen["acl"] == ["group:hr"]                       # only [1] (public) was cited, but HR text was seen
    assert seen["sources"] == ["c-hr", "c-public"]           # the database trigger recomputes from all of them


def test_documents_turning_confidential_take_their_wiki_pages_along():
    """Migration 17's trigger, on real data inside a transaction that is always rolled back."""
    seen = {}
    try:
        with db.tx() as conn:
            doc = conn.execute("""
                SELECT d.id, d.knowledge_base_id FROM rag.documents d
                WHERE d.status = 'active' AND d.classification NOT IN ('confidential', 'restricted')
                  AND EXISTS (SELECT 1 FROM rag.wiki_page_sources s JOIN rag.chunks c ON c.id = s.chunk_id
                              WHERE c.document_id = d.id)
                  AND EXISTS (SELECT 1 FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                              JOIN rag.embedding_models m ON m.id = e.model_id
                              WHERE c.document_id = d.id AND m.provider NOT IN ('baai', 'ollama'))
                LIMIT 1""").fetchone()
            if not doc:
                pytest.skip("needs a document with cloud vectors that a wiki page was built from")
            conn.execute("UPDATE rag.documents SET classification = 'confidential' WHERE id = %s", (doc["id"],))
            seen["cloud"] = conn.execute("""SELECT count(*) AS n FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                                            JOIN rag.embedding_models m ON m.id = e.model_id
                                            WHERE c.document_id = %s AND m.provider NOT IN ('baai', 'ollama')""",
                                         (doc["id"],)).fetchone()["n"]
            seen["pages"] = conn.execute("""
                SELECT w.status, w.classification, wd.classification AS doc_class,
                       (SELECT count(*) FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                        JOIN rag.embedding_models m ON m.id = e.model_id
                        WHERE c.document_id = w.document_id AND m.provider NOT IN ('baai', 'ollama')) AS wiki_cloud
                FROM rag.wiki_pages w LEFT JOIN rag.documents wd ON wd.id = w.document_id
                WHERE w.id IN (SELECT s.page_id FROM rag.wiki_page_sources s JOIN rag.chunks c ON c.id = s.chunk_id
                               WHERE c.document_id = %s)""", (doc["id"],)).fetchall()
            raise _Rollback()
    except _Rollback:
        pass
    assert seen["cloud"] == 0
    assert seen["pages"] and all(p["status"] == "stale" and p["classification"] == "confidential" for p in seen["pages"])
    assert all(p["doc_class"] in (None, "confidential") and p["wiki_cloud"] == 0 for p in seen["pages"])


def test_deleting_a_document_prunes_its_graph_entities():
    seen = {}
    try:
        with db.tx() as conn:
            row = conn.execute("""
                SELECT e.id AS entity_id, min(c.document_id::text)::uuid AS document_id FROM rag.entities e
                JOIN rag.entity_mentions m ON m.entity_id = e.id JOIN rag.chunks c ON c.id = m.chunk_id AND c.is_active
                WHERE NOT EXISTS (SELECT 1 FROM rag.relations r WHERE r.source_entity_id = e.id OR r.target_entity_id = e.id)
                GROUP BY e.id HAVING count(DISTINCT c.document_id) = 1 LIMIT 1""").fetchone()
            if not row:
                pytest.skip("needs an entity mentioned by exactly one document")
            conn.execute("UPDATE rag.documents SET status = 'deleted' WHERE id = %s", (row["document_id"],))
            seen["left"] = conn.execute("SELECT count(*) AS n FROM rag.entities WHERE id = %s",
                                        (row["entity_id"],)).fetchone()["n"]
            raise _Rollback()
    except _Rollback:
        pass
    assert seen["left"] == 0

def test_a_document_turning_confidential_leaves_the_graph():
    seen = {}
    try:
        with db.tx() as conn:
            doc = conn.execute("""
                SELECT d.id FROM rag.documents d JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
                WHERE d.status = 'active' AND d.classification NOT IN ('confidential', 'restricted')
                  AND NOT coalesce((kb.config -> 'graph' ->> 'include_confidential')::boolean, false)
                  AND EXISTS (SELECT 1 FROM rag.entity_mentions m WHERE m.document_id = d.id)
                LIMIT 1""").fetchone()
            if not doc:
                pytest.skip("needs a document with graph mentions")
            conn.execute("UPDATE rag.documents SET classification = 'confidential' WHERE id = %s", (doc["id"],))
            seen["mentions"] = conn.execute("SELECT count(*) AS n FROM rag.entity_mentions WHERE document_id = %s",
                                            (doc["id"],)).fetchone()["n"]
            seen["relations"] = conn.execute("""SELECT count(*) AS n FROM rag.relations r JOIN rag.chunks c
                                                ON c.id = r.evidence_chunk_id WHERE c.document_id = %s""",
                                             (doc["id"],)).fetchone()["n"]
            raise _Rollback()
    except _Rollback:
        pass
    assert seen == {"mentions": 0, "relations": 0}