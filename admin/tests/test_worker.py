"""End-to-end ingestion tests: upload -> parse -> chunk -> embed -> search, on real services.

Only jobs for this test's own documents are run (claimed by id), so queued jobs for real
documents are never touched. Needs Ollama with bge-m3; Gemini parts run when a key is set.
"""
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db, embeddings, search, storage, worker
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
KB_ID = "00000000-0000-0000-0000-0000000000b1"


def _gemini_works() -> bool:
    """A key may be set but unusable (quota, billing), so actually try it."""
    if not embeddings.GEMINI_API_KEY:
        return False
    try:
        model = {"id": 0, "provider": "google", "name": "gemini-embedding-001", "dimensions": 1536}
        embeddings.embed(model, ["probe"], task="query", timeout=10)
        return True
    except embeddings.EmbeddingError:
        return False


GEMINI_ON = _gemini_works()
POLICY = ("# Volunteer handbook\n\n## Lemonade distribution\n\nVolunteers distribute lemonade after the evening talk "
          "at 7:30 pm every day. Gloves must be worn.\n\n## Parking\n\nParking is available behind the hall; "
          "the gate closes at 10 pm.\n").encode()


def _live_workers() -> int:
    """Workers subscribed to job notifications. A live worker would grab these tests' jobs."""
    from app import cache
    try:
        return dict(cache.r.pubsub_numsub(cache.JOBS_CHANNEL)).get(cache.JOBS_CHANNEL, 0)
    except Exception:
        return 0


@pytest.fixture(scope="module")
def authed():
    if _live_workers():
        pytest.skip("A live worker is running and would take these tests' jobs. Run them with it stopped: "
                    "docker compose stop worker; (run tests); docker compose start worker")
    with TestClient(app) as c:
        c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        yield c
        with db.tx() as conn:
            for d in conn.execute("SELECT v.storage_uri, v.parsed_uri FROM rag.documents d JOIN rag.document_versions v "
                                  "ON v.document_id = d.id WHERE d.external_id LIKE %s", (f"%{SUFFIX}%",)).fetchall():
                for uri in (d["storage_uri"], d["parsed_uri"]):
                    if uri:
                        storage.remove(storage.key_from_uri(uri))
            conn.execute("DELETE FROM rag.documents WHERE external_id LIKE %s", (f"%{SUFFIX}%",))


def upload(client, name: str, data: bytes, classification: str = "internal") -> str:
    client.post(f"/kbs/{KB_ID}/upload", files={"files": (name, data)}, data={"classification": classification})
    return db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (name,))["id"]


def process(doc_id: str, max_jobs: int = 10) -> list[str]:
    """Run this document's runnable jobs, in queue order, until none are left."""
    outcomes = []
    for _ in range(max_jobs):
        job = db.one("""UPDATE rag.ingestion_jobs SET status = 'running', attempts = attempts + 1, locked_at = now(),
                               started_at = now(), locked_by = 'test'
                        WHERE id = (SELECT id FROM rag.ingestion_jobs WHERE document_id = %s AND status = 'queued'
                                      AND run_after <= now() ORDER BY priority DESC, created_at LIMIT 1)
                        RETURNING *""", (doc_id,))
        if not job:
            break
        outcomes.append(f"{job['job_type']}:{worker.run_job(job)}")
    return outcomes


def vectors_by_model(doc_id: str) -> dict:
    return {r["name"]: r["n"] for r in db.all_rows("""
        SELECT m.name, count(*) AS n FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
        JOIN rag.embedding_models m ON m.id = e.model_id WHERE c.document_id = %s GROUP BY m.name""", (doc_id,))}


def test_full_pipeline_embeds_with_both_models_and_is_searchable(authed):
    doc_id = upload(authed, f"volunteers-{SUFFIX}.md", POLICY)
    assert process(doc_id) == ["parse:succeeded", "chunk:succeeded", "embed:succeeded"]

    doc = db.one("SELECT status, chunking_decision FROM rag.documents WHERE id = %s", (doc_id,))
    assert doc["status"] == "active" and doc["chunking_decision"]["chunks"] >= 1
    version = db.one("SELECT parsed_uri, parser FROM rag.document_versions v JOIN rag.documents d "
                     "ON d.current_version_id = v.id WHERE d.id = %s", (doc_id,))
    assert version["parser"] == "text" and storage.exists(storage.key_from_uri(version["parsed_uri"]))

    chunks = db.one("SELECT count(*) AS n FROM rag.chunks WHERE document_id = %s AND level = 0", (doc_id,))["n"]
    vectors = vectors_by_model(doc_id)
    assert vectors["bge-m3"] == chunks
    report = db.one("SELECT result FROM rag.ingestion_jobs WHERE document_id = %s AND job_type = 'embed' "
                    "AND status = 'succeeded'", (doc_id,))["result"]
    if GEMINI_ON:
        assert vectors["gemini-embedding-001"] == chunks
    elif embeddings.GEMINI_API_KEY:   # key set but failing (quota/outage): local only, backfill queued
        assert "backfill queued" in report["gemini-embedding-001"]
    else:
        assert "not configured" in report["gemini-embedding-001"]

    embeddings._breaker.clear()
    result = search.search(KB_ID, "when is lemonade distributed", k=3)
    assert any("7:30 pm" in r["content"] for r in result["results"])
    assert result["model"] == ("gemini-embedding-001" if GEMINI_ON else "bge-m3")
    if not GEMINI_ON:
        assert result["fallback_reason"]
    local = search.search(KB_ID, "when does the parking gate close", k=3, force_fallback=True)
    assert local["model"] == "bge-m3" and any("10 pm" in r["content"] for r in local["results"])


def test_confidential_documents_never_reach_the_cloud_model(authed):
    doc_id = upload(authed, f"bank-letter-{SUFFIX}.txt", b"Account 1234 balance statement for the trust.",
                    classification="confidential")
    process(doc_id)
    vectors = vectors_by_model(doc_id)
    assert set(vectors) == {"bge-m3"}
    report = db.one("SELECT result FROM rag.ingestion_jobs WHERE document_id = %s AND job_type = 'embed'",
                    (doc_id,))["result"]
    assert "stay local" in report["gemini-embedding-001"]


@pytest.mark.skipif(not GEMINI_ON, reason="needs a working Gemini key (set, with quota)")
def test_gemini_outage_keeps_document_searchable_and_queues_backfill(authed, monkeypatch):
    embeddings._breaker.clear()
    monkeypatch.setattr(embeddings, "GEMINI_URL", "http://127.0.0.1:9")   # nothing listens there
    doc_id = upload(authed, f"outage-{SUFFIX}.txt", b"The kitchen opens at 6 am for volunteers.")
    process(doc_id)
    assert db.one("SELECT status FROM rag.documents WHERE id = %s", (doc_id,))["status"] == "active"
    assert set(vectors_by_model(doc_id)) == {"bge-m3"}
    backfill = db.one("""SELECT payload, run_after > now() AS delayed FROM rag.ingestion_jobs
                         WHERE document_id = %s AND job_type = 'embed' AND status = 'queued'""", (doc_id,))
    assert backfill["delayed"] and backfill["payload"]["reason"] == "backfill after failure"

    # search falls back too, and still finds the document
    result = search.search(KB_ID, "when does the kitchen open", k=3)
    assert result["model"] == "bge-m3" and "failed" in result["fallback_reason"]
    assert any("6 am" in r["content"] for r in result["results"])

    # Gemini is back: the backfill job adds the missing vectors
    monkeypatch.undo()
    embeddings._breaker.clear()
    db.one("UPDATE rag.ingestion_jobs SET run_after = now() WHERE document_id = %s AND status = 'queued' RETURNING 1",
           (doc_id,))
    assert process(doc_id) == ["embed:succeeded"]
    assert set(vectors_by_model(doc_id)) == {"bge-m3", "gemini-embedding-001"}


def test_gemini_failure_during_ingestion_queues_backfill_without_blocking(authed, monkeypatch):
    """Runs whether or not the real key works: Gemini is forced to fail."""
    monkeypatch.setattr(embeddings, "GEMINI_API_KEY", "forced-failure-key")
    monkeypatch.setattr(embeddings, "GEMINI_URL", "http://127.0.0.1:9")
    doc_id = upload(authed, f"forced-{SUFFIX}.txt", b"The library opens on Sundays at noon.")
    assert process(doc_id)[-1] == "embed:succeeded"
    assert db.one("SELECT status FROM rag.documents WHERE id = %s", (doc_id,))["status"] == "active"
    assert set(vectors_by_model(doc_id)) == {"bge-m3"}
    assert db.one("""SELECT count(*) AS n FROM rag.ingestion_jobs WHERE document_id = %s AND job_type = 'embed'
                     AND status = 'queued' AND run_after > now()""", (doc_id,))["n"] == 1


def test_confidential_without_local_model_fails_loudly(authed):
    doc_id = upload(authed, f"secret-{SUFFIX}.txt", b"Trust bank account details.", classification="restricted")
    db.one("UPDATE rag.knowledge_bases SET fallback_embedding_model_id = NULL WHERE id = %s RETURNING 1", (KB_ID,))
    try:
        outcomes = process(doc_id)
    finally:
        db.one("UPDATE rag.knowledge_bases SET fallback_embedding_model_id = "
               "(SELECT id FROM rag.embedding_models WHERE name = 'bge-m3') WHERE id = %s RETURNING 1", (KB_ID,))
    assert outcomes[-1] == "embed:failed"
    err = db.one("SELECT error FROM rag.ingestion_jobs WHERE document_id = %s AND job_type = 'embed'", (doc_id,))
    assert "no local fallback model" in err["error"]


def test_unsupported_file_fails_permanently_with_a_clear_message(authed):
    doc_id = upload(authed, f"legacy-{SUFFIX}.doc", b"\xd0\xcf\x11\xe0 old word file")
    assert process(doc_id) == ["parse:failed"]
    job = db.one("SELECT attempts, error FROM rag.ingestion_jobs WHERE document_id = %s", (doc_id,))
    assert job["attempts"] == 1 and "Save the file as" in job["error"]
    assert db.one("SELECT status FROM rag.documents WHERE id = %s", (doc_id,))["status"] == "failed"


def test_search_page_renders_results(authed):
    r = authed.get("/search", params={"kb_id": KB_ID, "q": "lemonade gloves", "k": 3})
    assert r.status_code == 200 and "Answered with" in r.text
