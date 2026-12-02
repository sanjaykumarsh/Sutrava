"""Change 0036: the first five minutes. Local models a fresh install needs, and the sample knowledge base."""
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db, samples, storage, worker
from app.console.common import _create_kb
from app.main import app

TENANT = "00000000-0000-0000-0000-000000000001"
SLUG = f"sample-test-{uuid.uuid4().hex[:8]}"


def _drop_kb(slug: str) -> None:
    with db.tx() as conn:
        rows = conn.execute("""SELECT v.storage_uri FROM rag.document_versions v JOIN rag.documents d ON d.id = v.document_id
                               JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
                               WHERE kb.slug = %s AND kb.tenant_id = %s""", (slug, TENANT)).fetchall()
        for r in rows:
            if r["storage_uri"]:
                storage.remove(storage.key_from_uri(r["storage_uri"]))
        conn.execute("DELETE FROM rag.ingestion_jobs WHERE document_id IN (SELECT d.id FROM rag.documents d "
                     "JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id WHERE kb.slug = %s)", (slug,))
        conn.execute("DELETE FROM rag.knowledge_bases WHERE slug = %s AND tenant_id = %s", (slug, TENANT))


@pytest.fixture
def sample_kb():
    try:
        yield samples.seed(TENANT, _create_kb, slug=SLUG)
    finally:
        _drop_kb(SLUG)


def test_a_fresh_install_pulls_the_local_answer_and_embedding_models():
    with db.tx() as conn:
        names = worker.local_models_to_prepare(conn)
    assert "bge-m3" in names and "granite4.2:3b" in names and "qwen3.5:4b" in names    # change 0039
    assert names == sorted(set(names))


def test_the_sample_knowledge_base_has_documents_at_each_level(sample_kb):
    docs = db.all_rows("SELECT external_id, classification, acl FROM rag.documents WHERE knowledge_base_id = %s",
                       (sample_kb,))
    levels = {d["external_id"]: d["classification"] for d in docs}
    assert len(levels) == len(samples.FILES)
    assert levels["company-overview.md"] == "public"
    assert levels["salary-bands.md"] == "confidential"
    assert all(d["acl"] == ["public"] for d in docs)
    kb = db.one("SELECT name, description FROM rag.knowledge_bases WHERE id = %s", (sample_kb,))
    assert kb["name"].startswith("Sample:") and "?" in kb["description"]


def test_adding_the_samples_twice_changes_nothing(sample_kb):
    again = samples.seed(TENANT, _create_kb, slug=SLUG)
    assert again == sample_kb
    n = db.one("SELECT count(*) AS n FROM rag.documents WHERE knowledge_base_id = %s", (sample_kb,))["n"]
    assert n == len(samples.FILES)


def test_the_sample_button_adds_the_knowledge_base():
    existed = db.one("SELECT 1 FROM rag.knowledge_bases WHERE slug = %s AND tenant_id = %s", (samples.SLUG, TENANT))
    with TestClient(app) as c:
        c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        assert "Add the sample knowledge base" in c.get("/kbs").text
        r = c.post("/kbs/sample", follow_redirects=False)
        try:
            assert r.status_code == 303 and r.headers["location"].startswith("/kbs/")
        finally:
            if not existed:
                _drop_kb(samples.SLUG)


def test_ollama_names_without_a_tag_mean_latest():
    from app.utility import ollama_tag as full_tag
    assert full_tag("bge-m3") == "bge-m3:latest" and full_tag("qwen2.5:3b") == "qwen2.5:3b"
    assert full_tag("qwen2.5:7b") != full_tag("qwen2.5:3b")
