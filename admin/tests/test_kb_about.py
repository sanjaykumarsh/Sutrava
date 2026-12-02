"""Change 0025: a knowledge base's About text goes into every passage's keyword index and reranker input (vectors only when turned on).

The database test runs inside a transaction that is rolled back, so the worker never sees its embed jobs and the
test knowledge base's vectors are left alone.
"""
import uuid

import pytest

from app import db, embeddings, guard, search
from app.console import knowledge_bases

KB_ID = "00000000-0000-0000-0000-0000000000b1"
TENANT = "00000000-0000-0000-0000-000000000001"
SUFFIX = uuid.uuid4().hex[:6]
ABOUT = f"These documents belong to Quillfeather {SUFFIX} Society Inc., also called the Corporation."


class Rollback(Exception):
    pass


def test_about_text_is_trimmed_and_capped():
    assert embeddings.kb_about(None) is None
    assert embeddings.kb_about({"about": "   "}) is None
    assert embeddings.kb_about({"about": " x "}) == "x"
    assert len(embeddings.kb_about({"about": "a" * 900})) == embeddings.ABOUT_MAX


def test_the_vector_input_starts_with_the_about_text():
    c = {"content": "The Board shall have nine directors.", "context_prefix": "Bylaws > Article V",
         "kb_context": "About: Example Society Inc."}
    assert embeddings.passage_text(c) == "About: Example Society Inc.\nBylaws > Article V\n\nThe Board shall have nine directors."
    assert embeddings.passage_text({**c, "kb_context": None}) == "Bylaws > Article V\n\nThe Board shall have nine directors."
    assert embeddings.passage_text({"content": "x"}) == "x"


def test_the_reranker_reads_the_about_text_above_every_passage(monkeypatch):
    seen = []
    monkeypatch.setattr(guard, "rerank_scores", lambda q, texts, prefixes=None, **kw:
                        seen.extend(f"{p}\n{t}" for p, t in zip(prefixes, texts)) or [0.5] * len(texts))
    results = [{"chunk_id": f"c{i}", "content": f"p{i}", "title": "Bylaws", "parent_id": None} for i in range(3)]
    search.rerank("q", results, about="About: Example Society Inc.")
    assert seen and all(t.startswith("About: Example Society Inc.\nBylaws\n") for t in seen)
    seen.clear()
    search.rerank("q", results)
    assert all(t.startswith("Bylaws\n") for t in seen)


def test_changing_the_about_text_reindexes_without_rechunking():
    with pytest.raises(Rollback):
        with db.tx() as conn:
            source = conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name)
                                     VALUES (%s, %s, 'upload', %s) RETURNING id""",
                                  (TENANT, KB_ID, f"about-{SUFFIX}")).fetchone()["id"]
            docs, chunks = {}, {}
            for cls in ("internal", "confidential"):
                docs[cls] = conn.execute(
                    """INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title, status,
                                                  acl, classification)
                       VALUES (%s, %s, %s, %s, %s, 'active', '{public}', %s) RETURNING id""",
                    (TENANT, KB_ID, source, f"about-{cls}-{SUFFIX}.md", f"Bylaws {cls}", cls)).fetchone()["id"]
                chunks[cls] = conn.execute(
                    """INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content, acl,
                                               classification)
                       VALUES (%s, %s, %s, 0, 'The Board shall have nine directors.', '{public}', %s) RETURNING id""",
                    (TENANT, KB_ID, docs[cls], cls)).fetchone()["id"]
            local = conn.execute("SELECT fallback_embedding_model_id AS m FROM rag.knowledge_bases WHERE id = %s",
                                 (KB_ID,)).fetchone()["m"]
            dims = conn.execute("SELECT dimensions FROM rag.embedding_models WHERE id = %s", (local,)).fetchone()["dimensions"]
            conn.execute("""INSERT INTO rag.chunk_embeddings (chunk_id, model_id, tenant_id, embedding)
                            VALUES (%s, %s, %s, %s::vector)""",
                         (chunks["internal"], local, TENANT, "[" + ",".join(["0.1"] * dims) + "]"))

            queued = knowledge_bases.apply_about(conn, TENANT, KB_ID, {"about": ABOUT})

            assert queued >= 3
            rows = conn.execute("""SELECT kb_context, tsv @@ plainto_tsquery('english', %s) AS found
                                   FROM rag.chunks WHERE id = ANY(%s)""",
                                (f"Quillfeather {SUFFIX}", list(chunks.values()))).fetchall()
            assert all(r["kb_context"] == ABOUT and r["found"] for r in rows)
            assert not conn.execute("SELECT 1 FROM rag.chunk_embeddings WHERE chunk_id = %s",
                                    (chunks["internal"],)).fetchone()
            jobs = conn.execute("""SELECT d.classification, (j.payload->>'model_id')::int AS model
                                   FROM rag.ingestion_jobs j JOIN rag.documents d ON d.id = j.document_id
                                   WHERE j.document_id = ANY(%s) AND j.job_type = 'embed'""",
                                (list(docs.values()),)).fetchall()
            local_ids = {m["id"] for m in conn.execute("SELECT * FROM rag.embedding_models").fetchall()
                         if embeddings.is_local(m)}
            assert {(j["classification"], j["model"] in local_ids) for j in jobs} == {
                ("internal", True), ("internal", False), ("confidential", True)}
            assert not conn.execute("SELECT 1 FROM rag.ingestion_jobs WHERE document_id = ANY(%s) AND job_type = 'chunk'",
                                    (list(docs.values()),)).fetchone()
            # clearing it removes the text from the passages again
            knowledge_bases.apply_about(conn, TENANT, KB_ID, {})
            assert conn.execute("SELECT kb_context FROM rag.chunks WHERE id = %s",
                                (chunks["internal"],)).fetchone()["kb_context"] is None
            raise Rollback


def test_the_reranker_reads_glossary_synonyms_and_the_configured_pool(monkeypatch):
    seen = {}

    def fake_rerank(query, results, top=15, **kw):
        seen.update(query=query, top=top, about=kw.get("about"))
        return results
    monkeypatch.setattr(search, "rerank", fake_rerank)
    monkeypatch.setattr(search.guard, "rerank_on_gpu", lambda: False)
    monkeypatch.setattr(search, "expand_keywords", lambda kb, q: (q + ' or "board of directors"', ["board of directors"]))
    kb = {"id": KB_ID, "embedding_model_id": 1, "fallback_embedding_model_id": None,
          "config": {"about": "Example Society Inc.", "retrieval": {"rerank_candidates": 99}}}
    real_one = db.one
    monkeypatch.setattr(db, "one", lambda sql, *a: kb if "FROM rag.knowledge_bases" in sql else real_one(sql, *a))
    monkeypatch.setattr(search, "_hybrid", lambda *a, **k: [{"chunk_id": "c1", "document_id": "d1", "content": "x",
                                                             "parent_id": None, "score": 1.0}])
    monkeypatch.setattr(search, "_question_entities", lambda *a, **k: [])
    monkeypatch.setattr(search, "graph_candidates", lambda *a, **k: ([], []))
    monkeypatch.setattr(search, "graph_hop_candidates", lambda *a, **k: ([], []))
    monkeypatch.setattr(search, "coverage", lambda kb_id: {"total": 0, "by_model": {}})
    monkeypatch.setattr(search, "_summary_of", lambda ids: {})
    monkeypatch.setattr(embeddings, "embed_query_with_fallback", lambda p, f, q: (p, [0.0], None))
    search.search(KB_ID, "How many BODs does Example Society have?")
    assert seen == {"query": "How many BODs does Example Society have? (board of directors)", "top": search.RERANK_MAX,
                    "about": "Example Society Inc."}


def test_the_about_text_can_be_left_out_of_vectors():
    c = {"content": "Nine directors.", "context_prefix": "Bylaws", "kb_context": "Example Society Inc."}
    assert embeddings.passage_text(c, with_about=False) == "Bylaws\n\nNine directors."


def test_the_about_text_stays_out_of_vectors_unless_turned_on():
    assert embeddings.about_in_vectors(None) is False
    assert embeddings.about_in_vectors({"retrieval": {}}) is False
    assert embeddings.about_in_vectors({"retrieval": {"about_in_vectors": True}}) is True


def test_an_about_text_outside_the_vectors_changes_only_the_keyword_index():
    with pytest.raises(Rollback):
        with db.tx() as conn:
            chunk = conn.execute("""SELECT c.id FROM rag.chunks c JOIN rag.chunk_embeddings e ON e.chunk_id = c.id
                                    WHERE c.knowledge_base_id = %s LIMIT 1""", (KB_ID,)).fetchone()
            jobs_before = conn.execute("SELECT count(*) AS n FROM rag.ingestion_jobs").fetchone()["n"]
            assert knowledge_bases.apply_about(conn, TENANT, KB_ID, {"about": ABOUT}, reembed=False) == 0
            if chunk:
                assert conn.execute("SELECT 1 FROM rag.chunk_embeddings WHERE chunk_id = %s", (chunk["id"],)).fetchone()
                assert conn.execute("SELECT kb_context FROM rag.chunks WHERE id = %s",
                                    (chunk["id"],)).fetchone()["kb_context"] == ABOUT
            assert conn.execute("SELECT count(*) AS n FROM rag.ingestion_jobs").fetchone()["n"] == jobs_before
            raise Rollback


def test_the_reranker_reads_the_about_text_only_when_the_question_names_the_organisation():
    about = "Example Society Inc. dba Lantern Hall, Springfield (also called the Corporation or the Hall)."
    assert search.names_from_about(about, "how many directors does example society have")
    assert search.names_from_about(about, "Who runs Lantern Hall?")
    assert search.names_from_about(about, "events in springfield")
    # a question asking FOR the name uses only aliases and generic words: every passage would look like the answer
    assert not search.names_from_about(about, "What is the legal name of the hall organisation?")
    assert not search.names_from_about(about, "Can the Corporation borrow money?")
    assert not search.names_from_about(about, "What is the total number of directors?")
    assert not search.names_from_about(None, "Example Society")


@pytest.mark.parametrize("on_gpu, configured, expected", [(False, 20, 20), (True, 20, 50), (True, 99, 50), (False, 99, 50)])
def test_the_reranker_reads_more_candidates_on_the_gpu(monkeypatch, on_gpu, configured, expected):
    """Change 0046: on the GPU the reranker reads at least RERANK_CANDIDATES_GPU (50), never above RERANK_MAX;
    on the CPU the knowledge base's own setting stands."""
    from app import guard
    seen = {}
    monkeypatch.setattr(search, "rerank", lambda q, results, top=15, **kw: seen.update(top=top) or results)
    monkeypatch.setattr(guard, "rerank_on_gpu", lambda: on_gpu)
    kb = {"id": KB_ID, "embedding_model_id": 1, "fallback_embedding_model_id": None,
          "config": {"retrieval": {"rerank_candidates": configured}}}
    real_one = db.one
    monkeypatch.setattr(db, "one", lambda sql, *a: kb if "FROM rag.knowledge_bases" in sql else real_one(sql, *a))
    monkeypatch.setattr(search, "expand_keywords", lambda kb, q: (q, []))
    monkeypatch.setattr(search, "_hybrid", lambda *a, **k: [{"chunk_id": "c1", "document_id": "d1", "content": "x",
                                                             "parent_id": None, "score": 1.0}])
    for name in ("_question_entities",):
        monkeypatch.setattr(search, name, lambda *a, **k: [])
    monkeypatch.setattr(search, "graph_candidates", lambda *a, **k: ([], []))
    monkeypatch.setattr(search, "graph_hop_candidates", lambda *a, **k: ([], []))
    monkeypatch.setattr(search, "coverage", lambda kb_id: {"total": 0, "by_model": {}})
    monkeypatch.setattr(search, "_summary_of", lambda ids: {})
    monkeypatch.setattr(embeddings, "embed_query_with_fallback", lambda p, f, q: (p, [0.0], None))
    search.search(KB_ID, "Who keeps the register?")
    assert seen["top"] == expected
