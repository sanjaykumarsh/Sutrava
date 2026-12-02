"""Change 0022: document summary pages, checked wiki pages (held back when clearly unsupported) and wiki lint.
The LLM and the NLI model are replaced by fakes; everything runs in a throwaway knowledge base."""
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db, graph, guard, llm, wikilint
from app.console.common import _create_kb
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
TENANT = "00000000-0000-0000-0000-000000000001"
SENTENCES = ["The festival committee meets on the first Monday of every month in the main hall.",
             "The committee approved a budget of five thousand dollars for the spring festival.",
             "Volunteers must register with the office at least two weeks before the festival day."]


def _fake_llm(text):
    return lambda chain, system, messages, **kw: {"text": text, "model": "fake:model", "usage": {}}


def _fake_nli(entail=0.9, contradict=0.02):
    return lambda pairs, timeout=20: [{"entailment": entail, "neutral": 0.05, "contradiction": contradict}
                                      for _ in pairs]


@pytest.fixture(scope="module")
def kb():
    with db.tx() as conn:
        kb_id = str(_create_kb(conn, TENANT, f"wq-{SUFFIX}", f"Wiki quality {SUFFIX}", "", None, None))
        src = conn.execute("SELECT id FROM rag.sources WHERE knowledge_base_id = %s AND kind = 'upload' LIMIT 1",
                           (kb_id,)).fetchone()["id"]
        docs = []
        for name in ("minutes-a", "minutes-b"):
            d = conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title,
                                                           acl, classification, status)
                                VALUES (%s, %s, %s, %s, %s, '{public}', 'internal', 'active') RETURNING id::text""",
                             (TENANT, kb_id, src, f"wq-{SUFFIX}/{name}.md", f"{name} {SUFFIX}")).fetchone()["id"]
            for i, s in enumerate(SENTENCES):
                conn.execute("""INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content, acl,
                                                        guard)
                                VALUES (%s, %s, %s, %s, %s, '{public}', '{"injection": 0.01}')""",
                             (TENANT, kb_id, d, i, s))
            docs.append(d)
        wiki_src = conn.execute("""SELECT id::text, default_acl FROM rag.sources WHERE knowledge_base_id = %s
                                   AND kind = 'wiki'""", (kb_id,)).fetchone()
    try:
        yield {"kb": kb_id, "docs": docs, "source": wiki_src}
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.wiki_pages WHERE knowledge_base_id = %s", (kb_id,))
            conn.execute("DELETE FROM rag.ingestion_jobs WHERE document_id IN (SELECT id FROM rag.documents "
                         "WHERE knowledge_base_id = %s)", (kb_id,))
            conn.execute("DELETE FROM rag.documents WHERE knowledge_base_id = %s", (kb_id,))
            conn.execute("DELETE FROM rag.knowledge_bases WHERE id = %s", (kb_id,))


def _summary(kb_id, doc_id):
    return db.one("SELECT * FROM rag.wiki_pages WHERE summary_of = %s", (doc_id,))


def test_each_document_gets_a_checked_summary_page(kb, monkeypatch):
    monkeypatch.setattr(llm, "complete", _fake_llm(
        "The committee meets on the first Monday of every month [1]. It approved a festival budget [2]. "
        "Volunteers register two weeks ahead [3]."))
    monkeypatch.setattr(guard, "nli_scores", _fake_nli(entail=0.92))
    stats = graph.compile_summaries(db.tx, TENANT, kb["kb"], kb["source"], {}, {"confidential", "restricted"}, False)
    assert stats.get("summary_built") == 2
    page = _summary(kb["kb"], kb["docs"][0])
    assert page["page_type"] == "summary" and page["status"] == "published" and page["support_score"] == 1.0
    assert page["title"] == f"Summary: minutes-a {SUFFIX}" and page["document_id"]          # searchable as a document
    assert db.one("SELECT acl FROM rag.documents WHERE id = %s", (page["document_id"],))["acl"] == ["public"]
    again = graph.compile_summaries(db.tx, TENANT, kb["kb"], kb["source"], {}, set(), False)
    assert again.get("summary_unchanged") == 2                                               # nothing changed


def test_a_clearly_unsupported_page_is_held_back_and_can_be_published(kb, monkeypatch):
    monkeypatch.setattr(llm, "complete", _fake_llm(
        "The committee was founded in 1920 by the mayor [1]. It owns three buildings downtown [2]. "
        "Its chair is elected for ten years [3]."))
    monkeypatch.setattr(guard, "nli_scores", _fake_nli(entail=0.05))
    stats = graph.compile_summaries(db.tx, TENANT, kb["kb"], kb["source"], {}, set(), True)  # force a rebuild
    assert stats.get("summary_held") == 2
    page = _summary(kb["kb"], kb["docs"][1])
    assert page["status"] == "stale" and page["support_score"] == 0.0     # readers keep the checked version
    kinds = [r["kind"] for r in db.all_rows("SELECT kind FROM rag.wiki_lint_findings WHERE page_id = %s AND status = 'open'",
                                             (page["id"],))]
    assert kinds.count("unsupported") == 3 and "held" in kinds
    held = db.one("SELECT id::text FROM rag.wiki_lint_findings WHERE page_id = %s AND kind = 'held' AND status = 'open'",
                  (page["id"],))["id"]
    with TestClient(app) as c:
        c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        review = c.get(f"/kbs/{kb['kb']}/graph").text
        assert "Wiki review" in review and "held back" in review and "Publish anyway" in review
        r = c.post(f"/wiki/findings/{held}/publish", follow_redirects=False)
        assert "Published" in r.headers["location"].replace("+", " ")
    page = _summary(kb["kb"], kb["docs"][1])
    assert page["status"] == "published" and "founded in 1920" in page["content_md"] and page["reviewed_by"]


def test_a_badly_supported_page_with_few_sentences_is_not_held(kb):
    check = {"support": 0.0, "checked": 2, "sentences": []}
    assert not graph.held_back(check, {}) and graph.held_back({**check, "checked": 3}, {})
    assert not graph.held_back({**check, "checked": 3}, {"hold_unsupported": False})


def test_lint_finds_stale_pages_and_contradictions_and_respects_ignored(kb, monkeypatch):
    with db.tx() as conn:                                   # an entity page built from both documents
        page_id = conn.execute("""INSERT INTO rag.wiki_pages (tenant_id, knowledge_base_id, slug, title, page_type,
                                                              content_md, status)
                                  VALUES (%s, %s, %s, 'Festival committee', 'entity', 'x', 'published') RETURNING id::text""",
                               (TENANT, kb["kb"], f"festival-committee-{SUFFIX}")).fetchone()["id"]
        conn.execute("""INSERT INTO rag.wiki_page_sources (page_id, chunk_id, tenant_id)
                        SELECT %s, c.id, %s FROM rag.chunks c WHERE c.knowledge_base_id = %s AND c.chunk_index = 1""",
                     (page_id, TENANT, kb["kb"]))
    monkeypatch.setattr(guard, "nli_scores", _fake_nli(entail=0.01, contradict=0.97))
    out = wikilint.lint_kb(db.tx, TENANT, kb["kb"])
    assert out["contradiction"] == 1 and out["orphan"] >= 1
    f = db.one("SELECT * FROM rag.wiki_lint_findings WHERE page_id = %s AND kind = 'contradiction'", (page_id,))
    assert f["details"]["score"] == 0.97 and set([f["details"]["document_a"], f["details"]["document_b"]]) == set(kb["docs"])
    assert "sentence" not in f["details"]                    # documents and passages only, no text
    db.one("UPDATE rag.wiki_lint_findings SET status = 'ignored' WHERE id = %s RETURNING id", (f["id"],))
    assert wikilint.lint_kb(db.tx, TENANT, kb["kb"])["contradiction"] == 0          # not raised again
    with db.tx() as conn:                                    # one of its passages is replaced
        conn.execute("UPDATE rag.chunks SET is_active = false WHERE knowledge_base_id = %s AND chunk_index = 1 "
                     "AND document_id = %s", (kb["kb"], kb["docs"][0]))
    assert wikilint.lint_kb(db.tx, TENANT, kb["kb"], check_contradictions=False)["stale_source"] >= 1


def test_uncited_sentences_get_citations_from_the_passage_that_supports_them(monkeypatch):
    passages = [{"content": "The office opens at nine every weekday morning for visitors."},
                {"content": "The festival committee approved a budget of five thousand dollars."}]

    def nli(pairs, timeout=20):              # supported only by the passage about the budget
        return [{"entailment": 0.9 if "budget" in p["premise"] and "budget" in p["hypothesis"] else 0.05} for p in pairs]
    monkeypatch.setattr(guard, "nli_scores", nli)
    body = "The committee approved a festival budget of five thousand dollars.\nThe hall has a red roof and big doors."
    out = graph.cite_by_nli(body, passages)
    assert "five thousand dollars [2]." in out and "big doors." in out and "[1]" not in out


def test_lint_checks_pages_built_before_checking_existed(kb, monkeypatch):
    body = "# Old page\n\n" + " ".join(f"{s} [1]" for s in SENTENCES) + "\n\n## Sources\n"
    with db.tx() as conn:                                   # a page compiled before change 0022: no support score
        page_id = conn.execute("""INSERT INTO rag.wiki_pages (tenant_id, knowledge_base_id, slug, title, page_type,
                                                              content_md, status)
                                  VALUES (%s, %s, %s, 'Old page', 'entity', %s, 'published') RETURNING id::text""",
                               (TENANT, kb["kb"], f"old-page-{SUFFIX}", body)).fetchone()["id"]
        conn.execute("""INSERT INTO rag.wiki_page_sources (page_id, chunk_id, tenant_id)
                        SELECT %s, c.id, %s FROM rag.chunks c WHERE c.document_id = %s""",
                     (page_id, TENANT, kb["docs"][0]))
    monkeypatch.setattr(guard, "nli_scores", _fake_nli(entail=0.95))
    assert wikilint.check_unchecked(db.tx, TENANT, kb["kb"], limit=50) >= 1
    page = db.one("SELECT status, support_score FROM rag.wiki_pages WHERE id = %s", (page_id,))
    assert page["status"] == "published" and page["support_score"] > 0.9          # checked, not held back


def test_a_held_page_without_stored_text_says_so_instead_of_failing(kb):
    with db.tx() as conn:
        page_id = conn.execute("""INSERT INTO rag.wiki_pages (tenant_id, knowledge_base_id, slug, title, page_type,
                                                              content_md, status)
                                  VALUES (%s, %s, %s, 'Empty held', 'entity', 'x', 'draft') RETURNING id::text""",
                               (TENANT, kb["kb"], f"empty-held-{SUFFIX}")).fetchone()["id"]
        fid = conn.execute("""INSERT INTO rag.wiki_lint_findings (tenant_id, page_id, kind, details, signature)
                              VALUES (%s, %s, 'held', '{}', %s) RETURNING id::text""",
                           (TENANT, page_id, f"eh-{SUFFIX}")).fetchone()["id"]
    with pytest.raises(LookupError, match="no stored text"):
        graph.publish_held(db.tx, TENANT, fid, "test")


def test_summary_pages_stay_out_of_answers_unless_the_knowledge_base_opts_in(kb, monkeypatch):
    from app import search
    page_doc, real_doc = kb["docs"][0], kb["docs"][1]            # pretend minutes-a is minutes-b's summary page
    with db.tx() as conn:
        conn.execute("DELETE FROM rag.wiki_pages WHERE summary_of = %s", (real_doc,))
        conn.execute("""INSERT INTO rag.wiki_pages (tenant_id, knowledge_base_id, document_id, slug, title, page_type,
                                                    summary_of, content_md, status)
                        VALUES (%s, %s, %s, %s, 'Summary: minutes-b', 'summary', %s, 'x', 'published')""",
                     (TENANT, kb["kb"], page_doc, f"summary-pretend-{SUFFIX}", real_doc))
    rows = [{"chunk_id": str(uuid.uuid4()), "document_id": d, "content": f"{s} ({d[:4]})", "score": 1.0 - i / 10,
             "title": d, "external_id": d, "section_path": [], "level": 0, "parent_id": None}
            for i, (d, s) in enumerate([(page_doc, SENTENCES[0]), (real_doc, SENTENCES[1])])]
    monkeypatch.setattr(search, "_hybrid", lambda *a, **k: [dict(r) for r in rows])
    monkeypatch.setattr(search.embeddings, "embed_query_with_fallback", lambda p, f, q: (p, [0.0], "test"))
    monkeypatch.setattr(search, "graph_candidates", lambda *a, **k: ([], []))
    monkeypatch.setattr(search, "graph_hop_candidates", lambda *a, **k: ([], []))
    monkeypatch.setattr(search, "_question_entities", lambda *a, **k: [])
    monkeypatch.setattr(search, "rerank", lambda q, r, **k: r)
    monkeypatch.setattr(search, "expand_parents", lambda r: r)
    found = lambda: [str(r["document_id"]) for r in search.search(kb["kb"], "festival committee")["results"]]
    assert found() == [real_doc]
    db.one("""UPDATE rag.knowledge_bases SET config = jsonb_set(coalesce(config, '{}'), '{wiki}',
              coalesce(config->'wiki', '{}') || '{"summaries_in_answers": true}') WHERE id = %s RETURNING 1""", (kb["kb"],))
    assert found() == [page_doc, real_doc]
