"""Result diversification (pure function, no services needed)."""
from app.search import diversify

LETTER = "Dear manager, please update the authorised signatories on the community trust account from April."


def r(doc, content, name=None):
    return {"document_id": doc, "content": content, "external_id": name or f"{doc}.docx", "score": 0}


def test_at_most_two_results_per_document():
    topics = ["opening the centre each morning", "managing the volunteer roster", "booking speakers for events",
              "reporting expenses to governors", "maintaining the donation register"]
    results = [r("a", f"The coordinator is responsible for {t}.") for t in topics] + \
              [r("b", "membership costs fifty dollars per year")]
    kept = diversify(results, k=4)
    assert [x["document_id"] for x in kept] == ["a", "a", "b"]


def test_copies_are_folded_into_one_result():
    results = [r("docx", LETTER, "bank_mandate.docx"),
               r("pdf", LETTER + " Regards.", "bank_mandate.pdf"),
               r("other", "Parking closes at ten in the evening behind the hall.")]
    kept = diversify(results, k=3)
    assert [x["document_id"] for x in kept] == ["docx", "other"]
    assert kept[0]["also_in"] == ["bank_mandate.pdf"]


def test_a_document_and_its_copy_share_the_per_document_limit():
    results = [r("v1", "Coordinator duties: open the centre at six and lock up after the evening class."),
               r("v2", "Coordinator duties: open the centre at six and lock up after the evening class!"),   # copy
               r("v2", "Coordinator must keep the volunteer roster and the donation register updated."),
               r("v1", "Coordinator reports monthly to the board of governors on events and expenses."),
               r("v2", "Coordinator arranges caterers for weddings and other events on request.")]
    kept = diversify(results, k=5)
    assert len(kept) == 2   # v2 counts as v1's copy, so the pair shares the limit of two


def test_local_only_chunks_are_not_penalised_in_fusion():
    from app.search import _fuse
    gemini = [{"chunk_id": f"g{i}", "content": ""} for i in range(1, 6)]
    local = [{"chunk_id": "g1", "content": ""}, {"chunk_id": "secret", "content": ""},
             {"chunk_id": "g2", "content": ""}]
    unfair = [x["chunk_id"] for x in _fuse(gemini, local, k=3)]
    fair = [x["chunk_id"] for x in _fuse(gemini, local, k=3, fallback_only={"secret"})]
    assert "secret" not in unfair[:2]          # one vote only: pushed down by documents in both lists
    assert fair[:2] == ["g1", "secret"]        # counted as if it ranked the same in both


def test_different_text_is_not_folded():
    results = [r("a", "Annual leave is twenty five days."), r("b", "Sick leave needs a note after three days.")]
    assert [x["also_in"] for x in diversify(results, k=5)] == [[], []]


# --------------------------------------------------------------------------- reranking

def _cand(i, content, title="t"):
    return {"chunk_id": f"c{i}", "document_id": f"d{i}", "content": content, "title": title, "score": 1 / (60 + i)}


def test_rerank_reorders_the_top_candidates_and_keeps_the_rest(monkeypatch):
    from app import guard, search as s
    seen = {}

    def fake(query, passages, timeout=60, prefixes=None):
        seen["n"] = len(passages)
        return [0.1, 0.9, 0.5][:len(passages)]
    monkeypatch.setattr(guard, "rerank_scores", fake)
    results = [_cand(1, "kitchen"), _cand(2, "seven governors"), _cand(3, "board"), _cand(4, "tail")]
    out = s.rerank("How many governors?", results, top=3)
    assert [r["chunk_id"] for r in out] == ["c2", "c3", "c1", "c4"] and seen["n"] == 3
    assert out[0]["rerank_score"] == 0.9 and out[0]["fusion_rank"] == 2 and "rerank_score" not in out[3]


def test_search_keeps_fusion_order_when_the_reranker_is_down(monkeypatch):
    import pytest
    from app import guard, search as s

    def down(*a, **k):
        raise guard.GuardUnavailable("loading")
    monkeypatch.setattr(guard, "rerank_scores", down)
    with pytest.raises(guard.GuardUnavailable):
        s.rerank("q", [_cand(1, "x")])

def test_rerank_input_includes_the_section_path(monkeypatch):
    from app import guard, search as s
    seen = {}
    monkeypatch.setattr(guard, "rerank_scores", lambda q, passages, timeout=60, prefixes=None:
                        seen.setdefault("p", prefixes) and [0.5])
    s.rerank("q", [{**_cand(1, "Asha, Treasurer"), "title": "Governer List", "section_path": ["Sheet: Governors", "rows 1-25"]}])
    assert seen["p"][0] == "Governer List > Sheet: Governors > rows 1-25"     # a heading the guard keeps per window

def test_matched_children_are_widened_to_their_parent_section(monkeypatch):
    from app import search as s
    monkeypatch.setattr(s.db, "all_rows", lambda sql, params=None: [
        {"id": "p1", "content": "Whole section about the kitchen rota and volunteers.", "section_path": ["Kitchen"], "page_start": 4}])
    results = [{**_cand(1, "kitchen rota"), "parent_id": "p1"}, {**_cand(2, "volunteers"), "parent_id": "p1"},
               _cand(3, "unrelated, no parent")]
    out = s.expand_parents(results)
    assert [r["chunk_id"] for r in out] == ["c1", "c3"]                  # sibling folded into the section
    assert out[0]["content"].startswith("Whole section") and out[0]["matched_child"] == "kitchen rota"
    assert out[0]["section_path"] == ["Kitchen"] and out[0]["page_start"] == 4 and out[0]["expanded_to_parent"]
    assert s.expand_parents([_cand(9, "x")]) == [_cand(9, "x")]           # nothing to do without parents

def test_siblings_fold_before_diversify_so_another_section_fits(monkeypatch):
    """Two children of one section plus a second section of the same document: all three sections' worth of
    slots aren't wasted on the siblings (diversify allows 2 per document)."""
    from app import search as s
    monkeypatch.setattr(s.db, "all_rows", lambda sql, params=None: [
        {"id": "p1", "content": "Section one about the kitchen rota.", "section_path": [], "page_start": None},
        {"id": "p2", "content": "Section two about parking for visitors.", "section_path": [], "page_start": None}])
    cands = [{**_cand(1, "kitchen rota a"), "document_id": "d", "parent_id": "p1"},
             {**_cand(2, "kitchen rota b"), "document_id": "d", "parent_id": "p1"},
             {**_cand(3, "parking"), "document_id": "d", "parent_id": "p2"}]
    out = s.diversify(s.expand_parents(cands), k=2)
    assert [r["content"][:11] for r in out] == ["Section one", "Section two"]

def test_rerank_budget_takes_one_passage_per_section(monkeypatch):
    from app import guard, search as s
    seen = {}
    monkeypatch.setattr(guard, "rerank_scores", lambda q, passages, timeout=60, prefixes=None:
                        seen.setdefault("n", len(passages)) and [0.5] * len(passages))
    cands = [{**_cand(1, "a"), "parent_id": "p1"}, {**_cand(2, "b"), "parent_id": "p1"},
             {**_cand(3, "c"), "parent_id": "p2"}, _cand(4, "d")]
    out = s.rerank("q", cands, top=3)
    assert seen["n"] == 3 and [r["chunk_id"] for r in out] == ["c1", "c3", "c4", "c2"]   # sibling c2 not scored

def test_keyword_search_does_not_need_every_word_of_the_question():
    """'How many ... ?' matched nothing when every word was required; now passages with more of the
    question's words rank first, and one common word on its own is not a match."""
    from app import db

    class Rollback(Exception):
        pass

    kb = "00000000-0000-0000-0000-0000000000b1"
    seen = {}
    try:
        with db.tx() as conn:
            t = conn.execute("SELECT tenant_id FROM rag.knowledge_bases WHERE id = %s", (kb,)).fetchone()["tenant_id"]
            src = conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name)
                                  VALUES (%s, %s, 'upload', 'kw-test') RETURNING id""", (t, kb)).fetchone()["id"]
            ids = {}
            for name, text in (("answer", "The Board of Directors has seven Voting Governors and two officers."),
                               ("partial", "Each director on the board signs the annual report."),
                               ("one-word", "The board room is on the first floor.")):
                doc = conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id,
                                      status, acl) VALUES (%s, %s, %s, %s, 'active', '{public}') RETURNING id""",
                                   (t, kb, src, f"kw-{name}")).fetchone()["id"]
                ids[conn.execute("""INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content)
                                    VALUES (%s, %s, %s, 0, %s) RETURNING id""",
                                 (t, kb, doc, text)).fetchone()["id"]] = name
            rows = conn.execute("""SELECT chunk_id, keyword_rank FROM rag.hybrid_search(%s, NULL, %s, 50)
                                   WHERE keyword_rank IS NOT NULL ORDER BY keyword_rank""",
                                (kb, "How many Voting Governors are on the Board of Directors?")).fetchall()
            seen["order"] = [ids[r["chunk_id"]] for r in rows if r["chunk_id"] in ids]
            rows = conn.execute("SELECT chunk_id FROM rag.hybrid_search(%s, NULL, %s, 50)",
                                (kb, "board -directors")).fetchall()     # a negated word keeps the strict query
            seen["negated"] = sorted(ids[r["chunk_id"]] for r in rows if r["chunk_id"] in ids)
            raise Rollback()
    except Rollback:
        pass
    assert seen["order"] == ["answer", "partial"]       # 'one-word' only shares 'board'
    assert seen["negated"] == ["one-word"]


def test_question_lead_words_do_not_count_as_keyword_terms():
    """'How many governors are there?': 'many' isn't an English stopword, so a passage needed it too."""
    from app import db

    class Rollback(Exception):
        pass

    kb = "00000000-0000-0000-0000-0000000000b1"
    seen = {}
    try:
        with db.tx() as conn:
            t = conn.execute("SELECT tenant_id FROM rag.knowledge_bases WHERE id = %s", (kb,)).fetchone()["tenant_id"]
            src = conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name)
                                  VALUES (%s, %s, 'upload', 'kw-test') RETURNING id""", (t, kb)).fetchone()["id"]
            ids = {}
            for name, text in (("answer", "There are seven governors on the council."),
                               ("only-many", "Many volunteers helped with the festival.")):
                doc = conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id,
                                      status, acl) VALUES (%s, %s, %s, %s, 'active', '{public}') RETURNING id""",
                                   (t, kb, src, f"kw-{name}")).fetchone()["id"]
                ids[conn.execute("""INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content)
                                    VALUES (%s, %s, %s, 0, %s) RETURNING id""",
                                 (t, kb, doc, text)).fetchone()["id"]] = name
            for q in ("How many governors are there?", "Please list the governors",
                      'How many governors are there? or "governer" or "board of governors"'):   # glossary synonyms
                rows = conn.execute("""SELECT chunk_id FROM rag.hybrid_search(%s, NULL, %s, 50)
                                       WHERE keyword_rank IS NOT NULL""", (kb, q)).fetchall()
                seen[q] = sorted(ids[r["chunk_id"]] for r in rows if r["chunk_id"] in ids)
            raise Rollback()
    except Rollback:
        pass
    assert len(seen) == 3 and all(v == ["answer"] for v in seen.values()), seen


def test_a_summary_page_shares_its_documents_limit_and_only_one_summary_is_kept():
    results = [r("sum-a", "Summary: the coordinator opens the hall, keeps the roster and reports to the board."),
               r("sum-b", "Summary: membership fees, parking hours and the annual general meeting."),
               r("a", "The coordinator opens the hall at six every morning."),
               r("a", "The coordinator keeps the volunteer roster up to date."),
               r("b", "Membership costs fifty dollars per year.")]
    kept = diversify(results, k=5, summary_of={"sum-a": "a", "sum-b": "b"})
    assert [x["document_id"] for x in kept] == ["sum-a", "a", "b"]   # sum-a takes one of a's two slots; sum-b dropped


def test_only_one_wiki_page_is_kept_so_the_documents_get_the_citations():
    """Change 0044: entity and topic pages are compiled from documents; only MAX_WIKI_PAGES of them stay."""
    results = [r("wiki-guild", "Lantern Guild: seven wardens, chosen each spring, meets weekly."),
               r("wiki-steward", "Guild Steward: keeps the lamp oil and the guild ledger."),
               r("rules", "Rule 4. The Guild shall have seven wardens chosen each spring."),
               r("minutes", "The guild met in May and bought new wicks.")]
    kept = diversify(results, k=5, wiki_pages={"wiki-guild", "wiki-steward"})
    assert [x["document_id"] for x in kept] == ["wiki-guild", "rules", "minutes"]
    assert [x["document_id"] for x in diversify(results, k=5, wiki_pages={"wiki-guild", "wiki-steward"},
                                                  max_wiki_pages=0)] == ["rules", "minutes"]
