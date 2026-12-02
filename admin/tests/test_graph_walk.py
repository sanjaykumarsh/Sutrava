"""Change 0023: entities matched by meaning, two hops through the graph, graph passages always reranked.

A small graph is written straight into the test knowledge base (no LLM), so the walk is exact:

    Lantern Night <-ORGANIZES- Lights Guild <-MEMBER_OF- Mira Okafor          (public passages)
                                Lights Guild -PART_OF-> Harbour Trust          (a passage only group:wg-secret reads)
"""
import os
import uuid

import pytest

from app import db, embeddings, graph, guard, search

KB_ID = "00000000-0000-0000-0000-0000000000b1"
TENANT = "00000000-0000-0000-0000-000000000001"
SUFFIX = uuid.uuid4().hex[:6]
READER = f"user:walker-{SUFFIX}"


def _vec(i: int, dims: int) -> str:
    v = [0.0] * dims
    v[i] = 1.0
    return "[" + ",".join(str(x) for x in v) + "]"


@pytest.fixture(scope="module")
def g():
    ids = {}
    with db.tx() as conn:
        types = {r["name"]: r["id"] for r in conn.execute(
            "SELECT name, id FROM rag.entity_types WHERE tenant_id = %s", (TENANT,)).fetchall()}
        rtypes = {r["name"]: r["id"] for r in conn.execute(
            "SELECT name, id FROM rag.relation_types WHERE tenant_id = %s", (TENANT,)).fetchall()}
        source = conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name)
                                 VALUES (%s, %s, 'upload', %s) RETURNING id""", (TENANT, KB_ID, f"walk-{SUFFIX}")).fetchone()["id"]
        ids["source"] = source

        def doc(name, acl, texts):
            d = conn.execute("""INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title, status, acl)
                                VALUES (%s, %s, %s, %s, %s, 'active', %s) RETURNING id""",
                             (TENANT, KB_ID, source, f"{name}-{SUFFIX}.md", name, acl)).fetchone()["id"]
            return [conn.execute("""INSERT INTO rag.chunks (tenant_id, knowledge_base_id, document_id, chunk_index, content, acl)
                                    VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                                 (TENANT, KB_ID, d, i, t, acl)).fetchone()["id"] for i, t in enumerate(texts)]

        ids["c_org"], ids["c_member"] = doc("walk-public", ["public"], [
            f"Lantern Night {SUFFIX} is organised by the Lights Guild {SUFFIX}.",
            f"Mira Okafor {SUFFIX} is a member of the Lights Guild {SUFFIX} and chairs it."])
        ids["c_secret"], = doc("walk-secret", ["group:wg-secret"], [f"The Lights Guild {SUFFIX} is part of the Harbour Trust {SUFFIX}."])

        def ent(name, type_):
            return conn.execute("""INSERT INTO rag.entities (tenant_id, knowledge_base_id, type_id, canonical_name, description)
                                   VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                                (TENANT, KB_ID, types[type_], f"{name} {SUFFIX}", f"test entity {name}")).fetchone()["id"]

        ids["lantern"], ids["guild"] = ent("Lantern Night", "Event"), ent("Lights Guild", "Committee")
        ids["mira"], ids["trust"] = ent("Mira Okafor", "Person"), ent("Harbour Trust", "Organization")
        for e, c in ((ids["lantern"], ids["c_org"]), (ids["guild"], ids["c_org"]), (ids["guild"], ids["c_member"]),
                     (ids["mira"], ids["c_member"]), (ids["guild"], ids["c_secret"]), (ids["trust"], ids["c_secret"])):
            conn.execute("INSERT INTO rag.entity_mentions (entity_id, chunk_id, tenant_id) VALUES (%s, %s, %s)", (e, c, TENANT))
        for t, s, o, c in (("ORGANIZES", ids["guild"], ids["lantern"], ids["c_org"]),
                           ("MEMBER_OF", ids["mira"], ids["guild"], ids["c_member"]),
                           ("PART_OF", ids["guild"], ids["trust"], ids["c_secret"])):
            conn.execute("""INSERT INTO rag.relations (tenant_id, knowledge_base_id, type_id, source_entity_id, target_entity_id,
                                                       evidence_chunk_id, confidence) VALUES (%s, %s, %s, %s, %s, %s, 0.9)""",
                         (TENANT, KB_ID, rtypes[t], s, o, c))
        conn.execute("SELECT rag.refresh_graph(%s)", (KB_ID,))
        ids["model"] = graph.local_model_for(conn, KB_ID)
    try:
        yield {k: (str(v) if not isinstance(v, dict) else v) for k, v in ids.items()}
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.documents WHERE source_id = %s", (ids["source"],))
            conn.execute("DELETE FROM rag.entities WHERE canonical_name LIKE %s", (f"% {SUFFIX}",))
            conn.execute("DELETE FROM rag.sources WHERE id = %s", (ids["source"],))
            conn.execute("SELECT rag.refresh_graph(%s)", (KB_ID,))


def hit(entity_id):
    return [{"entity_id": entity_id, "canonical_name": "x", "similarity": 1.0, "matched_by": "name"}]


def chunks(rows, hop=None):
    return {str(r["chunk_id"]) for r in rows if hop is None or r["hop"] == hop}


def test_two_hops_reach_the_passage_one_step_further(g):
    rows, _ = search.graph_hop_candidates(KB_ID, "Who chairs the group behind Lantern Night?", hits=hit(g["lantern"]),
                                          second_hop=6)
    assert chunks(rows, 1) == {g["c_org"]}
    assert g["c_member"] in chunks(rows, 2)


def test_one_hop_only_when_the_second_is_off(g):
    rows, _ = search.graph_hop_candidates(KB_ID, "Lantern Night", hits=hit(g["lantern"]), second_hop=0)
    assert chunks(rows) == {g["c_org"]}


def test_the_walk_skips_hub_entities(g, monkeypatch):
    monkeypatch.setattr(search, "HUB_DEGREE", 1)            # the guild has 3 relations, so it counts as a hub
    rows, _ = search.graph_hop_candidates(KB_ID, "Lantern Night", hits=hit(g["lantern"]), second_hop=6)
    assert chunks(rows, 2) == set()


def test_the_second_hop_respects_permissions(g):
    rows, _ = search.graph_hop_candidates(KB_ID, "x", hits=hit(g["lantern"]), second_hop=6)
    assert g["c_secret"] in chunks(rows, 2)                  # the console sees everything
    with db.request_context(TENANT, READER, os.environ["API_DATABASE_URL"]):
        rows, _ = search.graph_hop_candidates(KB_ID, "x", hits=hit(g["lantern"]), second_hop=6)
    assert g["c_member"] in chunks(rows, 2) and g["c_secret"] not in chunks(rows)


def _set_vector(g, entity, axis):
    with db.tx() as conn:
        conn.execute("""INSERT INTO rag.entity_embeddings (entity_id, model_id, tenant_id, text_hash, embedding)
                        VALUES (%s, %s, %s, 'test', %s::vector) ON CONFLICT (entity_id, model_id)
                        DO UPDATE SET embedding = EXCLUDED.embedding""",
                     (g[entity], g["model"]["id"], TENANT, _vec(axis, g["model"]["dimensions"])))


def test_entities_are_found_by_meaning_and_only_if_visible(g):
    if not g["model"]:
        pytest.skip("the test knowledge base has no local embedding model")
    _set_vector(g, "guild", 0)
    _set_vector(g, "trust", 1)
    dims = g["model"]["dimensions"]
    q = [0.0] * dims
    q[0] = 1.0
    found = search.entity_hits(KB_ID, "zzqx nothing named here", q, g["model"]["id"], min_meaning=0.9)
    assert [(str(h["entity_id"]), h["matched_by"]) for h in found if str(h["entity_id"]) in (g["guild"], g["trust"])] \
        == [(g["guild"], "meaning")]
    q = [0.0] * dims
    q[1] = 1.0
    assert g["trust"] in {str(h["entity_id"]) for h in search.entity_hits(KB_ID, "zzqx", q, g["model"]["id"], min_meaning=0.9)}
    with db.request_context(TENANT, READER, os.environ["API_DATABASE_URL"]):     # the trust is known only from a secret passage
        assert g["trust"] not in {str(h["entity_id"]) for h in
                                  search.entity_hits(KB_ID, "zzqx", q, g["model"]["id"], min_meaning=0.9)}


def test_name_matches_come_before_matches_by_meaning(g):
    if not g["model"]:
        pytest.skip("the test knowledge base has no local embedding model")
    _set_vector(g, "guild", 0)
    q = [0.0] * g["model"]["dimensions"]
    q[0] = 1.0
    found = [h for h in search.entity_hits(KB_ID, f"When is Lantern Night {SUFFIX}?", q, g["model"]["id"], min_meaning=0.9)
             if str(h["entity_id"]) in (g["lantern"], g["guild"])]
    assert [(str(h["entity_id"]), h["matched_by"]) for h in found] == [(g["lantern"], "name"), (g["guild"], "meaning")]


def test_entity_vectors_are_made_locally_and_only_when_the_text_changes(g, monkeypatch):
    if not g["model"]:
        pytest.skip("the test knowledge base has no local embedding model")
    seen = []

    def fake_embed(model, texts, task="document", timeout=60):
        assert embeddings.is_local(model)                     # entity names never go to a cloud model
        seen.extend(texts)
        return [[1.0] + [0.0] * (model["dimensions"] - 1) for _ in texts]

    monkeypatch.setattr(embeddings, "embed", fake_embed)
    tx = lambda: db.tx(tenant_id=TENANT)
    graph.embed_entities(tx, TENANT, KB_ID)
    assert any(f"Mira Okafor {SUFFIX} (Person)" in t for t in seen)
    seen.clear()
    assert graph.embed_entities(tx, TENANT, KB_ID)["entity_vectors"] == 0 and not seen
    db.one("UPDATE rag.entities SET description = 'changed' WHERE id = %s RETURNING 1", (g["mira"],))
    assert graph.embed_entities(tx, TENANT, KB_ID)["entity_vectors"] == 1


def test_entity_text():
    assert graph.entity_text("Board", "Committee", ["the board"], "Runs things.") == \
        "Board (Committee) Also called: the board. Runs things."


def test_graph_passages_get_reranker_slots_even_when_fusion_ranked_them_low(monkeypatch):
    calls = []
    monkeypatch.setattr(guard, "rerank_scores", lambda q, texts, **kw: calls.append(len(texts)) or [0.1] * len(texts))
    results = [{"chunk_id": f"c{i}", "content": f"p{i}", "title": "t", "parent_id": None} for i in range(20)]
    out = search.rerank("q", results, top=5, always=["c18", "c3", "c15"], slots=1)
    assert calls == [6]
    assert {r["chunk_id"] for r in out if "rerank_score" in r} == {"c0", "c1", "c2", "c3", "c4", "c18"}
    assert len(out) == 20
    calls.clear()
    search.rerank("q", results, top=5)
    assert calls == [5]
