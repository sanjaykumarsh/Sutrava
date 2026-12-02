"""Retrieval with primary/fallback embedding models.

1. Embed the query with the primary model (Gemini); on failure or timeout use the fallback (local).
2. Hybrid search (vector + keyword, RRF) in that model's index.
3. If the primary index doesn't cover every chunk yet (backfill pending, or confidential documents that
   are only embedded locally), also search the fallback index and merge, so nothing is invisible.
4. Knowledge-graph passages join at lower weight: entities the question is about (by name, or by meaning with
   local entity vectors), their mentions, and their relations one and two hops away (changes 0006, 0023).
5. Rerank: a local cross-encoder (guard service) reads the question with each of the top candidates
   and reorders them by relevance; then results are diversified down to k. Without the guard, the
   fusion order is kept.

The query API will reuse this. The admin console calls it as rag_console, which bypasses
row-level security, so console results ignore document permissions.
"""
from __future__ import annotations

import os
import re
import time

from . import db, embeddings, guard
from .utility import env_flag, vector_literal

RRF_K = 60
MAX_PER_DOCUMENT = 2         # results from one document (or its duplicates) shown at most
DUPLICATE_SIMILARITY = 0.8   # word-overlap above which two chunks count as the same text
MAX_SUMMARIES = 1            # wiki summary pages per result list (change 0022): broad, so they mustn't crowd out passages
CANDIDATE_FACTOR = 5         # fetch k * this many (at least MIN_CANDIDATES), then diversify down to k
MIN_CANDIDATES = 50          # never fewer, or small k would shrink recall, not just the result list

RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "30"))
RERANK_MAX = 50          # config.retrieval.rerank_candidates is capped here (change 0025)
# change 0046: with the reranker on the GPU (about 0.04 s a passage instead of 0.45 s) it reads at least this many
RERANK_CANDIDATES_GPU = int(os.environ.get("RERANK_CANDIDATES_GPU", "50"))
RERANK_CHARS = 4000          # of each passage; the guard reads it in windows after its title (change 0038)
RERANK_WINDOWS = env_flag("RERANK_WINDOWS")
RERANK_DEFAULT = env_flag("RERANK_ENABLED")

_WORD = re.compile(r"\w+", re.UNICODE)
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
# words that don't name an organisation by themselves (an About text's aliases and legal suffixes)
_GENERIC_NAME_WORDS = {"inc", "llc", "ltd", "corp", "corporation", "society", "organisation", "organization", "company",
                       "foundation", "association", "trust", "the", "and", "also", "called", "known", "dba"}


def names_from_about(about: str | None, query: str) -> bool:
    """Whether the question names something the About text names: a capitalised About word of 3+ letters that isn't
    generic ("Inc") or an alias ("the Corporation", "the Hall": what the documents call it, which a question asking
    for the name also uses), anywhere in the question, in any case. The reranker reads the About line only
    then (change 0025): it tells the reranker that a passage saying "the Corporation" is about the organisation
    the question names. For a question that asks FOR the name, the About line makes every passage look like the
    answer, and the passage that really states it (measured on the main eval set) falls out of the results."""
    if not about:
        return False
    words = _WORD.findall(about)
    aliases = {w.lower() for prev, w in zip(words, words[1:]) if prev.lower() == "the"}
    names = {w.lower() for w in words
             if w[:1].isupper() and len(w) > 2 and w.lower() not in _GENERIC_NAME_WORDS | aliases}
    return bool(names & {w.lower() for w in _WORD.findall(query)})


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 2}


def _similar(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def diversify(results: list[dict], k: int, max_per_document: int = MAX_PER_DOCUMENT,
              threshold: float = DUPLICATE_SIMILARITY, summary_of: dict | None = None,
              max_summaries: int = MAX_SUMMARIES, wiki_pages: set | None = None,
              max_wiki_pages: int | None = None) -> list[dict]:
    """Keep the best-ranked results while avoiding repetition.

    * A chunk whose text nearly matches one already kept (the .docx and .pdf of the same letter, two
      copies of a flyer) is folded into it: the kept result lists the other document in 'also_in'.
    * At most max_per_document results per document; a folded duplicate's document counts as the
      kept one's, so a document and its copies share that limit.
    * A wiki summary page (summary_of: its document id -> the summarised document's id) shares that document's
      limit, and at most max_summaries summary pages are kept: a summary is broad, so it mustn't push out the
      passages that answer a specific question.
    * Other wiki pages (wiki_pages: their document ids) are compiled from documents too: at most max_wiki_pages
      of them are kept (change 0044), so the documents themselves get the citations.
    """
    summary_of = summary_of or {}
    wiki_pages = {str(d) for d in (wiki_pages or ())}
    max_wiki_pages = MAX_WIKI_PAGES if max_wiki_pages is None else max_wiki_pages
    summaries = wikis = 0
    kept: list[dict] = []
    words: list[set[str]] = []
    per_doc: dict = {}
    group_of: dict = {}          # document id -> document id of the kept copy it duplicates
    for r in results:
        w = _words(r["content"])
        dup = next((i for i, kw in enumerate(words) if _similar(w, kw) >= threshold), None)
        if dup is not None:
            original = kept[dup]
            doc, orig = str(r["document_id"]), str(original["document_id"])
            if doc != orig:
                group_of.setdefault(doc, group_of.get(orig, orig))
                title = r.get("external_id") or r.get("title")
                if title and title not in original["also_in"]:
                    original["also_in"].append(title)
            continue
        doc = str(r["document_id"])
        of = summary_of.get(doc)
        group = group_of.get(doc, group_of.get(of, of) if of else doc)
        is_wiki = doc in wiki_pages and not of
        if per_doc.get(group, 0) >= max_per_document or (of and summaries >= max_summaries) \
                or (is_wiki and wikis >= max_wiki_pages):
            continue
        summaries += 1 if of else 0
        wikis += 1 if is_wiki else 0
        per_doc[group] = per_doc.get(group, 0) + 1
        kept.append({**r, "also_in": []})
        words.append(w)
        if len(kept) == k:
            break
    return kept


def coverage(kb_id) -> dict:
    """Active leaf chunks in the knowledge base, and how many have a vector from each model."""
    rows = db.all_rows("""
        SELECT m.id, m.name, count(e.chunk_id) AS embedded
        FROM rag.embedding_models m
        LEFT JOIN rag.chunk_embeddings e ON e.model_id = m.id
             AND e.chunk_id IN (SELECT id FROM rag.chunks WHERE knowledge_base_id = %(kb)s AND is_active AND level = 0)
        GROUP BY m.id, m.name""", {"kb": kb_id})
    total = db.one("SELECT count(*) AS n FROM rag.chunks WHERE knowledge_base_id = %s AND is_active AND level = 0",
                   (kb_id,))["n"]
    return {"total": total, "by_model": {r["id"]: r["embedded"] for r in rows}}


def _hybrid(kb_id, model_id: int, vector: list[float], text: str, k: int) -> list[dict]:
    return db.all_rows("""
        SELECT h.*, d.title, d.external_id, d.classification
        FROM rag.hybrid_search(%s, %s::vector, %s, %s, %s, %s, p_valid_at => now()) h   -- expired documents leave answers
        JOIN rag.documents d ON d.id = h.document_id""",
                       (kb_id, vector_literal(vector), text, k, max(MIN_CANDIDATES, k), model_id))


def _fuse(primary: list[dict], fallback: list[dict], k: int, fallback_only: set | None = None) -> list[dict]:
    """Reciprocal Rank Fusion of the primary-index and fallback-index result lists.

    Chunks in fallback_only have no primary vector on purpose (confidential, or backfill pending),
    so they can only ever appear in one list. Their fallback rank is counted for both lists, so
    being kept local doesn't cost them relevance.
    """
    fallback_only = fallback_only or set()
    scores: dict = {}
    rows: dict = {}
    for results in (primary, fallback):
        for rank, r in enumerate(results, start=1):
            scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0) + 1 / (RRF_K + rank)
            rows.setdefault(r["chunk_id"], r)
    for rank, r in enumerate(fallback, start=1):
        if r["chunk_id"] in fallback_only:
            scores[r["chunk_id"]] += 1 / (RRF_K + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)[:k]
    return [{**rows[c], "score": scores[c]} for c in ordered]


def _without_vectors(chunk_ids: list, model_id: int) -> set:
    if not chunk_ids:
        return set()
    have = {r["chunk_id"] for r in db.all_rows(
        "SELECT chunk_id FROM rag.chunk_embeddings WHERE model_id = %s AND chunk_id = ANY(%s::uuid[])",
        (model_id, [str(c) for c in chunk_ids]))}
    return {c for c in chunk_ids if c not in have}


GRAPH_WEIGHT = 0.5
MAX_ENTITIES = 3             # entities a question is linked to
NAME_SIMILARITY = 0.6        # trigram word similarity for a match by name
MEANING_SIMILARITY = float(os.environ.get("GRAPH_MEANING_SIMILARITY", "0.55"))  # cosine, match by meaning (0023)
HUB_DEGREE = 20              # a first-hop entity with more relations than this isn't walked through (0023)
GRAPH_RERANK_SLOTS = int(os.environ.get("GRAPH_RERANK_SLOTS", "0"))  # graph passages the reranker always reads (0023); off by default: on the main eval set they pushed answers down and cost ~1.7 s


def entity_hits(kb_id, query: str, vector: list[float] | None = None, model_id: int | None = None,
                min_meaning: float = MEANING_SIMILARITY, limit: int = MAX_ENTITIES) -> list[dict]:
    """The entities a question is about (change 0023): by name (trigram, as before) and, given the question's
    vector from the knowledge base's LOCAL model, by meaning ('who looks after the money' -> Finance Committee).
    Name matches come first. Row-level security applies, so only entities the asker may see come back."""
    return db.all_rows("""
        SELECT entity_id, canonical_name, similarity, matched_by
        FROM rag.match_entities(%s::uuid, %s, %s::vector, %s, %s::real, %s::real, %s)""",
                       (kb_id, query, vector_literal(vector) if vector else None, model_id,
                        NAME_SIMILARITY, min_meaning, limit))


def _hit_ids(kb_id, query: str, hits: list[dict] | None) -> list[str]:
    return [str(h["entity_id"]) for h in (entity_hits(kb_id, query) if hits is None else hits)]


def graph_candidates(kb_id, query: str, limit: int = 12, hits: list[dict] | None = None) -> tuple[list[dict], list[str]]:
    """Passages that mention the entities the question is about (e.g. 'Board of Governors').
    Row-level security applies to entities and chunks, so only visible ones come back."""
    ids = _hit_ids(kb_id, query, hits)
    if not ids:
        return [], []
    rows = db.all_rows("""
        WITH hits AS (SELECT h.id AS entity_id, h.ord FROM unnest(%(ids)s::uuid[]) WITH ORDINALITY AS h(id, ord))
        SELECT c.id AS chunk_id, c.document_id, c.parent_id, c.chunk_type, c.content, c.section_path, c.page_start,
               d.title, d.external_id, d.classification, e.canonical_name AS entity,
               NULL::int AS vector_rank, NULL::int AS keyword_rank, 0::float8 AS score
        FROM hits h JOIN rag.entities e ON e.id = h.entity_id
        JOIN rag.entity_mentions m ON m.entity_id = h.entity_id
        JOIN rag.chunks c ON c.id = m.chunk_id AND c.is_active AND NOT c.quarantined AND c.level = 0
        JOIN rag.documents d ON d.id = c.document_id AND d.status = 'active'
                                AND (d.valid_to IS NULL OR d.valid_to > now())
        ORDER BY h.ord, m.mention_count DESC LIMIT %(lim)s""", {"ids": ids, "lim": limit})
    return rows, sorted({r["entity"] for r in rows})


def graph_hop_candidates(kb_id, query: str, limit: int = 8, hits: list[dict] | None = None,
                         second_hop: int = 0) -> tuple[list[dict], list[str]]:
    """Walk the graph from the question's entities: the evidence passages of their relations (one hop, change 0006),
    e.g. 'Finance Committee' -> the passage saying who chairs it; then, with second_hop > 0, up to that many
    passages one hop further (change 0023), e.g. 'Harvest Dinner' -> organised by the Operations Committee ->
    the passage saying who chairs that. A second hop never goes back to a question entity and doesn't walk through
    hub entities (more than HUB_DEGREE relations), which would bring in passages about everything.
    Row-level security applies to entities, relations and chunks, so only what the asker may read comes back.
    Each row has 'hop' (1 or 2)."""
    ids = _hit_ids(kb_id, query, hits)
    if not ids:
        return [], []
    rows = db.all_rows("""
        WITH hits AS (SELECT unnest(%(ids)s::uuid[]) AS entity_id),
        hop1 AS (SELECT r.id, r.evidence_chunk_id, r.confidence,
                        CASE WHEN r.source_entity_id IN (SELECT entity_id FROM hits) THEN r.target_entity_id
                             ELSE r.source_entity_id END AS other
                 FROM rag.relations r
                 WHERE r.source_entity_id IN (SELECT entity_id FROM hits) OR r.target_entity_id IN (SELECT entity_id FROM hits)),
        via AS (SELECT DISTINCT h.other FROM hop1 h
                WHERE h.other NOT IN (SELECT entity_id FROM hits)
                  AND (SELECT count(*) FROM rag.relations r
                       WHERE r.source_entity_id = h.other OR r.target_entity_id = h.other) <= %(hub)s),
        hop2 AS (SELECT r.id, r.evidence_chunk_id, r.confidence,
                        CASE WHEN r.source_entity_id IN (SELECT other FROM via) THEN r.target_entity_id
                             ELSE r.source_entity_id END AS other
                 FROM rag.relations r
                 WHERE %(two)s > 0
                   AND (r.source_entity_id IN (SELECT other FROM via) OR r.target_entity_id IN (SELECT other FROM via))
                   AND r.id NOT IN (SELECT id FROM hop1)
                   AND r.source_entity_id NOT IN (SELECT entity_id FROM hits)
                   AND r.target_entity_id NOT IN (SELECT entity_id FROM hits)),
        walked AS (SELECT DISTINCT ON (w.evidence_chunk_id) w.evidence_chunk_id, w.other, w.hop, w.confidence
                   FROM (SELECT evidence_chunk_id, other, 1 AS hop, confidence FROM hop1
                         UNION ALL SELECT evidence_chunk_id, other, 2, confidence FROM hop2) w
                   WHERE w.evidence_chunk_id IS NOT NULL
                   ORDER BY w.evidence_chunk_id, w.hop, w.confidence DESC NULLS LAST),
        found AS (SELECT c.id AS chunk_id, c.document_id, c.parent_id, c.chunk_type, c.content, c.section_path,
                         c.page_start, d.title, d.external_id, d.classification, e.canonical_name AS entity,
                         NULL::int AS vector_rank, NULL::int AS keyword_rank, 0::float8 AS score, w.hop,
                         row_number() OVER (PARTITION BY w.hop ORDER BY w.confidence DESC NULLS LAST, c.id) AS n
                  FROM walked w JOIN rag.entities e ON e.id = w.other
                  JOIN rag.chunks c ON c.id = w.evidence_chunk_id AND c.is_active AND NOT c.quarantined
                  JOIN rag.documents d ON d.id = c.document_id AND d.status = 'active'
                                          AND (d.valid_to IS NULL OR d.valid_to > now()))
        SELECT chunk_id, document_id, parent_id, chunk_type, content, section_path, page_start, title, external_id,
               classification, entity, vector_rank, keyword_rank, score, hop
        FROM found WHERE (hop = 1 AND n <= %(lim)s) OR (hop = 2 AND n <= %(two)s)
        ORDER BY hop, n""", {"ids": ids, "lim": limit, "two": second_hop, "hub": HUB_DEGREE})
    return rows, sorted({r["entity"] for r in rows})


def add_graph(results: list[dict], graph_rows: list[dict], weight: float = GRAPH_WEIGHT) -> list[dict]:
    """Merge graph passages into ranked results with a lower RRF weight than search itself."""
    scores = {r["chunk_id"]: r["score"] for r in results}
    rows = {r["chunk_id"]: r for r in results}
    for rank, r in enumerate(graph_rows, start=1):
        scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0) + weight / (RRF_K + rank)
        rows.setdefault(r["chunk_id"], r)
    return [{**rows[c], "score": s} for c, s in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def rerank(query: str, results: list[dict], top: int = RERANK_CANDIDATES, always: list | None = None,
           slots: int = 0, about: str | None = None) -> list[dict]:
    """Reorder the top candidates by cross-encoder relevance (raises guard.GuardUnavailable).
    Each result keeps its fusion rank and gets 'rerank_score'; the rest follow in fusion order.
    always: chunk ids (best first) of which up to `slots` are read too even when fusion ranked them below the top
    (change 0023: knowledge-graph passages, which fusion weights low because only the graph found them).
    about: the knowledge base's About text, read above every passage (change 0025), so a passage that says
    "the Corporation" is judged as being about the organisation the question names."""
    # one passage per parent section: siblings collapse into the same section afterwards (expand_parents),
    # so they shouldn't use up the reranker's budget that distinct sections could have had
    head, tail, sections = [], [], set()
    for r in results:
        pid = r.get("parent_id")
        if len(head) < top and not (pid and pid in sections):
            head.append(r)
            if pid:
                sections.add(pid)
        else:
            tail.append(r)
    if always and slots > 0:
        wanted = {c: i for i, c in enumerate(always)}
        extra = sorted((r for r in tail if r["chunk_id"] in wanted), key=lambda r: wanted[r["chunk_id"]])
        added = []
        for r in extra:
            pid = r.get("parent_id")
            if len(added) == slots:
                break
            if pid and pid in sections:
                continue
            added.append(r)
            if pid:
                sections.add(pid)
        if added:
            ids = {id(r) for r in added}
            head += added
            tail = [r for r in tail if id(r) not in ids]
    texts, prefixes = [], []
    for r in head:                    # title > section / sheet path, then the passage
        where = " > ".join([r.get("title") or "", *(r.get("section_path") or [])]).strip(" >")
        prefixes.append((f"{about}\n" if about else "") + where)
        texts.append((r.get("content") or "")[:RERANK_CHARS])
    if RERANK_WINDOWS:
        # change 0038: the guard scores a long passage in windows, each after its heading, and keeps the best
        scores = guard.rerank_scores(query, texts, prefixes=prefixes)
    else:                             # one text per passage, truncated by the guard's token budget
        scores = guard.rerank_scores(query, [f"{p}\n{t[:2000]}" for p, t in zip(prefixes, texts)])
    head = [{**r, "rerank_score": s, "fusion_rank": i} for i, (r, s) in enumerate(zip(head, scores), 1)]
    head.sort(key=lambda r: (-r["rerank_score"], r["fusion_rank"]))
    return head + tail


def expand_parents(results: list[dict]) -> list[dict]:
    """Small-to-big: documents chunked parent_child are searched by their small child passages, but the
    answer model should read the whole section. Swap each matched child for its parent section (same
    document, so same permissions and classification), keeping the child in 'matched_child'; siblings
    of an already-included section are folded into it."""
    parent_ids = list({str(r["parent_id"]) for r in results if r.get("parent_id")})
    if not parent_ids:
        return results
    parents = {str(p["id"]): p for p in db.all_rows(
        """SELECT id, content, section_path, page_start FROM rag.chunks
           WHERE id = ANY(%s::uuid[]) AND is_active AND NOT quarantined""", (parent_ids,))}
    out, included = [], set()
    for r in results:
        pid = str(r["parent_id"]) if r.get("parent_id") else None
        if pid and pid in parents:
            if pid in included:
                continue
            included.add(pid)
            p = parents[pid]
            r = {**r, "content": p["content"], "matched_child": r["content"],
                 "section_path": p["section_path"] or r.get("section_path"),
                 "page_start": r.get("page_start") or p["page_start"], "expanded_to_parent": True}
        out.append(r)
    return out


def passage_window(r: dict, limit: int) -> str:
    """At most `limit` characters of a result's text for a model to read. A section expanded from a matched
    child (parent_child) is cut around that child, not from its start, so a fact near the end of a long section
    still reaches the model (change 0038). Elided parts are marked with '…'."""
    content = r.get("content") or ""
    child = (r.get("matched_child") or "").strip()
    if len(content) <= limit or not child:
        return content[:limit]
    pos = -1
    for probe in (child, child[:200], child[:80]):          # packing may change whitespace between pieces
        pos = content.find(probe.strip())
        if pos >= 0:
            break
    if pos < 0:                                              # not found: the child first, then the section's start
        return (child + "\n…\n" + content)[:limit]
    if pos + len(child) <= limit:
        return content[:limit]
    start = max(0, min(pos - (limit - len(child)) // 2, len(content) - limit))
    end = start + limit
    return ("…" if start else "") + content[start:end] + ("…" if end < len(content) else "")


def expand_keywords(kb_id, query: str) -> tuple[str, list[str]]:
    """Add glossary synonyms ("governor" -> "governer", "board of governors") to the keyword query."""
    terms = db.one("SELECT rag.expand_query_terms(%s, %s) AS t", (kb_id, query))["t"] or []
    lowered = query.lower()
    extra = [t for t in terms if t.lower() not in lowered]
    if not extra:
        return query, []
    return query + "".join(f' or "{t}"' for t in extra), extra


MAX_WIKI_PAGES = int(os.environ.get("MAX_WIKI_PAGES", "1"))   # change 0044: other wiki pages per result list
WIKI_SOURCES_PER_PAGE = 4    # source passages a wiki page in the pool brings along (change 0044)
WIKI_SOURCE_PAGES = 5        # from the best-ranked this many wiki pages


def _wiki_pages(document_ids: list) -> set[str]:
    """Which of these documents are generated wiki pages other than summaries (entity, concept, ...; change 0044)."""
    ids = sorted({str(d) for d in document_ids if _UUID.fullmatch(str(d))})
    if not ids:
        return set()
    return {r["page_doc"] for r in db.all_rows(
        """SELECT document_id::text AS page_doc FROM rag.wiki_pages
           WHERE document_id = ANY(%s::uuid[]) AND summary_of IS NULL""", (ids,))}


def wiki_source_candidates(results: list[dict], wiki_docs: set[str], vector: list[float] | None = None,
                           model_id: int | None = None) -> list[dict]:
    """Change 0044, prefer the governing document: a wiki page is compiled from documents, so when one is a
    candidate, the passages it was compiled from become candidates too, ranked where the page was. The reranker
    then compares the page with its sources, and the answer can cite the document itself. Row-level security
    applies, so a source the asker can't read never comes back; expired or quarantined passages are left out."""
    pages = []
    for r in results:
        d = str(r["document_id"])
        if d in wiki_docs and d not in pages:
            pages.append(d)
        if len(pages) == WIKI_SOURCE_PAGES:
            break
    if not pages:
        return []
    # each page's sources closest to the question first (by the search's own vector), in chunk order otherwise
    rows = db.all_rows("""
        WITH p AS (SELECT w.id, o.ord FROM unnest(%(pages)s::uuid[]) WITH ORDINALITY AS o(doc, ord)
                   JOIN rag.wiki_pages w ON w.document_id = o.doc),
             s AS (SELECT p.ord, c.id AS chunk_id,
                          row_number() OVER (PARTITION BY p.id
                                             ORDER BY e.embedding <=> %(vec)s::vector NULLS LAST, c.chunk_index) AS n
                   FROM p JOIN rag.wiki_page_sources ws ON ws.page_id = p.id
                   JOIN rag.chunks c ON c.id = ws.chunk_id AND c.is_active AND NOT c.quarantined AND c.level = 0
                   JOIN rag.documents d ON d.id = c.document_id AND d.status = 'active'
                                           AND (d.valid_to IS NULL OR d.valid_to > now())
                   LEFT JOIN rag.chunk_embeddings e ON e.chunk_id = c.id AND e.model_id = %(model)s
                   WHERE NOT EXISTS (SELECT 1 FROM rag.wiki_pages w2 WHERE w2.document_id = c.document_id))
        SELECT DISTINCT ON (s.chunk_id) s.chunk_id, c.document_id, c.parent_id, c.chunk_type, c.content,
               c.section_path, c.page_start, d.title, d.external_id, d.classification,
               NULL::int AS vector_rank, NULL::int AS keyword_rank, 0::float8 AS score, s.ord, s.n
        FROM s JOIN rag.chunks c ON c.id = s.chunk_id JOIN rag.documents d ON d.id = c.document_id
        WHERE s.n <= %(per)s
        ORDER BY s.chunk_id, s.ord, s.n""",
                       {"pages": pages, "per": WIKI_SOURCES_PER_PAGE, "model": model_id or 0,
                        "vec": vector_literal(vector) if vector else None})
    return sorted(rows, key=lambda r: (r["ord"], r["n"]))


def _summary_of(document_ids: list) -> dict:
    """Which of these documents are wiki summary pages, and of which document (change 0022)."""
    ids = sorted({str(d) for d in document_ids})
    if not ids:
        return {}
    return {r["page_doc"]: r["summary_of"] for r in db.all_rows(
        """SELECT document_id::text AS page_doc, summary_of::text AS summary_of FROM rag.wiki_pages
           WHERE document_id = ANY(%s::uuid[]) AND summary_of IS NOT NULL""", (ids,))}


def _question_entities(kb_id, query: str, graph_cfg: dict, model: dict, vector, fallback, fb_vector, primary,
                       notes: list[str]) -> list[dict]:
    """The question's entities, by name and (change 0023) by meaning. Matching by meaning needs the question's
    vector from the local model the entities were embedded with; it reuses a vector search already made, and
    otherwise embeds the question locally. If that fails, entities are matched by name only."""
    local = next((m for m in (fallback, primary) if m and embeddings.is_local(m)), None)
    if not graph_cfg.get("match_by_meaning", True) or not local:
        return entity_hits(kb_id, query)
    if not db.one("SELECT EXISTS (SELECT 1 FROM rag.entity_embeddings ee JOIN rag.entities e ON e.id = ee.entity_id "
                  "WHERE e.knowledge_base_id = %s AND ee.model_id = %s) AS x", (kb_id, local["id"]))["x"]:
        return entity_hits(kb_id, query)
    local_vector = vector if model["id"] == local["id"] else fb_vector if local is fallback else None
    if local_vector is None:
        try:
            local_vector = embeddings.embed(local, [query], task="query", timeout=10)[0]
        except Exception as exc:
            notes.append(f"Knowledge graph: matched entities by name only ({type(exc).__name__}).")
            return entity_hits(kb_id, query)
    hits = entity_hits(kb_id, query, local_vector, local["id"],
                       min_meaning=float(graph_cfg.get("meaning_similarity", MEANING_SIMILARITY)))
    meant = [h["canonical_name"] for h in hits if h["matched_by"] == "meaning"]
    if meant:
        notes.append("Knowledge graph: matched by meaning " + ", ".join(meant) + ".")
    return hits


def search(kb_id, query: str, k: int = 8, force_fallback: bool = False) -> dict:
    started = time.monotonic()
    kb = db.one("SELECT id, embedding_model_id, fallback_embedding_model_id, config FROM rag.knowledge_bases "
                "WHERE id = %s", (kb_id,))
    primary = db.one("SELECT * FROM rag.embedding_models WHERE id = %s", (kb["embedding_model_id"],))
    fallback = db.one("SELECT * FROM rag.embedding_models WHERE id = %s", (kb["fallback_embedding_model_id"],)) \
        if kb["fallback_embedding_model_id"] else None
    cov = coverage(kb_id)
    notes: list[str] = []

    if force_fallback and fallback:
        model, vector, reason = fallback, embeddings.embed(fallback, [query], task="query")[0], "forced in the console"
    else:
        model, vector, reason = embeddings.embed_query_with_fallback(primary, fallback, query)
    pool_size = max(MIN_CANDIDATES, k * CANDIDATE_FACTOR)
    keyword_query, synonyms = expand_keywords(kb_id, query)
    if synonyms:
        notes.append("Keyword search also looked for glossary synonyms: " + ", ".join(synonyms) + ".")
    results = _hybrid(kb_id, model["id"], vector, keyword_query, pool_size)
    used = [model["name"]]
    fb_vector = None

    missing = cov["total"] - cov["by_model"].get(model["id"], 0)
    if missing > 0 and fallback and model["id"] != fallback["id"]:
        fb_vector = embeddings.embed(fallback, [query], task="query")[0]
        fb_results = _hybrid(kb_id, fallback["id"], fb_vector, keyword_query, pool_size)
        local_only = _without_vectors([r["chunk_id"] for r in fb_results], model["id"])
        results = _fuse(results, fb_results, k=pool_size, fallback_only=local_only)
        used.append(fallback["name"])
        notes.append(f"{missing} chunk(s) have no {model['name']} vector (local-only or backfill pending), "
                     f"so {fallback['name']} results were merged in.")
    # change 0022: wiki summary pages are broad and dense, so they crowd specific passages out of the pool the
    # reranker sees (measured on the main eval set). They stay in the wiki; a knowledge base can opt them in.
    if not (((kb.get("config") or {}).get("wiki") or {}).get("summaries_in_answers", False)):
        summaries = _summary_of([r["document_id"] for r in results])
        if summaries:
            results = [r for r in results if str(r["document_id"]) not in summaries]
    graph_cfg = (kb.get("config") or {}).get("graph") or {}
    hits = _question_entities(kb_id, query, graph_cfg, model, vector, fallback, fb_vector, primary, notes)
    graph_rows, entities = graph_candidates(kb_id, query, hits=hits)
    if graph_rows:
        results = add_graph(results, graph_rows)
        notes.append("Knowledge graph: also used passages about " + ", ".join(entities) + ".")
    hop_rows, linked = graph_hop_candidates(kb_id, query, hits=hits,
                                            second_hop=int(graph_cfg.get("second_hop_passages", 6)))
    if hop_rows:
        one = [r for r in hop_rows if r.get("hop", 1) == 1]
        two = [r for r in hop_rows if r.get("hop") == 2]
        results = add_graph(results, one, weight=GRAPH_WEIGHT / 2)
        if two:
            results = add_graph(results, two, weight=GRAPH_WEIGHT / 4)
        notes.append("Knowledge graph: followed relations to " + ", ".join(linked[:5])
                     + (f" ({len(two)} passage(s) two steps away)" if two else "") + ".")
    # change 0044: a wiki page in the pool brings the passages it was compiled from, so the governing document
    # can be found and cited, not only the page that summarises it
    wiki_docs = _wiki_pages([r["document_id"] for r in results])
    wiki_rows = wiki_source_candidates(results, wiki_docs, vector, model["id"]) if wiki_docs else []
    if wiki_rows:
        results = add_graph(results, wiki_rows, weight=1.0)
        notes.append(f"Wiki pages: also used {len(wiki_rows)} passage(s) from the documents they were compiled from.")
    before = len(results)
    reranked = None
    retrieval_cfg = (kb.get("config") or {}).get("retrieval") or {}
    use_reranker = retrieval_cfg.get("reranker", RERANK_DEFAULT)
    if use_reranker and results:
        r_start = time.monotonic()
        graph_ids = list(dict.fromkeys(r["chunk_id"] for r in graph_rows + hop_rows + wiki_rows))
        slots = int(retrieval_cfg.get("graph_rerank_slots", GRAPH_RERANK_SLOTS))
        try:
            # change 0025: the reranker reads the glossary synonyms too ("BODs" -> "board of directors"), and a
            # knowledge base may let it read more candidates (slower: about 0.3 s per extra passage)
            rerank_query = query + (" (" + ", ".join(synonyms) + ")" if synonyms else "")
            try:
                top = max(5, min(RERANK_MAX, int(retrieval_cfg.get("rerank_candidates", RERANK_CANDIDATES))))
            except (TypeError, ValueError):
                top = RERANK_CANDIDATES
            gpu = guard.rerank_on_gpu()
            if gpu:
                top = max(top, min(RERANK_MAX, RERANK_CANDIDATES_GPU))
            about = embeddings.kb_about(kb.get("config"))
            results = rerank(rerank_query, results, top=top, always=graph_ids, slots=slots,
                             about=about if names_from_about(about, query) else None)
            reranked = round((time.monotonic() - r_start) * 1000)
            read = sum(1 for r in results if "rerank_score" in r)
            notes.append(f"Reranked the top {read} candidates by relevance ({reranked} ms{', on the GPU' if gpu else ''}).")
        except guard.GuardUnavailable as exc:
            notes.append(f"Reranker unavailable, kept the fusion order ({str(exc)[:120]}).")
    # widen to parent sections BEFORE diversifying, so siblings fold into one section first and don't use
    # up the k / per-document slots that a second section could have had
    expanded = expand_parents(results)
    widened = sum(1 for r in expanded if r.get("expanded_to_parent"))
    results = diversify(expanded, k, summary_of=_summary_of([r["document_id"] for r in expanded]),
                        wiki_pages=wiki_docs | _wiki_pages([r["document_id"] for r in expanded]))
    if widened:
        notes.append(f"{widened} candidate(s) widened to their parent section.")
    folded = sum(len(r["also_in"]) for r in results)
    if folded:
        notes.append(f"{folded} near-duplicate result(s) from other copies were folded into the results shown.")
    return {"results": results, "model": model["name"], "models_used": used, "fallback_reason": reason,
            "candidates": before, "rerank_ms": reranked,
            "notes": notes, "synonyms": synonyms, "coverage": cov, "primary": primary["name"],
            "fallback": fallback["name"] if fallback else None,
            "ms": round((time.monotonic() - started) * 1000)}
