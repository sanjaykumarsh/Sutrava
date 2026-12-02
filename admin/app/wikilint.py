"""Wiki lint (change 0022): findings an admin reviews on the knowledge base's "Knowledge graph and wiki" page.

  stale_source   a published page was built from passages that have since changed or been removed
  orphan         an entity page no other page links to (summary pages are reached from their document)
  contradiction  two documents behind one page seem to disagree: their sentences about the page's subject are
                 compared by the guard's local NLI model, both ways, and a contradiction score of at least
                 CONTRADICTION is reported with both documents and passages (never any text in the finding)

'unsupported' and 'held' findings come from checking each page as it is compiled (graph.record_check).
Findings an admin ignored aren't raised again (same signature). Runs at the end of every wiki build, and on
demand (job 'lint_wiki'). Nothing leaves the machine.
"""
from __future__ import annotations

import itertools
import logging
import os
import re

from psycopg.types.json import Jsonb

from . import guard
from .utility import signature

log = logging.getLogger(__name__)

CONTRADICTION = float(os.environ.get("WIKI_CONTRADICTION_THRESHOLD", "0.9"))
MAX_PAIRS_PER_PAGE = 24
LINT_KINDS = ("stale_source", "orphan", "contradiction")
_STOP = set("the a an and or of to in on for with by at from is are was were be been this that these those it its as "
            "has have had will shall may can not no all any each per our their his her they them we you".split())


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if len(re.findall(r"\w+", p)) >= 6][:12]


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", s.lower()) if w not in _STOP}


def candidate_pairs(passages: list[dict]) -> list[tuple]:
    """Sentence pairs from different documents that talk about the same thing (3+ shared words), most
    overlapping first: (overlap, passage a, sentence a, passage b, sentence b)."""
    by_doc: dict[str, list] = {}
    for p in passages:
        by_doc.setdefault(p["document_id"], []).append(p)
    pairs = []
    for da, db in itertools.combinations(by_doc, 2):
        for pa in by_doc[da]:
            for pb in by_doc[db]:
                for sa in _sentences(pa["content"]):
                    wa = _words(sa)
                    for sb in _sentences(pb["content"]):
                        overlap = len(wa & _words(sb))
                        if overlap >= 3:
                            pairs.append((overlap, pa, sa, pb, sb))
    pairs.sort(key=lambda x: -x[0])
    return pairs[:MAX_PAIRS_PER_PAGE]


def contradictions(passages: list[dict]) -> list[dict]:
    pairs = candidate_pairs(passages)
    if not pairs:
        return []
    jobs = []
    for _, pa, sa, pb, sb in pairs:
        jobs += [{"premise": sa, "hypothesis": sb}, {"premise": sb, "hypothesis": sa}]
    scores = guard.nli_scores(jobs, timeout=120)
    found = []
    for i, (_, pa, sa, pb, sb) in enumerate(pairs):
        score = max(scores[2 * i].get("contradiction", 0), scores[2 * i + 1].get("contradiction", 0))
        if score >= CONTRADICTION:
            found.append({"chunk_a": pa["id"], "chunk_b": pb["id"], "document_a": pa["document_id"],
                          "document_b": pb["document_id"], "title_a": pa["title"], "title_b": pb["title"],
                          "score": round(score, 3), "sig": signature("c", *sorted([pa["id"], pb["id"]]), sa, sb)})
    return found


CHECK_UNCHECKED_PER_RUN = int(os.environ.get("WIKI_CHECK_UNCHECKED_PER_RUN", "15"))


def check_unchecked(tx, tenant_id: str, kb_id: str, limit: int = CHECK_UNCHECKED_PER_RUN) -> int:
    """Pages compiled before change 0022 have no support score. Check a few per run: their citation order wasn't
    stored, so each sentence is judged against all of the page's sources. Findings only; they aren't held back."""
    from . import checker, graph
    with tx() as conn:
        pages = conn.execute("""
            SELECT p.id::text, p.content_md, array_agg(c.content) AS sources
            FROM rag.wiki_pages p JOIN rag.wiki_page_sources s ON s.page_id = p.id JOIN rag.chunks c ON c.id = s.chunk_id
            WHERE p.knowledge_base_id = %s AND p.status = 'published' AND p.support_score IS NULL
            GROUP BY p.id, p.content_md ORDER BY p.updated_at DESC LIMIT %s""", (kb_id, limit)).fetchall()
    done = 0
    for p in pages:
        body = p["content_md"].split("\n## Source")[0]
        body = "\n".join(l for l in body.splitlines() if not l.startswith("# ") and not l.startswith("*"))
        body = re.sub(r"\[\d{1,2}\]", "", body)
        try:
            check = checker.check(body, [{"content": s} for s in p["sources"]], timeout=300, uncited_all=True)
        except guard.GuardUnavailable:
            break
        if check:
            with tx() as conn:
                graph.record_check(conn, tenant_id, p["id"], check, held=False)
            done += 1
    return done


def lint_kb(tx, tenant_id: str, kb_id: str, check_contradictions: bool = True) -> dict:
    checked_pages = check_unchecked(tx, tenant_id, kb_id) if check_contradictions else 0
    findings: list[tuple] = []          # (page_id, kind, details, signature)
    with tx() as conn:
        for r in conn.execute("""
                SELECT p.id::text AS page_id, count(*) AS changed
                FROM rag.wiki_pages p JOIN rag.wiki_page_sources s ON s.page_id = p.id
                JOIN rag.chunks c ON c.id = s.chunk_id JOIN rag.documents d ON d.id = c.document_id
                WHERE p.knowledge_base_id = %s AND p.status IN ('published', 'stale')
                  AND (NOT c.is_active OR d.status <> 'active')
                GROUP BY p.id""", (kb_id,)).fetchall():
            findings.append((r["page_id"], "stale_source", {"changed_passages": r["changed"]}, signature("s", r["page_id"])))
        for r in conn.execute("""
                SELECT p.id::text AS page_id FROM rag.wiki_pages p
                WHERE p.knowledge_base_id = %s AND p.status = 'published' AND p.page_type = 'entity'
                  AND NOT EXISTS (SELECT 1 FROM rag.wiki_page_links l WHERE l.to_page_id = p.id)""", (kb_id,)).fetchall():
            findings.append((r["page_id"], "orphan", {}, signature("o", r["page_id"])))
        pages = conn.execute("""
            SELECT p.id::text AS page_id, array_agg(c.id::text) AS chunk_ids
            FROM rag.wiki_pages p JOIN rag.wiki_page_sources s ON s.page_id = p.id
            JOIN rag.chunks c ON c.id = s.chunk_id AND c.is_active
            WHERE p.knowledge_base_id = %s AND p.status = 'published' AND p.page_type = 'entity'
            GROUP BY p.id HAVING count(DISTINCT c.document_id) >= 2""", (kb_id,)).fetchall() if check_contradictions else []
    checked = 0
    for page in pages:
        with tx() as conn:
            passages = conn.execute("""
                SELECT c.id::text, c.document_id::text, c.content, coalesce(d.title, d.external_id) AS title
                FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
                WHERE c.id::text = ANY(%s)""", (page["chunk_ids"],)).fetchall()
        try:
            for c in contradictions(passages):
                sig = c.pop("sig")
                findings.append((page["page_id"], "contradiction", c, sig))
            checked += 1
        except guard.GuardUnavailable as exc:
            log.info("contradiction check skipped: %s", exc)
            break
    with tx() as conn:
        conn.execute("""DELETE FROM rag.wiki_lint_findings f USING rag.wiki_pages p
                        WHERE f.page_id = p.id AND p.knowledge_base_id = %s AND f.status = 'open' AND f.kind = ANY(%s)""",
                     (kb_id, list(LINT_KINDS)))
        ignored = {r["signature"] for r in conn.execute("""
            SELECT f.signature FROM rag.wiki_lint_findings f JOIN rag.wiki_pages p ON p.id = f.page_id
            WHERE p.knowledge_base_id = %s AND f.status IN ('ignored', 'resolved')""", (kb_id,)).fetchall()}
        added = {k: 0 for k in LINT_KINDS}
        for page_id, kind, details, sig in findings:
            if kind != "stale_source" and sig in ignored:
                continue
            conn.execute("""INSERT INTO rag.wiki_lint_findings (tenant_id, page_id, kind, details, signature)
                            VALUES (%s, %s, %s, %s, %s)""", (tenant_id, page_id, kind, Jsonb(details), sig))
            added[kind] += 1
    return {**added, "pages_compared": checked, "pages_checked": checked_pages}
