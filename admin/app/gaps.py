"""Unanswered questions (change 0005): chat questions the documents didn't answer well, grouped by wording.

A question counts when its answer
  * found no sources (no model was called),
  * says the documents don't cover it, or cites nothing,
  * cites sources whose best rerank score is below WEAK_RERANK, or
  * got a thumbs-down.
Eval conversations and guard-blocked questions are left out. Answer text is only read here to detect a
"not covered" reply; it is never returned.
"""
from __future__ import annotations

import hashlib
import re
from psycopg.types.json import Jsonb

from . import db
from .evals import REFUSAL

WEAK_RERANK = 0.3
REASONS = {"no_sources": "No sources", "not_covered": "Not covered", "weak": "Weak match", "thumbs_down": "👎"}
PERIODS = (7, 30, 90)


def normalise(question: str) -> str:
    """Lower case, punctuation removed, spaces collapsed: 'Who chairs it?' and 'who chairs it' group together."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (question or "").lower())).strip()


def question_key(question: str) -> str:
    return hashlib.sha256(normalise(question).encode()).hexdigest()


def reasons_for(row: dict) -> list[str]:
    """Why one answer counts as unanswered (empty list: it was answered)."""
    found = []
    if row["model"] == "none":
        found.append("no_sources")
    elif not row["citations"] or REFUSAL.search(row["answer"] or ""):
        found.append("not_covered")
    elif row["best_rerank"] is not None and row["best_rerank"] < WEAK_RERANK:
        found.append("weak")
    if row["thumbs_down"]:
        found.append("thumbs_down")
    return found


def _answers(tenant_id: str, days: int, kb_id: str | None) -> list[dict]:
    return db.all_rows("""
        SELECT a.id, a.created_at, a.content AS answer, a.model, a.privacy_mode,
               c.knowledge_base_id::text AS kb_id, kb.name AS kb, c.principal_key, q.content AS question,
               (SELECT count(*) FROM rag.message_citations mc WHERE mc.message_id = a.id) AS citations,
               EXISTS (SELECT 1 FROM rag.feedback f WHERE f.message_id = a.id AND f.rating < 0) AS thumbs_down,
               (SELECT max((x ->> 'rerank_score')::float) FROM jsonb_array_elements(t.candidates) x) AS best_rerank,
               (SELECT coalesce(d.title, d.external_id) FROM rag.chunks ch JOIN rag.documents d ON d.id = ch.document_id
                 WHERE ch.id = (t.candidates -> 0 ->> 'chunk_id')::uuid) AS closest,
               (t.candidates -> 0 ->> 'rerank_score')::float AS closest_score
        FROM rag.messages a
        JOIN rag.conversations c ON c.id = a.conversation_id
        JOIN rag.knowledge_bases kb ON kb.id = c.knowledge_base_id
        JOIN LATERAL (SELECT u.content FROM rag.messages u
                      WHERE u.conversation_id = a.conversation_id AND u.role = 'user' AND u.created_at <= a.created_at
                      ORDER BY u.created_at DESC LIMIT 1) q ON true
        LEFT JOIN rag.retrieval_traces t ON t.message_id = a.id
        WHERE a.role = 'assistant' AND a.tenant_id = %(t)s
          AND a.created_at > now() - make_interval(days => %(d)s)
          AND coalesce(a.route, '') <> 'blocked'
          AND NOT coalesce((c.metadata ->> 'eval')::boolean, false)
          AND (%(kb)s::uuid IS NULL OR c.knowledge_base_id = %(kb)s::uuid)
        ORDER BY a.created_at""", {"t": tenant_id, "d": days, "kb": kb_id})


def report(tenant_id: str, days: int = 30, kb_id: str | None = None, reason: str | None = None,
           include_decided: bool = False) -> list[dict]:
    """Groups of unanswered questions, most asked first."""
    decisions = {(r["kb_id"], r["question_key"]): r for r in db.all_rows(
        """SELECT knowledge_base_id::text AS kb_id, question_key, status, decided_at, decided_by
           FROM rag.question_decisions WHERE tenant_id = %s""", (tenant_id,))}
    groups: dict[tuple, dict] = {}
    for row in _answers(tenant_id, days, kb_id):
        why = reasons_for(row)
        if not why:
            continue
        norm = normalise(row["question"])
        if not norm:
            continue
        key = (row["kb_id"], hashlib.sha256(norm.encode()).hexdigest())
        g = groups.setdefault(key, {"kb_id": row["kb_id"], "kb": row["kb"], "key": key[1], "times": 0,
                                    "askers": set(), "reasons": {}, "confidential": False})
        g["times"] += 1
        g["askers"].add(row["principal_key"])
        for r in why:
            g["reasons"][r] = g["reasons"].get(r, 0) + 1
        g["confidential"] = g["confidential"] or row["privacy_mode"] == "local_only"
        # rows come oldest first, so these end up describing the latest time it was asked
        g.update(question=row["question"], last_asked=row["created_at"], closest=row["closest"],
                 closest_score=row["closest_score"])
    out = []
    for key, g in groups.items():
        if reason and reason not in g["reasons"]:
            continue
        d = decisions.get(key)
        g["decision"] = d["status"] if d else None
        g["decided_at"] = d["decided_at"] if d else None
        # resolved: hidden until someone asks again after the decision; ignored: hidden for good
        g["asked_again"] = bool(d and d["status"] == "resolved" and g["last_asked"] > d["decided_at"])
        hidden = bool(d) and (d["status"] == "ignored" or not g["asked_again"])
        if hidden and not include_decided:
            continue
        g["askers"] = len(g["askers"])
        out.append(g)
    out.sort(key=lambda g: (-g["times"], -g["last_asked"].timestamp()))
    return out


def count_recent(tenant_id: str, days: int = 7) -> int:
    """Number of unanswered question groups in the last `days`, for the dashboard."""
    return len(report(tenant_id, days))


def decide(tenant_id: str, kb_id: str, key: str, status: str, actor: str | None) -> None:
    if status not in ("resolved", "ignored", "reopen"):
        raise ValueError("status must be resolved, ignored or reopen")
    if not re.fullmatch(r"[0-9a-f]{64}", key or ""):
        raise ValueError("bad question key")
    with db.tx() as conn:
        if not conn.execute("SELECT 1 FROM rag.knowledge_bases WHERE id = %s AND tenant_id = %s",
                            (kb_id, tenant_id)).fetchone():
            raise ValueError("knowledge base not in this tenant")
        if status == "reopen":
            conn.execute("DELETE FROM rag.question_decisions WHERE knowledge_base_id = %s AND question_key = %s",
                         (kb_id, key))
        else:
            conn.execute("""INSERT INTO rag.question_decisions (tenant_id, knowledge_base_id, question_key, status, decided_by)
                            VALUES (%s, %s, %s, %s, %s)
                            ON CONFLICT (knowledge_base_id, question_key)
                            DO UPDATE SET status = EXCLUDED.status, decided_by = EXCLUDED.decided_by, decided_at = now()""",
                         (tenant_id, kb_id, key, status, actor))
        conn.execute("SELECT rag.audit_event(%s, %s, 'unanswered_question', %s, %s)",
                     (tenant_id, status, key[:16], Jsonb({"knowledge_base_id": kb_id})))

