"""Retention, legal holds and erasure (change 0011).

A nightly job (worker maintenance, after RETENTION_AT local time, once per tenant per day) removes:
  conversations      not touched for N days, with their messages, citations, traces, feedback and Langfuse traces
  retrieval_traces   older than N days
  old_versions       stored files of versions replaced more than N days ago
  deleted_files      stored files of documents deleted more than N days ago
  audit_log          entries older than N days (never under 365; only via rag.prune_audit_log)
Anything covered by an active legal hold (its tenant, knowledge base, document or user) is skipped.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from psycopg.types.json import Jsonb

from . import db, langfuse, storage

log = logging.getLogger(__name__)

DEFAULTS = {"conversations": 365, "retrieval_traces": 90, "old_versions": 180, "deleted_files": 30, "audit_log": 2555}
LABELS = {"conversations": "Conversations (with their traces and feedback)", "retrieval_traces": "Retrieval traces",
          "old_versions": "Files of replaced document versions", "deleted_files": "Files of deleted documents",
          "audit_log": "Audit log (at least 365 days)"}
RETENTION_AT = os.environ.get("RETENTION_AT", "03:30")
TIMEZONE = os.environ.get("EVAL_TIMEZONE") or os.environ.get("TZ") or "UTC"


def rules(conn, tenant_id: str) -> dict[str, int]:
    rows = conn.execute("SELECT kind, days FROM rag.retention_rules WHERE tenant_id = %s", (tenant_id,)).fetchall()
    return {**DEFAULTS, **{r["kind"]: r["days"] for r in rows}}


def _remove_files(conn, version_ids: list) -> int:
    if not version_ids:
        return 0
    rows = conn.execute("SELECT id, storage_uri, parsed_uri FROM rag.document_versions WHERE id = ANY(%s)",
                        (version_ids,)).fetchall()
    for r in rows:
        for uri in (r["storage_uri"], r["parsed_uri"]):
            if uri:
                try:
                    storage.remove(storage.key_from_uri(uri))
                except Exception as exc:      # noqa: BLE001 - a missing object is already gone
                    log.info("retention: %s not removed: %s", uri, exc)
    conn.execute("UPDATE rag.document_versions SET files_removed_at = now() WHERE id = ANY(%s)", (version_ids,))
    return len(rows)


def run_tenant(tenant_id: str, actor: str = "worker:retention") -> dict:
    """Apply one tenant's rules now. Returns what was removed."""
    with db.tx(actor=actor, tenant_id=tenant_id) as conn:
        r = rules(conn, tenant_id)
        old = conn.execute("""
            SELECT c.id, array_remove(array_agg(m.trace_id), NULL) AS traces
            FROM rag.conversations c LEFT JOIN rag.messages m ON m.conversation_id = c.id
            WHERE c.tenant_id = %(t)s AND c.updated_at < now() - make_interval(days => %(d)s)
              AND NOT rag.is_user_held(c.tenant_id, c.principal_key)
              AND (c.knowledge_base_id IS NULL OR NOT rag.is_knowledge_base_held(c.knowledge_base_id))
            GROUP BY c.id""", {"t": tenant_id, "d": r["conversations"]}).fetchall()
        traces = [t for row in old for t in row["traces"]]
        if old:
            conn.execute("DELETE FROM rag.conversations WHERE id = ANY(%s)", ([row["id"] for row in old],))
        n_traces = conn.execute("""
            DELETE FROM rag.retrieval_traces t USING rag.messages m, rag.conversations c
            WHERE t.message_id = m.id AND m.conversation_id = c.id AND t.tenant_id = %(t)s
              AND t.created_at < now() - make_interval(days => %(d)s)
              AND NOT rag.is_user_held(c.tenant_id, c.principal_key)
              AND (c.knowledge_base_id IS NULL OR NOT rag.is_knowledge_base_held(c.knowledge_base_id))""",
            {"t": tenant_id, "d": r["retrieval_traces"]}).rowcount
        replaced = [v["id"] for v in conn.execute("""
            SELECT v.id FROM rag.document_versions v JOIN rag.documents d ON d.id = v.document_id
            WHERE v.tenant_id = %(t)s AND v.files_removed_at IS NULL
              AND v.id IS DISTINCT FROM d.current_version_id
              AND v.created_at < now() - make_interval(days => %(d)s) AND NOT rag.is_document_held(d.id)""",
            {"t": tenant_id, "d": r["old_versions"]}).fetchall()]
        deleted = [v["id"] for v in conn.execute("""
            SELECT v.id FROM rag.document_versions v JOIN rag.documents d ON d.id = v.document_id
            WHERE v.tenant_id = %(t)s AND v.files_removed_at IS NULL AND d.status = 'deleted'
              AND coalesce(d.deleted_at, d.updated_at) < now() - make_interval(days => %(d)s)
              AND NOT rag.is_document_held(d.id)""", {"t": tenant_id, "d": r["deleted_files"]}).fetchall()]
        removed = {"conversations": len(old), "retrieval_traces": n_traces,
                   "old_versions": _remove_files(conn, replaced),
                   "deleted_files": _remove_files(conn, [v for v in deleted if v not in replaced]),
                   "audit_log": conn.execute("SELECT rag.prune_audit_log(%s, %s) AS n",
                                             (tenant_id, r["audit_log"])).fetchone()["n"]}
        removed["langfuse_traces"] = langfuse.delete_traces(traces)
        conn.execute("""INSERT INTO rag.retention_runs (tenant_id, ran_on, removed) VALUES (%s, current_date, %s)
                        ON CONFLICT (tenant_id, ran_on) DO UPDATE SET removed = EXCLUDED.removed, ran_at = now()""",
                     (tenant_id, Jsonb(removed)))
        conn.execute("SELECT rag.audit_event(%s, 'retention', 'retention_run', current_date::text, %s)",
                     (tenant_id, Jsonb(removed)))
    return removed


def window_open(now: datetime | None = None) -> bool:
    from zoneinfo import ZoneInfo
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(TIMEZONE))
    hh, mm = (int(x) for x in RETENTION_AT.split(":"))
    return local >= local.replace(hour=hh, minute=mm, second=0, microsecond=0)


def run_due(now: datetime | None = None) -> int:
    """Run every tenant's retention once a day after RETENTION_AT. Several workers: one does it (advisory lock)."""
    if not window_open(now):
        return 0
    done = 0
    with db.tx() as conn:
        if not conn.execute("SELECT pg_try_advisory_xact_lock(hashtext('rag.retention')) AS ok").fetchone()["ok"]:
            return 0
        tenants = [str(r["id"]) for r in conn.execute("SELECT rag.tenants_due_for_retention(current_date) AS id")]
    for t in tenants:
        try:
            removed = run_tenant(t)
            log.info("retention for tenant %s: %s", t, removed)
            done += 1
        except Exception as exc:              # noqa: BLE001 - one tenant's failure never stops the others
            log.warning("retention for tenant %s failed: %s", t, exc)
    return done


# --------------------------------------------------------------------------- erasure

class OnHold(Exception):
    pass


def erase_user(tenant_id: str, username: str, actor: str | None) -> dict:
    """Remove a person: conversations (with messages, citations, traces, feedback), their feedback elsewhere,
    API keys, group memberships, account and principal. The audit log keeps its entries (it is append-only);
    the erasure itself is recorded without the username."""
    import hashlib
    with db.tx(actor=actor) as conn:
        user = conn.execute("SELECT id, principal_key FROM rag.users WHERE tenant_id = %s AND username = %s",
                            (tenant_id, username)).fetchone()
        if not user:
            raise LookupError("No such user in this tenant.")
        key = user["principal_key"]
        if conn.execute("SELECT rag.is_user_held(%s, %s) AS held", (tenant_id, key)).fetchone()["held"]:
            raise OnHold("This person is on legal hold; release the hold before erasing them.")
        traces = [r["trace_id"] for r in conn.execute(
            """SELECT m.trace_id FROM rag.messages m JOIN rag.conversations c ON c.id = m.conversation_id
               WHERE c.tenant_id = %s AND c.principal_key = %s AND m.trace_id IS NOT NULL""", (tenant_id, key))]
        counts = {
            "conversations": conn.execute("DELETE FROM rag.conversations WHERE tenant_id = %s AND principal_key = %s",
                                          (tenant_id, key)).rowcount,
            "feedback": conn.execute("DELETE FROM rag.feedback WHERE tenant_id = %s AND principal_key = %s",
                                     (tenant_id, key)).rowcount,
            "api_keys": conn.execute("DELETE FROM rag.api_keys WHERE tenant_id = %s AND principal_key = %s",
                                     (tenant_id, key)).rowcount,
        }
        conn.execute("DELETE FROM rag.users WHERE id = %s", (user["id"],))
        conn.execute("""DELETE FROM rag.principal_memberships WHERE member_id IN
                        (SELECT id FROM rag.principals WHERE tenant_id = %s AND key = %s)""", (tenant_id, key))
        conn.execute("DELETE FROM rag.principals WHERE tenant_id = %s AND key = %s", (tenant_id, key))
        counts["langfuse_traces"] = langfuse.delete_traces(traces)
        conn.execute("SELECT rag.audit_event(%s, 'erase', 'user', %s, %s)",
                     (tenant_id, hashlib.sha256(key.encode()).hexdigest()[:16], Jsonb(counts)))
    return counts
