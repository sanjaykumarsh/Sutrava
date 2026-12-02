"""What the Security page reports beyond the guard (change 0020): permission warnings, privacy routing per
knowledge base, and the platform's state against the OWASP Top 10 for LLM applications (2025).

Everything is metadata: counts, titles, keys and settings. No passage or answer text is read here.
Every query is limited to one tenant; tenant admins also run under row-level security (change 0015).
"""
from __future__ import annotations

import os

from . import db, guard, llm, security_headers

LOCAL_ONLY_DEFAULT = ["confidential", "restricted"]
CLASSES = ["public", "internal", "confidential", "restricted"]
DAYS = 30


def permission_warnings(tenant_id: str) -> dict:
    exposed = db.all_rows("""
        SELECT d.id::text, coalesce(d.title, d.external_id) AS title, d.classification, kb.name AS kb_name,
               kb.id::text AS kb_id
        FROM rag.documents d JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
        WHERE d.tenant_id = %s AND d.status <> 'deleted' AND d.classification IN ('confidential', 'restricted')
          AND 'public' = ANY(d.acl)
        ORDER BY kb.name, 2 LIMIT 200""", (tenant_id,))
    unknown = db.all_rows("""
        WITH used AS (
            SELECT unnest(acl) AS k, 'document' AS src FROM rag.documents WHERE tenant_id = %(t)s AND status <> 'deleted'
            UNION ALL SELECT unnest(default_acl), 'source' FROM rag.sources WHERE tenant_id = %(t)s)
        SELECT k AS key, count(*) FILTER (WHERE src = 'document') AS documents,
               count(*) FILTER (WHERE src = 'source') AS sources,
               -- change 0028: the right spelling when only upper/lower case differs
               CASE WHEN lower(k) = 'public' THEN 'public'
                    ELSE (SELECT p.key FROM rag.principals p WHERE p.tenant_id = %(t)s AND lower(p.key) = lower(k)
                          LIMIT 1) END AS suggestion
        FROM used
        WHERE k NOT IN ('public', 'nobody')
          AND NOT EXISTS (SELECT 1 FROM rag.principals p WHERE p.tenant_id = %(t)s AND p.key = used.k)
        GROUP BY k ORDER BY 2 DESC, 1 LIMIT 100""", {"t": tenant_id})
    empty_groups = db.all_rows("""
        SELECT p.id::text, p.key, coalesce(p.display_name, p.key) AS name FROM rag.principals p
        WHERE p.tenant_id = %s AND p.kind = 'group'
          AND NOT EXISTS (SELECT 1 FROM rag.principal_memberships m WHERE m.group_id = p.id)
        ORDER BY p.key""", (tenant_id,))
    no_group = db.all_rows("""
        SELECT u.username, u.role FROM rag.users u
        JOIN rag.principals p ON p.tenant_id = u.tenant_id AND p.key = u.principal_key
        WHERE u.tenant_id = %s AND u.is_active
          AND NOT EXISTS (SELECT 1 FROM rag.principal_memberships m WHERE m.member_id = p.id)
        ORDER BY u.username""", (tenant_id,))
    return {"exposed": exposed, "unknown": unknown, "empty_groups": empty_groups, "no_group": no_group,
            "total": len(exposed) + len(unknown) + len(empty_groups)}


def cloud_level(config: dict | None) -> str:
    privacy = (config or {}).get("privacy") or {}
    if privacy.get("questions_local"):
        return "none"
    return "public" if "internal" in (privacy.get("local_only_classifications") or []) else "public_internal"


CLOUD_LABELS = {"public_internal": "public and internal", "public": "public only", "none": "nothing (all local)"}


def privacy_by_kb(tenant_id: str) -> list[dict]:
    kbs = db.all_rows("""
        SELECT kb.id::text, kb.name, kb.config,
               count(d.id) FILTER (WHERE d.classification = 'public') AS public,
               count(d.id) FILTER (WHERE d.classification = 'internal') AS internal,
               count(d.id) FILTER (WHERE d.classification = 'confidential') AS confidential,
               count(d.id) FILTER (WHERE d.classification = 'restricted') AS restricted
        FROM rag.knowledge_bases kb
        LEFT JOIN rag.documents d ON d.knowledge_base_id = kb.id AND d.status <> 'deleted'
             AND d.source_id NOT IN (SELECT id FROM rag.sources WHERE kind = 'wiki')
        WHERE kb.tenant_id = %s GROUP BY kb.id ORDER BY kb.name""", (tenant_id,))
    answers = {r["kb_id"]: r for r in db.all_rows("""
        SELECT c.knowledge_base_id::text AS kb_id, count(*) AS answers,
               count(*) FILTER (WHERE m.privacy_mode = 'local_only' OR m.model LIKE 'ollama:%%') AS local,
               count(*) FILTER (WHERE m.model NOT LIKE 'ollama:%%' AND coalesce(m.model, 'none') <> 'none') AS cloud_answers,
               coalesce(sum((m.flags->>'withheld')::int), 0) AS withheld,
               count(*) FILTER (WHERE m.flags ? 'dlp') AS masked,
               count(*) FILTER (WHERE m.flags ? 'budget') AS budget
        FROM rag.messages m JOIN rag.conversations c ON c.id = m.conversation_id
        WHERE m.tenant_id = %s AND m.role = 'assistant' AND m.created_at > now() - make_interval(days => %s)
          AND NOT coalesce((c.metadata ->> 'eval')::boolean, false)
        GROUP BY 1""", (tenant_id, DAYS))}
    out = []
    for kb in kbs:
        a = answers.get(kb["id"], {})
        level = cloud_level(kb["config"])
        out.append({**{k: kb[k] for k in ("id", "name", *CLASSES)}, "cloud": level, "cloud_label": CLOUD_LABELS[level],
                    "guard": ((kb["config"] or {}).get("guard") or {}),
                    **{k: a.get(k, 0) for k in ("answers", "local", "cloud_answers", "withheld", "masked", "budget")}})
    return out


def _state(ok: bool, warn: bool = False) -> str:
    return "ok" if ok else ("warn" if warn else "bad")


def owasp_status(tenant_id: str, platform_admin: bool, warnings: dict, kbs: list[dict], counts: dict,
                 pins: list[dict] | None) -> list[dict]:
    """One card per OWASP LLM risk: {id, name, state (ok|warn|bad|info), summary, link}."""
    from . import usage                                   # usage -> gaps -> evals -> answer
    g = guard.status()
    q_mode, d_mode = guard.question_mode(), guard.document_mode()
    checks = db.one("""
        SELECT (SELECT count(*) FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                  JOIN rag.documents d ON d.id = c.document_id JOIN rag.embedding_models m ON m.id = e.model_id
                 WHERE d.tenant_id = %(t)s AND d.classification IN ('confidential', 'restricted')
                   AND m.provider NOT IN ('baai', 'ollama')) AS cloud_vectors_of_confidential,
               (SELECT avg(support_score) FROM rag.messages WHERE tenant_id = %(t)s AND role = 'assistant'
                  AND support_score IS NOT NULL AND created_at > now() - make_interval(days => %(d)s)) AS grounded,
               (SELECT count(*) FILTER (WHERE support_score < 0.5) FROM rag.messages WHERE tenant_id = %(t)s
                  AND role = 'assistant' AND support_score IS NOT NULL
                  AND created_at > now() - make_interval(days => %(d)s)) AS weakly_supported,
               (SELECT count(*) FROM rag.prompt_templates WHERE (tenant_id = %(t)s OR tenant_id IS NULL)
                  AND created_at > now() - make_interval(days => %(d)s)) AS prompts_changed""",
                    {"t": tenant_id, "d": DAYS})
    levels = {lvl: sum(1 for k in kbs if k["cloud"] == lvl) for lvl in CLOUD_LABELS}
    budget = usage.cloud_budget(tenant_id)
    pins_ok = None if pins is None else all(p["ok"] for p in pins)
    exposed = len(warnings["exposed"])
    grounded = checks["grounded"]
    cards = [
        {"id": "LLM01", "name": "Prompt injection", "link": "#passages",
         "state": _state(g["ok"] and d_mode == "quarantine", warn=g["ok"]),
         "summary": f"Guard {'running' if g['ok'] else g.get('status')}. Documents: {d_mode}; questions: {q_mode}. "
                    f"{counts['quarantined']} passage(s) quarantined, {counts['flagged']} to review."},
        {"id": "LLM02", "name": "Sensitive information disclosure", "link": "#warnings",
         "state": _state(exposed == 0 and llm.OPENROUTER_DATA_COLLECTION == "deny"),
         "summary": f"{exposed} confidential or restricted document(s) readable by everyone. Cloud models may see: "
                    + ", ".join(f"{n} KB(s) {CLOUD_LABELS[lvl]}" for lvl, n in levels.items() if n)
                    + f". OpenRouter data collection: {llm.OPENROUTER_DATA_COLLECTION}. Card, bank and ID numbers are masked."},
        {"id": "LLM03", "name": "Supply chain",
         "link": "/" if platform_admin else None,
         "state": "info" if pins_ok is None else _state(pins_ok),
         "summary": ("Local models " + ("match their pinned versions." if pins_ok else "do NOT all match their pins: see the dashboard.")
                     if pins_ok is not None else "Local model versions are checked on the dashboard (platform admins).")
                    + " Scripts and styles are bundled in the image; nothing loads from a CDN."},
        {"id": "LLM04", "name": "Data and model poisoning", "link": "/security?show=flagged#passages",
         "state": _state(counts["flagged"] == 0, warn=True),
         "summary": f"{counts['flagged']} flagged passage(s) await review; until approved they're kept out of wiki pages. "
                    f"{counts['passages'] - counts['scanned']} passage(s) not scanned yet."},
        {"id": "LLM05", "name": "Improper output handling", "link": None,
         "state": _state("img-src 'self'" in security_headers.CSP),
         "summary": "Answers and wiki pages show no images and no links to other sites; a Content-Security-Policy limits "
                    "pages to this site. Spreadsheet SQL is checked and read-only."},
        {"id": "LLM06", "name": "Excessive agency", "link": None, "state": "ok",
         "summary": "The model can't act: it answers, writes one checked read-only SQL query, and compiles wiki pages "
                    "that inherit their sources' permissions."},
        {"id": "LLM07", "name": "System prompt leakage", "link": "/prompts",
         "state": "info",
         "summary": f"Prompts hold no secrets. {checks['prompts_changed']} prompt version(s) changed in the last {DAYS} days; "
                    "review changes on the Prompts page and in Langfuse."},
        {"id": "LLM08", "name": "Vector and embedding weaknesses", "link": None,
         "state": _state(checks["cloud_vectors_of_confidential"] == 0),
         "summary": f"Vectors follow document permissions (row-level security). "
                    f"{checks['cloud_vectors_of_confidential']} cloud-model vector(s) of confidential or restricted passages "
                    "(should be 0)."},
        {"id": "LLM09", "name": "Misinformation", "link": "/usage",
         "state": "info" if grounded is None else _state(float(grounded) >= 0.7, warn=True),
         "summary": ("No checked answers in the last 30 days." if grounded is None else
                     f"Answers are checked against their sources: {float(grounded):.2f} supported on average in the last "
                     f"{DAYS} days; {checks['weakly_supported']} answer(s) under 0.5.")},
        {"id": "LLM10", "name": "Unbounded consumption", "link": "/usage#cost",
         "state": "warn" if budget["budget"] is None else _state(not budget["over"], warn=True),
         "summary": f"{os.environ.get('API_RATE_PER_MINUTE', '30')} requests a minute per user; the gateway allows 20 a "
                    "second per address and 10 sign-ins a minute. Monthly cloud budget: "
                    + ("not set." if budget["budget"] is None else
                       f"${budget['spent']:.2f} of ${budget['budget']:.2f}" + (" (used up: answers are local)." if budget["over"] else "."))},
    ]
    return cards
