"""Usage analytics for the console (change 0010).

Everything is computed live from messages, citations, feedback and retrieval traces: the data is small, so
no rollup table yet. Figures are per tenant, optionally per knowledge base, and per group, never per named
person. Eval-run conversations are left out unless asked for.
"""
from __future__ import annotations

import csv
import io
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from . import db
from .gaps import reasons_for

PERIODS = (7, 30, 90)
SECTIONS = ("daily", "models", "groups", "documents")
UNANSWERED = {"no_sources", "not_covered", "weak"}       # a 👎 is counted on its own, not as unanswered


def _kind(model: str) -> str:
    if not model or model == "none":
        return "none"
    return "local" if model.startswith("ollama:") else "cloud"


def _p(values: list, q: float):
    """Percentile by nearest rank (q in 0..1); median uses the usual definition."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    if q == 0.5:
        return round(statistics.median(values))
    return values[min(len(values) - 1, max(0, round(q * len(values) + 0.5) - 1))]


def _rows(tenant_id: str, days: int, kb_id: str | None, include_eval: bool) -> list[dict]:
    return db.all_rows("""
        SELECT a.id, a.created_at, a.content AS answer, a.model, a.route, a.privacy_mode, a.fallback_reason,
               a.latency_ms, a.first_token_ms, coalesce(a.tokens_in, 0) AS tokens_in,
               coalesce(a.tokens_out, 0) AS tokens_out, a.conversation_id, c.principal_key,
               (SELECT count(*) FROM rag.message_citations mc WHERE mc.message_id = a.id) AS citations,
               EXISTS (SELECT 1 FROM rag.feedback f WHERE f.message_id = a.id AND f.rating < 0) AS thumbs_down,
               EXISTS (SELECT 1 FROM rag.feedback f WHERE f.message_id = a.id AND f.rating > 0) AS thumbs_up,
               (SELECT max((x ->> 'rerank_score')::float) FROM rag.retrieval_traces t,
                       jsonb_array_elements(t.candidates) x WHERE t.message_id = a.id) AS best_rerank,
               -- a follow-up: the conversation already had a user message before this answer's question
               (SELECT count(*) FROM rag.messages u WHERE u.conversation_id = a.conversation_id
                  AND u.role = 'user' AND u.created_at <= a.created_at) > 1 AS follow_up
        FROM rag.messages a JOIN rag.conversations c ON c.id = a.conversation_id
        WHERE a.role = 'assistant' AND a.tenant_id = %(t)s
          AND a.created_at > now() - make_interval(days => %(d)s)
          AND (%(kb)s::uuid IS NULL OR c.knowledge_base_id = %(kb)s::uuid)
          AND (%(ev)s OR NOT coalesce((c.metadata ->> 'eval')::boolean, false))
        ORDER BY a.created_at""", {"t": tenant_id, "d": days, "kb": kb_id, "ev": include_eval})


def prices() -> dict[str, dict]:
    return {r["model"]: r for r in db.all_rows("SELECT * FROM rag.model_prices ORDER BY model")}


def _cost(model: str, tokens_in: int, tokens_out: int, price_table: dict):
    kind = _kind(model)
    if kind != "cloud":
        return 0.0
    p = price_table.get(model)
    if not p:
        return None
    return tokens_in / 1e6 * float(p["input_per_million"]) + tokens_out / 1e6 * float(p["output_per_million"])


def report(tenant_id: str, days: int = 30, kb_id: str | None = None, include_eval: bool = False) -> dict:
    rows = _rows(tenant_id, days, kb_id, include_eval)
    price_table = prices()
    n = len(rows)
    for r in rows:
        r["unanswered"] = r["route"] != "blocked" and bool(UNANSWERED & set(reasons_for(r)))
        r["cost"] = _cost(r["model"], r["tokens_in"], r["tokens_out"], price_table)

    # activity, per day (every day of the period, including quiet ones)
    today = datetime.now(timezone.utc).date()
    per_day = {today - timedelta(days=i): {"questions": 0, "people": set(), "cost": 0.0} for i in range(days)}
    for r in rows:
        d = per_day.get(r["created_at"].astimezone(timezone.utc).date())
        if d is not None:
            d["questions"] += 1
            d["people"].add(r["principal_key"])
            d["cost"] += r["cost"] or 0
    daily = [{"date": day, "questions": v["questions"], "people": len(v["people"]), "cost": round(v["cost"], 4)}
             for day, v in sorted(per_day.items())]
    activity = {"questions": n, "conversations": len({r["conversation_id"] for r in rows}),
                "people": len({r["principal_key"] for r in rows}),
                "follow_up_rate": round(sum(r["follow_up"] for r in rows) / n, 3) if n else 0}

    blocked = sum(r["route"] == "blocked" for r in rows)
    unanswered = sum(r["unanswered"] for r in rows)
    quality = {"answered": n - unanswered - blocked, "unanswered": unanswered, "blocked": blocked,
               "thumbs_up": sum(r["thumbs_up"] for r in rows), "thumbs_down": sum(r["thumbs_down"] for r in rows),
               "cached": sum(r["route"] == "cache" for r in rows)}
    rated = quality["thumbs_up"] + quality["thumbs_down"]
    quality["thumbs_up_rate"] = round(quality["thumbs_up"] / rated, 3) if rated else None
    quality["cached_share"] = round(quality["cached"] / n, 3) if n else 0

    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"] or "none"].append(r)
    models = []
    for model, rs in sorted(by_model.items(), key=lambda kv: -len(kv[1])):
        tin, tout = sum(r["tokens_in"] for r in rs), sum(r["tokens_out"] for r in rs)
        cost = _cost(model, tin, tout, price_table)
        models.append({"model": model, "kind": _kind(model), "answers": len(rs), "share": round(len(rs) / n, 3),
                       "p50_ms": _p([r["latency_ms"] for r in rs], .5), "p90_ms": _p([r["latency_ms"] for r in rs], .9),
                       "first_word_p50_ms": _p([r["first_token_ms"] for r in rs], .5),
                       "tokens_in": tin, "tokens_out": tout, "cost": None if cost is None else round(cost, 4),
                       "price_set": model in price_table,
                       "fallbacks": sum(bool(r["fallback_reason"]) for r in rs),
                       "private": sum(r["privacy_mode"] == "local_only" for r in rs)})
    fallback_reasons = Counter((r["fallback_reason"] or "")[:80] for r in rows if r["fallback_reason"]).most_common(5)
    speed = {"p50_ms": _p([r["latency_ms"] for r in rows], .5), "p90_ms": _p([r["latency_ms"] for r in rows], .9),
             "first_word_p50_ms": _p([r["first_token_ms"] for r in rows], .5)}

    # people, per group (direct memberships); never per person
    keys = sorted({r["principal_key"] for r in rows})
    member_of = defaultdict(list)
    for m in db.all_rows("""SELECT u.key AS member, g.key AS grp FROM rag.principal_memberships pm
                            JOIN rag.principals u ON u.id = pm.member_id JOIN rag.principals g ON g.id = pm.group_id
                            WHERE pm.tenant_id = %s AND u.key = ANY(%s)""", (tenant_id, keys)):
        member_of[m["member"]].append(m["grp"])
    grp = defaultdict(lambda: {"questions": 0, "people": set(), "unanswered": 0, "cost": 0.0})
    for r in rows:
        for g in member_of.get(r["principal_key"]) or ["(no group)"]:
            grp[g]["questions"] += 1
            grp[g]["people"].add(r["principal_key"])
            grp[g]["unanswered"] += r["unanswered"]
            grp[g]["cost"] += r["cost"] or 0
    groups = [{"group": g, "questions": v["questions"], "people": len(v["people"]), "unanswered": v["unanswered"],
               "cost": round(v["cost"], 4)} for g, v in sorted(grp.items(), key=lambda kv: -kv[1]["questions"])]

    content = _content(tenant_id, [r["id"] for r in rows], kb_id)
    cost_total = round(sum(r["cost"] or 0 for r in rows), 4)
    return {"days": days, "activity": activity, "daily": daily, "quality": quality, "speed": speed,
            "models": models, "fallback_reasons": fallback_reasons,
            "private_share": round(sum(r["privacy_mode"] == "local_only" for r in rows) / n, 3) if n else 0,
            "groups": groups, "cost_total": cost_total,
            "unpriced": [m["model"] for m in models if m["kind"] == "cloud" and not m["price_set"]],
            **content}


def _content(tenant_id: str, message_ids: list, kb_id: str | None) -> dict:
    cited = db.all_rows("""
        SELECT d.id::text, coalesce(d.title, d.external_id) AS name, count(DISTINCT mc.message_id) AS answers
        FROM rag.message_citations mc JOIN rag.chunks ch ON ch.id = mc.chunk_id JOIN rag.documents d ON d.id = ch.document_id
        WHERE mc.message_id = ANY(%s) GROUP BY d.id, d.title, d.external_id ORDER BY answers DESC, name LIMIT 15""",
        (message_ids,))
    never = db.all_rows("""
        SELECT coalesce(d.title, d.external_id) AS name FROM rag.documents d JOIN rag.sources s ON s.id = d.source_id
        WHERE d.tenant_id = %(t)s AND d.status = 'active' AND s.kind <> 'wiki'
          AND (%(kb)s::uuid IS NULL OR d.knowledge_base_id = %(kb)s::uuid)
          AND NOT EXISTS (SELECT 1 FROM rag.message_citations mc JOIN rag.chunks ch ON ch.id = mc.chunk_id
                          WHERE ch.document_id = d.id AND mc.message_id = ANY(%(m)s))
        ORDER BY 1""", {"t": tenant_id, "kb": kb_id, "m": message_ids})
    topics = db.all_rows("""
        SELECT e.canonical_name AS name, count(DISTINCT mc.message_id) AS answers
        FROM rag.message_citations mc JOIN rag.entity_mentions em ON em.chunk_id = mc.chunk_id
        JOIN rag.entities e ON e.id = em.entity_id
        WHERE mc.message_id = ANY(%s) GROUP BY e.id, e.canonical_name ORDER BY answers DESC, e.canonical_name LIMIT 10""", (message_ids,))
    return {"documents": cited, "never_cited": len(never), "never_cited_names": [r["name"] for r in never[:20]],
            "topics": topics}


def csv_section(rep: dict, section: str) -> str:
    """One section of a report as CSV text."""
    rows = {"daily": rep["daily"], "groups": rep["groups"], "documents": rep["documents"],
            "models": [{k: m[k] for k in ("model", "kind", "answers", "share", "p50_ms", "p90_ms", "first_word_p50_ms",
                                          "tokens_in", "tokens_out", "cost", "fallbacks", "private")}
                       for m in rep["models"]]}[section]
    out = io.StringIO()
    if rows:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    else:
        out.write({"daily": "date,questions,people,cost", "groups": "group,questions,people,unanswered,cost",
                   "documents": "id,name,answers",
                   "models": "model,kind,answers,share,p50_ms,p90_ms,first_word_p50_ms,tokens_in,tokens_out,cost,"
                             "fallbacks,private"}[section] + "\n")
    return out.getvalue()


def set_price(model: str, input_per_million: float, output_per_million: float, actor: str | None) -> None:
    if input_per_million < 0 or output_per_million < 0:
        raise ValueError("Prices can't be negative.")
    model = (model or "").strip()
    if not model or len(model) > 200:
        raise ValueError("Give the model as it appears in the table, for example gemini:gemini-3.5-flash.")
    from psycopg.types.json import Jsonb
    with db.tx() as conn:
        conn.execute("""INSERT INTO rag.model_prices (model, input_per_million, output_per_million, updated_by)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (model) DO UPDATE SET input_per_million = EXCLUDED.input_per_million,
                          output_per_million = EXCLUDED.output_per_million, updated_by = EXCLUDED.updated_by,
                          updated_at = now()""", (model, input_per_million, output_per_million, actor))
        conn.execute("SELECT rag.audit_event(NULL, 'price', 'model_price', %s, %s)",
                     (model, Jsonb({"input_per_million": input_per_million, "output_per_million": output_per_million})))


def cloud_budget(tenant_id: str) -> dict:
    """This month's estimated cloud spend against the tenant's budget (change 0018):
    {budget, spent, percent, over}; budget is None when no budget is set."""
    row = db.one("SELECT * FROM rag.tenant_cloud_budget(%s)", (tenant_id,)) or {}
    budget = float(row["budget_usd"]) if row.get("budget_usd") is not None else None
    spent = float(row.get("spent_usd") or 0)
    percent = round(spent / budget * 100) if budget else None
    return {"budget": budget, "spent": round(spent, 4), "percent": percent,
            "over": budget is not None and spent >= budget}
