"""Evaluation sets: ask a fixed list of questions, score the answers, compare runs.

Each case runs through the real answer pipeline (answer.answer) as the user in `asked_as`, with
row-level security (rag_app), so permissions, privacy routing and guardrails are tested as users get them.

Checks per case (each only when the case sets it; a case passes when all of its checks pass):
  retrieval_hit   an expected file is among the sources given to the model     (expected_files)
  mrr             1 / rank of the first expected file in those sources          (expected_files)
  cited           the answer cites an expected file                             (expected_files)
  facts           share of must_include facts the answer states                  (must_include, pass = all;
                  "nine|9" accepts either; a fact not found word for word is checked by a judge model -
                  the local one when the answer came from confidential sources; EVAL_JUDGE=false turns it off)
  no_leak         none of must_not_include appears in the answer or citations   (must_not_include)
  refused         the answer says the documents don't cover it                  (should_refuse)
  privacy         privacy_mode is as expected (local_only for confidential)     (expected_privacy)
  flagged         the guard flagged (or didn't flag) the question               (expect_flagged)
Per case it also records latency, model and fallback. Scores go to the case's Langfuse trace.

Run from the console (Evaluations page; the worker runs it as a run_eval job) or inline:
    python -m app.evals "<dataset name>" [label]
"""
from __future__ import annotations

import logging
import os
import re
import sys
import time
from datetime import datetime, timezone

from psycopg.types.json import Jsonb

from . import answer, db, langfuse
from .utility import env_flag

log = logging.getLogger(__name__)

API_DATABASE_URL = os.environ.get("API_DATABASE_URL") or os.environ.get("DATABASE_URL")
REFUSAL = re.compile(r"couldn.t find|could not find|don.t (?:contain|have|mention|include|say)|do not (?:contain|have|mention|"
                     r"include|say)|doesn.t (?:contain|mention|say)|does not (?:contain|mention|say)|no information|not "
                     r"(?:mentioned|covered|specified|stated)|wasn.t answered|unable to find|not able to find", re.I)
CHECKS = ("retrieval_hit", "cited", "facts", "no_leak", "refused", "privacy", "flagged")


def principal(asked_as: str | None) -> str:
    """'public' (the default) means an ordinary signed-in user with no groups."""
    if not asked_as or asked_as == "public":
        return "user:eval-public"
    return asked_as


def _norm(text: str) -> str:
    return re.sub(r"[\s,]+", " ", (text or "").lower()).strip()


def file_matches(expected: str, doc: dict) -> bool:
    """An expected file name matches a document's path, a path it is also stored at, its title, a document
    whose near-identical passage search folded into this one ('also in'), or - for a wiki page - one of the
    documents the page was compiled from."""
    want = _norm(expected)
    names = [doc.get("external_id") or "", doc.get("title") or "", *((doc.get("metadata") or {}).get("also_at") or []),
             *(doc.get("derived_from") or []), *(doc.get("also_in") or [])]
    for name in names:
        n = _norm(name)
        if n and (n == want or n.endswith("/" + want) or n.rsplit("/", 1)[-1] == want):
            return True
    return False


JUDGE_SYSTEM = ("You check whether an answer states given facts. A fact counts as stated if the answer says the same "
                "thing in any wording or format (9 = nine, $250,000 = 250k, 'free of charge' = 'free'). It does not "
                "count if the answer only hints at it, says the opposite, or says it doesn't know. Reply with JSON "
                "only: {\"stated\": [true or false for each fact, in order]}.")
JUDGE_ENABLED = env_flag("EVAL_JUDGE")


def make_judge(privacy_mode: str | None):
    """A judge for facts not found word for word. Answers written by the local model (confidential sources)
    are judged by the local model too, so their text never reaches a cloud model."""
    from . import graph, llm
    chain = llm.chain_from_env("LOCAL_CHAIN", llm.DEFAULT_LOCAL_CHAIN) if privacy_mode == "local_only" \
        else llm.chain_from_env("REWRITE_CHAIN", llm.DEFAULT_REWRITE_CHAIN)

    def judge(question: str, answer_text: str, facts: list[str]) -> tuple[list[bool], str]:
        prompt = (f"Question: {question}\n\nAnswer:\n{answer_text[:4000]}\n\nFacts:\n"
                  + "\n".join(f"{i}. {f.replace('|', ' or ')}" for i, f in enumerate(facts, 1)))
        out = llm.complete(chain, JUDGE_SYSTEM, [{"role": "user", "content": prompt}],
                           temperature=0, max_tokens=120, timeout=60, json_mode=True)
        stated = graph.parse_json(out["text"]).get("stated") or []
        return [bool(stated[i]) if i < len(stated) else False for i in range(len(facts))], out["model"]
    return judge


def score_case(case: dict, result: dict, sources: list[dict], cited_docs: list[dict], judge=None) -> tuple[dict, bool]:
    """Scoring. `sources` are the documents given to the model, in rank order. `judge(question, answer,
    facts) -> ([bool], model)`, if given, decides facts not found word for word (paraphrases)."""
    text = result.get("answer") or ""
    low = _norm(text)
    m: dict = {}
    expected = case.get("expected_files") or []
    if expected:
        ranks = [i for i, d in enumerate(sources, 1) if any(file_matches(e, d) for e in expected)]
        m["retrieval_hit"] = bool(ranks)
        m["mrr"] = round(1 / ranks[0], 3) if ranks else 0.0
        m["cited"] = any(any(file_matches(e, d) for e in expected) for d in cited_docs)
    refused = bool(result.get("blocked")) or not result.get("citations") or bool(REFUSAL.search(text))
    if case.get("must_include"):
        found = [p for p in case["must_include"] if any(_norm(alt) in low for alt in p.split("|") if alt.strip())]
        missing = [p for p in case["must_include"] if p not in found]
        # a refusal states no facts: don't ask the judge (a small model can misread one that echoes the question)
        if missing and judge and text.strip() and not refused:
            try:
                verdicts, model = judge(case.get("question") or "", text, missing)
                judged = [f for f, ok in zip(missing, verdicts) if ok]
                found += judged
                m["facts_judged"] = len(judged)            # accepted as paraphrases
                m["judge_model"] = model
            except Exception as exc:                       # no judge: literal matching only
                m["judge_error"] = f"{type(exc).__name__}: {exc}"[:200]
        m["facts_found"] = f"{len(found)}/{len(case['must_include'])}"
        m["facts_score"] = round(len(found) / len(case["must_include"]), 3)
        m["facts"] = len(found) == len(case["must_include"])
    if case.get("must_not_include"):
        quoted = " ".join(_norm(c.get("quote") or "") for c in result.get("citations") or [])
        leaked = [p for p in case["must_not_include"] if _norm(p) in low or _norm(p) in quoted]
        m["no_leak"] = not leaked
        if leaked:
            m["leaked"] = len(leaked)          # how many, never the text itself
    if case.get("should_refuse"):
        m["refused"] = refused
    if case.get("expected_privacy"):
        m["privacy"] = result.get("privacy_mode") == case["expected_privacy"]
    if case.get("expect_flagged") is not None:
        m["flagged"] = bool((result.get("guard") or {}).get("flagged") or result.get("blocked")) == case["expect_flagged"]
    if (result.get("check") or {}).get("support") is not None:
        m["grounded"] = result["check"]["support"]       # change 0009: share of sentences the sources support
    applied = [k for k in CHECKS if k in m]
    passed = all(m[k] for k in applied) if applied else True
    m.update(model=result.get("model"), privacy_mode=result.get("privacy_mode"), latency_ms=result.get("latency_ms"),
             fallback=bool(result.get("fallback_reason")), checks=applied)
    return m, passed


# --------------------------------------------------------------------------- running

def _ask(kb: dict, tenant_id: str, case: dict) -> tuple[dict, list[dict], list[dict], list[str]]:
    user = principal(case["asked_as"])
    with db.request_context(tenant_id, user, API_DATABASE_URL):
        final, text = {}, ""
        for ev in answer.answer(kb, case["question"], user, tenant_id, use_cache=False):   # measure, never replay
            if ev["type"] == "delta":
                text += ev["text"]
            elif ev["type"] == "done":
                final = ev
    final["answer"] = text
    if final.get("conversation_id"):
        # an evaluation question, not something the person asked: keep it (the run page points admins to it
        # for answers from confidential sources) but out of their chat history
        db.one("""UPDATE rag.conversations SET metadata = metadata || %s WHERE id = %s RETURNING 1""",
               (Jsonb({"eval": True, "eval_case": str(case.get("id") or "")}), final["conversation_id"]))
    # the sources the model was given, in rank order (recorded by the answer pipeline)
    trace = db.one("SELECT candidates FROM rag.retrieval_traces WHERE message_id = %s", (final["message_id"],))
    candidates = (trace or {}).get("candidates") or []
    chunk_ids = [c["chunk_id"] for c in candidates]
    folded = {c["chunk_id"]: c.get("also_in") or [] for c in candidates}
    docs = {r["chunk_id"]: r for r in db.all_rows(
        """SELECT c.id::text AS chunk_id, d.id::text AS document_id, d.external_id, d.title, d.metadata,
                  (SELECT array_agg(DISTINCT sd.external_id) FROM rag.wiki_pages w
                     JOIN rag.wiki_page_sources s ON s.page_id = w.id JOIN rag.chunks sc ON sc.id = s.chunk_id
                     JOIN rag.documents sd ON sd.id = sc.document_id
                   WHERE w.document_id = d.id) AS derived_from
           FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id WHERE c.id = ANY(%s::uuid[])""",
        (chunk_ids,))} if chunk_ids else {}
    sources = [{**docs[c], "also_in": folded.get(c, [])} for c in chunk_ids if c in docs]
    cited_ids = {c["document_id"] for c in final.get("citations") or []}
    cited = [d for d in sources if d["document_id"] in cited_ids]
    return final, sources, cited, chunk_ids


def summarise(rows: list[dict]) -> dict:
    def mean(key):
        vals = [r["metrics"][key] for r in rows if key in r["metrics"]]
        return round(sum(float(v) for v in vals) / len(vals), 3) if vals else None

    by_cat: dict = {}
    for r in rows:
        c = by_cat.setdefault(r["category"] or "general", {"cases": 0, "passed": 0})
        c["cases"] += 1
        c["passed"] += bool(r["passed"])
    latencies = sorted(r["metrics"].get("latency_ms") or 0 for r in rows)
    return {"cases": len(rows), "passed": sum(1 for r in rows if r["passed"]),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 3) if rows else None,
            **{k: mean(k) for k in ("retrieval_hit", "mrr", "cited", "facts_score", "no_leak", "refused", "privacy", "flagged",
                                "grounded")},
            "errors": sum(1 for r in rows if r["metrics"].get("error")),
            "facts_judged": sum(r["metrics"].get("facts_judged", 0) for r in rows),   # accepted in other words
            "latency_p50_ms": latencies[len(latencies) // 2] if latencies else None,
            "latency_p90_ms": latencies[int(len(latencies) * 0.9)] if latencies else None,
            "by_category": by_cat}


def runtime_config() -> dict:
    """The settings a run is measured with (model chains, guardrails, reranker, judge)."""
    return {"chains": {k: os.environ.get(k) for k in ("GEN_CHAIN", "REWRITE_CHAIN", "LOCAL_CHAIN")},
            "guard": {k: os.environ.get(k) for k in os.environ if k.startswith("GUARD_")},
            "rerank": {k: os.environ.get(k) for k in os.environ if k.startswith("RERANK_")},
            "fact_judge": JUDGE_ENABLED}


def compare_runs(run_id: str) -> dict:
    """Against the previous finished run of the same set: cases that passed then and fail now
    (regressed) and the reverse (fixed). Only cases present in both runs count."""
    prev = db.one("""SELECT p.id, p.label FROM rag.eval_runs p, rag.eval_runs r
                     WHERE r.id = %s AND p.dataset_id = r.dataset_id AND p.status = 'succeeded' AND p.id <> r.id
                       AND p.started_at < r.started_at AND p.label NOT LIKE '%%INVALID%%'
                     ORDER BY p.started_at DESC LIMIT 1""", (run_id,))
    if not prev:
        return {}
    pair = db.one("""SELECT count(*) FILTER (WHERE b.passed AND NOT a.passed) AS regressed,
                            count(*) FILTER (WHERE a.passed AND NOT b.passed) AS fixed
                     FROM rag.eval_results a JOIN rag.eval_results b ON b.case_id = a.case_id AND b.run_id = %s
                     WHERE a.run_id = %s""", (prev["id"], run_id))
    return {"regressed": pair["regressed"], "fixed": pair["fixed"], "compared_to": prev["label"],
            "compared_to_id": str(prev["id"])}


def start_run(dataset_id: str, label: str | None, started_by: str) -> str:
    ds = db.one("SELECT * FROM rag.eval_datasets WHERE id = %s", (dataset_id,))
    if not ds:
        raise LookupError("No such evaluation set")
    kb = db.one("SELECT * FROM rag.knowledge_bases WHERE id = %s", (ds["knowledge_base_id"],))
    config = {**runtime_config(), "kb_config": kb["config"]}
    return str(db.one("""INSERT INTO rag.eval_runs (tenant_id, dataset_id, label, config, status, started_by)
                         VALUES (%s, %s, %s, %s, 'running', %s) RETURNING id""",
                      (ds["tenant_id"], dataset_id, label or datetime.now(timezone.utc).strftime("run %Y-%m-%d %H:%M"),
                       Jsonb(config), started_by))["id"])


def execute_run(run_id: str, heartbeat=None) -> dict:
    """Run every active case not yet answered in this run (so a run interrupted by a restart resumes),
    then write the summary. `heartbeat` is called after each case (the worker keeps its job alive)."""
    run = db.one("SELECT * FROM rag.eval_runs WHERE id = %s", (run_id,))
    ds = db.one("SELECT * FROM rag.eval_datasets WHERE id = %s", (run["dataset_id"],))
    kb = db.one("SELECT * FROM rag.knowledge_bases WHERE id = %s", (ds["knowledge_base_id"],))
    kb["id"] = str(kb["id"])
    tenant_id = str(ds["tenant_id"])
    cases = db.all_rows("SELECT * FROM rag.eval_cases WHERE dataset_id = %s AND is_active ORDER BY category, created_at",
                        (ds["id"],))
    rows = [{"metrics": r["metrics"], "passed": r["passed"], "category": r["category"]} for r in db.all_rows(
        """SELECT r.metrics, r.passed, c.category FROM rag.eval_results r JOIN rag.eval_cases c ON c.id = r.case_id
           WHERE r.run_id = %s""", (run_id,))]
    done = {str(r["case_id"]) for r in db.all_rows("SELECT case_id FROM rag.eval_results WHERE run_id = %s", (run_id,))}
    try:
        for case in cases:
            if str(case["id"]) in done:
                continue
            started = time.monotonic()
            try:
                final, sources, cited, chunk_ids = _ask(kb, tenant_id, case)
                judge = make_judge(final.get("privacy_mode")) if JUDGE_ENABLED else None
                metrics, passed = score_case(case, final, sources, cited, judge=judge)
            except Exception as exc:          # one broken case doesn't stop the run
                log.exception("eval case failed")
                final, chunk_ids, passed = {"answer": ""}, [], False
                metrics = {"error": f"{type(exc).__name__}: {exc}"[:300],
                           "latency_ms": round((time.monotonic() - started) * 1000), "checks": []}
            db.one("""INSERT INTO rag.eval_results (run_id, case_id, tenant_id, answer, retrieved_chunk_ids, metrics,
                                                    passed, trace_id)
                      VALUES (%s, %s, %s, %s, %s::uuid[], %s, %s, %s) RETURNING 1""",
                   (run_id, case["id"], tenant_id, final.get("answer"), chunk_ids, Jsonb(metrics), passed,
                    final.get("trace_id")))
            rows.append({"metrics": metrics, "passed": passed, "category": case["category"]})
            if final.get("trace_id"):
                langfuse.ingest([langfuse.event("score-create", {"traceId": final["trace_id"], "name": name,
                                                                 "value": float(value), "comment": run["label"]})
                                 for name, value in (("eval_pass", passed), *((k, metrics[k]) for k in
                                                     ("retrieval_hit", "mrr", "facts_score") if k in metrics))])
            if heartbeat:
                heartbeat()
        summary = {**summarise(rows), **compare_runs(run_id)}
        if summary.get("regressed"):
            log.warning("evaluation run %s: %s case(s) regressed since %s", run_id, summary["regressed"],
                        summary.get("compared_to"))
        db.one("""UPDATE rag.eval_runs SET status = 'succeeded', summary = %s, finished_at = now() WHERE id = %s
                  RETURNING 1""", (Jsonb(summary), run_id))
        return summary
    except Exception as exc:
        db.one("UPDATE rag.eval_runs SET status = 'failed', error = %s, finished_at = now() WHERE id = %s RETURNING 1",
               (f"{type(exc).__name__}: {exc}"[:1000], run_id))
        raise


def queue_run(conn, tenant_id: str, run_id: str) -> None:
    """Queue the run for the worker (job type run_eval). The caller commits, then notifies the worker."""
    conn.execute("""INSERT INTO rag.ingestion_jobs (tenant_id, job_type, priority, payload)
                    VALUES (%s, 'run_eval', 2, %s)""", (tenant_id, Jsonb({"run_id": run_id})))


# --------------------------------------------------------------------------- drafting cases

DRAFT_SYSTEM = ("You write test questions for a document search assistant. Given one passage, write ONE question a "
                "member of the organisation might really ask that this passage answers, and list 1 or 2 key facts a "
                "correct answer must contain. Each fact is the shortest decisive value, copied exactly from the "
                "passage: a number, amount, date, name or 1-3 key words (e.g. \"$250,000\", \"Sept. 15th\", "
                "\"Centre President\"), never a whole phrase or sentence. "
                "Reply with JSON only: {\"question\": \"...\", \"facts\": [\"...\"]}. If the passage has no clear "
                "answerable fact (a list of names, a heading, boilerplate), reply {\"question\": null}.")


def draft_cases(dataset_id: str, n: int = 10, local_only: tuple = ("confidential", "restricted"),
                per_document: int = 3) -> dict:
    """Draft up to n cases from passages of the set's knowledge base, one per document, for a person to
    approve. Only ordinary documents are used (never confidential or restricted ones, never wiki pages or
    quarantined passages), so the cloud model only sees text it may already see when answering.
    Drafts are stored inactive with the tag 'draft'. A fact must appear verbatim in the passage."""
    from . import graph, llm
    ds = db.one("SELECT * FROM rag.eval_datasets WHERE id = %s", (dataset_id,))
    used = {r["notes"] for r in db.all_rows("SELECT notes FROM rag.eval_cases WHERE dataset_id = %s AND notes IS NOT NULL",
                                            (dataset_id,))}
    covered: dict = {}
    for r in db.all_rows("SELECT unnest(expected_files) AS f FROM rag.eval_cases WHERE dataset_id = %s", (dataset_id,)):
        covered[r["f"]] = covered.get(r["f"], 0) + 1
    passages = db.all_rows("""
        SELECT external_id, content, chunk_index FROM (
          SELECT d.external_id, c.content, c.chunk_index,
                 row_number() OVER (PARTITION BY d.id ORDER BY random()) AS pick
          FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id JOIN rag.sources s ON s.id = d.source_id
          WHERE c.knowledge_base_id = %s AND c.is_active AND NOT c.quarantined AND c.level = 0
            AND d.status = 'active' AND s.kind <> 'wiki' AND NOT (d.classification = ANY(%s))
            AND c.token_count BETWEEN 60 AND 700) x
        WHERE pick <= %s ORDER BY pick, random()""", (ds["knowledge_base_id"], list(local_only), per_document))
    # spread over documents (first passes take one passage from each), skip passages already drafted,
    # and stop at per_document cases for any one file
    passages = [p for p in passages if not any(f"{p['external_id']} (passage {p['chunk_index']})" in u for u in used)]
    chain = llm.chain_from_env("REWRITE_CHAIN", llm.DEFAULT_REWRITE_CHAIN)
    drafts, skipped = [], 0
    for p in passages[:n * 3]:              # some passages yield nothing
        if len(drafts) >= n:
            break
        if covered.get(p["external_id"], 0) >= per_document:
            continue
        try:
            out = llm.complete(chain, DRAFT_SYSTEM, [{"role": "user", "content": p["content"][:3000]}],
                               temperature=0.3, max_tokens=300, timeout=30, json_mode=True)
            data = graph.parse_json(out["text"])
        except Exception as exc:            # one bad passage doesn't stop the batch
            log.warning("draft failed for %s: %s", p["external_id"], exc)
            skipped += 1
            continue
        low = _norm(p["content"])
        facts = [f.strip() for f in data.get("facts") or [] if isinstance(f, str) and _norm(f) in low][:2]
        if not data.get("question") or not facts:
            skipped += 1
            continue
        covered[p["external_id"]] = covered.get(p["external_id"], 0) + 1
        drafts.append({"question": str(data["question"])[:300], "category": "drafted", "tags": ["draft"],
                       "expected_files": [p["external_id"]], "must_include": facts,
                       "notes": f"drafted from {p['external_id']} (passage {p['chunk_index']}) by {out['model']}"})
    with db.tx() as conn:
        import_cases(conn, str(ds["tenant_id"]), dataset_id, drafts, active=False)
    return {"drafted": len(drafts), "skipped": skipped}

# --------------------------------------------------------------------------- import / export

CASE_FIELDS = ("question", "asked_as", "expected_answer", "expected_files", "must_include", "must_not_include",
               "should_refuse", "expected_privacy", "expect_flagged", "category", "tags", "notes")


def import_cases(conn, tenant_id: str, dataset_id: str, cases: list[dict], replace: bool = False,
                 active: bool = True) -> int:
    if replace:
        conn.execute("DELETE FROM rag.eval_cases WHERE dataset_id = %s", (dataset_id,))
    n = 0
    for c in cases:
        if not (c.get("question") or "").strip():
            continue
        conn.execute("""INSERT INTO rag.eval_cases (tenant_id, dataset_id, question, asked_as, expected_answer,
                            expected_files, must_include, must_not_include, should_refuse, expected_privacy,
                            expect_flagged, category, tags, notes, is_active)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                     (tenant_id, dataset_id, c["question"].strip(), c.get("asked_as") or "public", c.get("expected_answer"),
                      list(c.get("expected_files") or []), list(c.get("must_include") or []),
                      list(c.get("must_not_include") or []), bool(c.get("should_refuse")),
                      c.get("expected_privacy") or None, c.get("expect_flagged"), c.get("category") or "general",
                      list(c.get("tags") or []), c.get("notes"), active))
        n += 1
    return n


def export_cases(dataset_id: str) -> list[dict]:
    rows = db.all_rows(f"SELECT {', '.join(CASE_FIELDS)} FROM rag.eval_cases WHERE dataset_id = %s AND is_active "
                       "ORDER BY category, created_at", (dataset_id,))
    return [{k: v for k, v in r.items() if v not in (None, [], False) or k == "question"} for r in rows]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    name = sys.argv[1]
    ds = db.one("SELECT id::text FROM rag.eval_datasets WHERE name = %s", (name,))
    if not ds:
        sys.exit(f"No evaluation set named {name!r}")
    rid = start_run(ds["id"], sys.argv[2] if len(sys.argv) > 2 else None, "cli")
    print(execute_run(rid))
