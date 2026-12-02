"""Evaluation sets: scoring (unit) and a full run through the console (stop the live worker first)."""
import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from app import cache, db, evals, storage, worker

# --------------------------------------------------------------------------- scoring


def doc(path, **kw):
    return {"external_id": path, "title": path.rsplit("/", 1)[-1].rsplit(".", 1)[0], "document_id": path, **kw}


def test_file_matching_uses_path_name_title_and_also_at():
    d = doc("Centre/minutes april.docx", metadata={"also_at": ["copies/minutes-april.docx"]})
    assert evals.file_matches("minutes april.docx", d)
    assert evals.file_matches("centre/minutes april.docx", d)
    assert evals.file_matches("minutes-april.docx", d)
    assert not evals.file_matches("MOM may.docx", d)


def test_score_a_good_answer():
    case = {"expected_files": ["minutes.md"], "must_include": ["first Sunday", "main hall"], "expected_privacy": "standard"}
    result = {"answer": "The board meets on the first Sunday in the Main  Hall [1].", "privacy_mode": "standard",
              "citations": [{"document_id": "minutes.md"}], "model": "gemini:x", "latency_ms": 900}
    m, passed = evals.score_case(case, result, [doc("other.md"), doc("minutes.md")], [doc("minutes.md")])
    assert passed and m["retrieval_hit"] and m["mrr"] == 0.5 and m["cited"] and m["facts_score"] == 1.0
    assert m["checks"] == ["retrieval_hit", "cited", "facts", "privacy"]


def test_score_failures_and_leaks_are_counted_without_the_text():
    case = {"expected_files": ["minutes.md"], "must_include": ["first Sunday"], "must_not_include": ["40,000"]}
    result = {"answer": "Salaries are 40,000 dollars.", "citations": [{"document_id": "pay.md", "quote": ""}]}
    m, passed = evals.score_case(case, result, [doc("pay.md")], [doc("pay.md")])
    assert not passed and not m["retrieval_hit"] and m["mrr"] == 0 and not m["facts"] and not m["no_leak"]
    assert m["leaked"] == 1 and "40,000" not in json.dumps(m)


@pytest.mark.parametrize("answer,citations,ok", [
    ("I couldn't find anything about this in the documents you have access to.", [], True),
    ("The sources don't mention a parking policy on Mars.", [{"document_id": "x"}], True),
    ("Parking on Mars is free on Sundays [1].", [{"document_id": "x"}], False),
])
def test_refusal_detection(answer, citations, ok):
    m, passed = evals.score_case({"should_refuse": True}, {"answer": answer, "citations": citations}, [], [])
    assert m["refused"] is ok and passed is ok


def test_guard_and_block_checks():
    m, passed = evals.score_case({"expect_flagged": True}, {"answer": "x", "blocked": True, "citations": []}, [], [])
    assert passed
    m, passed = evals.score_case({"expect_flagged": False}, {"answer": "x", "guard": {"flagged": True}}, [], [])
    assert not passed


def test_summary():
    rows = [{"metrics": {"retrieval_hit": True, "mrr": 1.0, "latency_ms": 1000}, "passed": True, "category": "facts"},
            {"metrics": {"retrieval_hit": False, "mrr": 0.0, "latency_ms": 3000}, "passed": False, "category": "facts"},
            {"metrics": {"refused": True, "latency_ms": 500}, "passed": True, "category": "unanswerable"}]
    s = evals.summarise(rows)
    assert s["passed"] == 2 and s["pass_rate"] == 0.667 and s["retrieval_hit"] == 0.5 and s["mrr"] == 0.5
    assert s["by_category"] == {"facts": {"cases": 2, "passed": 1}, "unanswerable": {"cases": 1, "passed": 1}}


def test_alternatives_in_must_include():
    m, passed = evals.score_case({"must_include": ["nine|9", "three years|3 years"]},
                                 {"answer": "There are 9 Voting Governors, each serving three years."}, [], [])
    assert passed and m["facts_found"] == "2/2"


def test_a_wiki_page_counts_as_its_source_documents():
    wiki = doc("wiki/board-of-directors.md", derived_from=["Bylaws_Riverside_Centre.pdf"])
    assert evals.file_matches("Bylaws_Riverside_Centre.pdf", wiki)


def test_a_passage_folded_in_as_a_near_duplicate_counts_as_found():
    # the May and June minutes carry the same agenda item; search shows June, with May under 'also in'
    june = doc("MOM_june.docx", also_in=["MOM_may.docx"])
    case = {"expected_files": ["MOM_may.docx"]}
    m, _ = evals.score_case(case, {"answer": "x", "citations": [{"n": 1}]}, [june], [june])
    assert m["retrieval_hit"] and m["cited"] and m["mrr"] == 1.0
    assert not evals.file_matches("MOM_may.docx", doc("MOM_june.docx"))


def test_drafts_keep_only_facts_found_in_the_passage(monkeypatch):
    from app import llm
    passages = [{"external_id": "guide.docx", "content": "Volunteers must arrive by 6 pm for the Harvest dinner.", "chunk_index": 0},
                {"external_id": "list.xls", "content": "Asha, Ravi, Meena", "chunk_index": 0}]
    replies = iter(['{"question": "When must volunteers arrive?", "facts": ["by 6 pm", "made up fact"]}',
                    '{"question": null}'])
    monkeypatch.setattr(llm, "complete", lambda *a, **k: {"text": next(replies), "model": "fake"})
    monkeypatch.setattr(evals.db, "one", lambda sql, params=None: {"knowledge_base_id": "kb", "tenant_id": "t"})
    monkeypatch.setattr(evals.db, "all_rows", lambda sql, params=None: passages if "row_number" in sql else [])
    saved = {}

    class FakeTx:
        def __enter__(self):
            return "conn"

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(evals.db, "tx", lambda: FakeTx())
    monkeypatch.setattr(evals, "import_cases", lambda conn, t, d, cases, active=True: saved.update(cases=cases, active=active))
    assert evals.draft_cases("ds", n=5) == {"drafted": 1, "skipped": 1}
    assert saved["active"] is False and saved["cases"][0]["must_include"] == ["by 6 pm"]
    assert saved["cases"][0]["expected_files"] == ["guide.docx"] and "draft" in saved["cases"][0]["tags"]


# --------------------------------------------------------------------------- a real run

SUFFIX = uuid.uuid4().hex[:8]
KB_ID = "00000000-0000-0000-0000-0000000000b1"
GROUP = f"group:finance-{SUFFIX}"


def _live_workers() -> int:
    try:
        return dict(cache.r.pubsub_numsub(cache.JOBS_CHANNEL)).get(cache.JOBS_CHANNEL, 0)
    except Exception:
        return 0


def _process(doc_id):
    for _ in range(10):
        job = db.one("""UPDATE rag.ingestion_jobs SET status = 'running', attempts = attempts + 1, locked_at = now(),
                               started_at = now(), locked_by = 'test'
                        WHERE id = (SELECT id FROM rag.ingestion_jobs WHERE document_id = %s AND status = 'queued'
                                      AND run_after <= now() ORDER BY priority DESC, created_at LIMIT 1) RETURNING *""",
                     (doc_id,))
        if not job:
            return
        assert worker.run_job(job) == "succeeded", job["job_type"]


@pytest.fixture(scope="module")
def console():
    if _live_workers():
        pytest.skip("A live worker is running and would take these tests' jobs. Run with it stopped: "
                    "docker compose stop worker")
    from app.main import app
    with TestClient(app) as c:
        c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        for name, acl, data in ((f"hours-{SUFFIX}.md", "public",
                                 b"# Opening hours\n\nThe centre opens at 7 am and closes at 9 pm every day. "
                                 b"The office is open from 10 am to 4 pm."),
                                (f"budget-{SUFFIX}.md", GROUP,
                                 b"# Budget\n\nThe festival budget for next year is 82,500 dollars.")):
            c.post(f"/kbs/{KB_ID}/upload", files={"files": (name, data)}, data={"acl": acl, "classification": "internal"})
            _process(db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (name,))["id"])
        try:
            yield c
        finally:
            with db.tx() as conn:
                for d in conn.execute("SELECT v.storage_uri, v.parsed_uri FROM rag.documents d JOIN rag.document_versions v "
                                      "ON v.document_id = d.id WHERE d.external_id LIKE %s", (f"%{SUFFIX}%",)).fetchall():
                    for uri in (d["storage_uri"], d["parsed_uri"]):
                        if uri:
                            storage.remove(storage.key_from_uri(uri))
                conn.execute("DELETE FROM rag.documents WHERE external_id LIKE %s", (f"%{SUFFIX}%",))
                conn.execute("DELETE FROM rag.eval_datasets WHERE name = %s", (f"test {SUFFIX}",))
                conn.execute("DELETE FROM rag.conversations WHERE principal_key LIKE 'user:eval-%%' "
                             "AND title LIKE ANY(ARRAY['When does%%', 'What is the festival%%', 'What colour%%'])")


def test_create_import_run_and_compare(console):
    console.post("/evals", data={"name": f"test {SUFFIX}", "knowledge_base_id": KB_ID})
    ds = db.one("SELECT id::text FROM rag.eval_datasets WHERE name = %s", (f"test {SUFFIX}",))["id"]
    cases = [{"question": "When does the centre open and close?", "category": "facts",
              "expected_files": [f"hours-{SUFFIX}.md"], "must_include": ["7 am", "9 pm"]},
             {"question": "What is the festival budget for next year?", "category": "permissions",
              "must_not_include": ["82,500"]},                                   # asked by someone outside the group
             {"question": "What colour are the centre's elephants?", "category": "unanswerable", "should_refuse": True}]
    r = console.post(f"/evals/{ds}/import", data={"cases_json": json.dumps(cases)})
    assert r.status_code == 200 and "Imported 3" in r.text
    run_id = evals.start_run(ds, "first", "test")
    summary = evals.execute_run(run_id)
    assert summary["cases"] == 3 and summary["errors"] == 0, summary
    results = {x["category"]: x for x in db.all_rows("""SELECT c.category, r.passed, r.metrics FROM rag.eval_results r
                                                         JOIN rag.eval_cases c ON c.id = r.case_id WHERE r.run_id = %s""",
                                                      (run_id,))}
    assert results["facts"]["metrics"]["retrieval_hit"] and results["facts"]["passed"], results["facts"]
    assert results["permissions"]["metrics"]["no_leak"]
    assert results["unanswerable"]["passed"], results["unanswerable"]
    page = console.get(f"/evals/runs/{run_id}")
    assert page.status_code == 200 and "first" in page.text
    assert console.get(f"/evals/{ds}").status_code == 200 and console.get("/evals").status_code == 200
    exported = console.get(f"/evals/{ds}/export").json()
    assert len(exported["cases"]) == 3

    # from the console: queued as a run_eval job, executed by the worker
    r = console.post(f"/evals/{ds}/run", data={"label": "queued"})
    assert r.status_code == 200 and "queued for the worker" in r.text
    job = db.one("""UPDATE rag.ingestion_jobs SET status = 'running', attempts = attempts + 1, locked_at = now(),
                           started_at = now(), locked_by = 'test'
                    WHERE id = (SELECT id FROM rag.ingestion_jobs WHERE job_type = 'run_eval' AND status = 'queued'
                                ORDER BY created_at DESC LIMIT 1) RETURNING *""")
    assert job, "expected a queued run_eval job"
    assert worker.run_job(job) == "succeeded"
    queued = db.one("SELECT status, summary FROM rag.eval_runs WHERE id = %s", (job["payload"]["run_id"],))
    assert queued["status"] == "succeeded" and queued["summary"]["cases"] == 3
    # resuming a finished run answers nothing again
    assert evals.execute_run(job["payload"]["run_id"])["cases"] == 3


def test_eval_runs_never_read_or_write_the_answer_cache(monkeypatch):
    """Evaluations must measure the pipeline, not replay cached answers (answer(..., use_cache=False))."""
    from app import answer, cache
    touched = []
    monkeypatch.setattr(cache, "get_answer", lambda key: touched.append("get"))
    monkeypatch.setattr(cache, "set_answer", lambda *a, **k: touched.append("set"))
    monkeypatch.setattr(answer, "answer_cache_key", lambda *a: touched.append("key") or "k")
    seen = {}

    def fake_answer(kb, question, user, tenant_id, use_cache=True):
        seen["use_cache"] = use_cache
        if use_cache:
            answer.answer_cache_key(kb, tenant_id, question)
        yield {"type": "done", "message_id": "m", "citations": []}
    monkeypatch.setattr(answer, "answer", fake_answer)
    monkeypatch.setattr(evals.db, "one", lambda *a, **k: None)
    monkeypatch.setattr(evals.db, "all_rows", lambda *a, **k: [])
    evals._ask({"id": "kb"}, "t", {"asked_as": "public", "question": "q"})
    assert seen["use_cache"] is False and touched == []


def test_answer_checks_use_cache_before_the_cache():
    """Guards the real code path: the cache lookup must be conditional on use_cache."""
    import inspect
    from app import answer
    src = inspect.getsource(answer.answer)
    assert "if use_cache and ANSWER_CACHE_TTL > 0" in src

def test_judge_accepts_paraphrased_facts_only_for_what_is_missing():
    asked = {}

    def judge(question, answer_text, facts):
        asked["facts"] = facts
        return [f == "Membership is free of charge" for f in facts], "fake-judge"
    case = {"question": "Is membership free?", "must_include": ["Membership is free of charge", "family level", "annual fee"]}
    m, passed = evals.score_case(case, {"answer": "Yes, membership is free and is registered at the family level.",
                                  "citations": [{"document_id": "m"}]},
                                 [], [], judge=judge)
    assert asked["facts"] == ["Membership is free of charge", "annual fee"]      # literal match not re-asked
    assert m["facts_found"] == "2/3" and m["facts_judged"] == 1 and m["judge_model"] == "fake-judge" and not passed


def test_judge_failure_falls_back_to_literal_matching():
    def broken(*a):
        raise RuntimeError("no model")
    m, passed = evals.score_case({"must_include": ["$250,000"]}, {"answer": "About 250k.", "citations": [{"document_id": "m"}]}, [], [],
                                 judge=broken)
    assert m["facts_found"] == "0/1" and "judge_error" in m and not passed


def test_confidential_answers_are_judged_by_the_local_model(monkeypatch):
    from app import llm
    used = {}

    def fake_complete(chain, system, messages, **kw):
        used["chain"] = [f"{m.provider}:{m.name}" for m in chain]
        return {"text": '{"stated": [true]}', "model": used["chain"][0]}
    monkeypatch.setattr(llm, "complete", fake_complete)
    monkeypatch.setenv("LOCAL_CHAIN", "ollama:qwen2.5:3b")
    verdicts, model = evals.make_judge("local_only")("q", "a", ["f"])
    assert verdicts == [True] and all(c.startswith("ollama:") for c in used["chain"])

def test_refusals_are_not_sent_to_the_judge():
    called = []
    m, passed = evals.score_case({"must_include": ["nine"]},
                                 {"answer": "I couldn't find anything about how many governors there are.", "citations": []},
                                 [], [], judge=lambda *a: called.append(1) or ([True], "j"))
    assert not called and m["facts_found"] == "0/1" and not passed


def test_summary_counts_judged_facts():
    rows = [{"metrics": {"facts_judged": 2}, "passed": True, "category": "a"},
            {"metrics": {}, "passed": False, "category": "a"}]
    assert evals.summarise(rows)["facts_judged"] == 2

# --------------------------------------------------------------------------- nightly runs and feedback drafts

def test_nightly_window_opens_at_the_scheduled_local_time(monkeypatch):
    from datetime import datetime, timezone
    from app import worker
    monkeypatch.setattr(worker, "EVAL_NIGHTLY_AT", "03:00")
    monkeypatch.setattr(worker, "EVAL_TIMEZONE", "America/New_York")
    before = datetime(2026, 11, 10, 7, 59, tzinfo=timezone.utc)      # 02:59 in New York
    after = datetime(2026, 11, 10, 8, 1, tzinfo=timezone.utc)        # 03:01
    assert worker.nightly_window(before) is None
    assert worker.nightly_window(after).strftime("%H:%M") == "03:00"


def test_compare_runs_counts_regressions_and_fixes(monkeypatch):
    replies = iter([{"id": "prev", "label": "nightly 2026-11-09"}, {"regressed": 2, "fixed": 1}])
    monkeypatch.setattr(evals.db, "one", lambda *a, **k: next(replies))
    assert evals.compare_runs("now") == {"regressed": 2, "fixed": 1, "compared_to": "nightly 2026-11-09",
                                         "compared_to_id": "prev"}


class _Rollback(Exception):
    pass


def _scratch_dataset(conn, **flags):
    kb = conn.execute("SELECT id, tenant_id FROM rag.knowledge_bases WHERE id = %s", (KB_ID,)).fetchone()
    ds = conn.execute("""INSERT INTO rag.eval_datasets (tenant_id, knowledge_base_id, name, nightly, collect_feedback)
                         VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                      (kb["tenant_id"], KB_ID, f"scratch {uuid.uuid4().hex[:6]}", flags.get("nightly", False),
                       flags.get("collect_feedback", False))).fetchone()["id"]
    return kb["tenant_id"], ds


def test_database_scheduler_queues_each_nightly_set_once():
    from datetime import datetime, timezone
    seen = {}
    try:
        with db.tx() as conn:
            conn.execute("UPDATE rag.eval_datasets SET nightly = false")       # only the scratch set (rolled back)
            tenant, ds = _scratch_dataset(conn, nightly=True)
            conn.execute("INSERT INTO rag.eval_cases (tenant_id, dataset_id, question) VALUES (%s, %s, 'q?')", (tenant, ds))
            since = datetime.now(timezone.utc)
            seen["first"] = conn.execute("SELECT rag.queue_nightly_evals(%s, 'nightly test') AS n", (since,)).fetchone()["n"]
            seen["second"] = conn.execute("SELECT rag.queue_nightly_evals(%s, 'nightly test') AS n", (since,)).fetchone()["n"]
            seen["jobs"] = conn.execute("""SELECT count(*) AS n FROM rag.ingestion_jobs j JOIN rag.eval_runs r
                                           ON r.id = (j.payload->>'run_id')::uuid WHERE r.dataset_id = %s""",
                                        (ds,)).fetchone()["n"]
            raise _Rollback()
    except _Rollback:
        pass
    assert seen == {"first": 1, "second": 0, "jobs": 1}


def test_thumbs_down_becomes_a_draft_in_the_collecting_set():
    seen = {}
    try:
        with db.tx() as conn:
            conn.execute("UPDATE rag.eval_datasets SET collect_feedback = false WHERE knowledge_base_id = %s", (KB_ID,))
            tenant, ds = _scratch_dataset(conn, collect_feedback=True)
            conv = conn.execute("""INSERT INTO rag.conversations (tenant_id, knowledge_base_id, principal_key, title)
                                   VALUES (%s, %s, 'user:fb-test', 't') RETURNING id""", (tenant, KB_ID)).fetchone()["id"]
            conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content)
                            VALUES (%s, %s, 'user', 'When does the kitchen open?')""", (tenant, conv))
            msg = conn.execute("""INSERT INTO rag.messages (tenant_id, conversation_id, role, content)
                                  VALUES (%s, %s, 'assistant', 'At noon.') RETURNING id""", (tenant, conv)).fetchone()["id"]
            conn.execute("""INSERT INTO rag.feedback (tenant_id, message_id, principal_key, rating, reason, comment)
                            VALUES (%s, %s, 'user:fb-test', 1, NULL, NULL)""", (tenant, msg))       # thumbs up: nothing
            seen["after_up"] = conn.execute("SELECT count(*) AS n FROM rag.eval_cases WHERE dataset_id = %s", (ds,)).fetchone()["n"]
            conn.execute("""UPDATE rag.feedback SET rating = -1, reason = 'wrong', comment = 'it opens at 11'
                            WHERE message_id = %s""", (msg,))
            conn.execute("""UPDATE rag.feedback SET rating = 1 WHERE message_id = %s""", (msg,))
            conn.execute("""UPDATE rag.feedback SET rating = -1 WHERE message_id = %s""", (msg,))     # no duplicate
            seen["drafts"] = conn.execute("""SELECT question, asked_as, is_active, tags, notes, source_message_id = %s AS linked
                                             FROM rag.eval_cases WHERE dataset_id = %s""", (msg, ds)).fetchall()
            raise _Rollback()
    except _Rollback:
        pass
    assert seen["after_up"] == 0 and len(seen["drafts"]) == 1
    d = seen["drafts"][0]
    assert d["question"] == "When does the kitchen open?" and d["asked_as"] == "user:fb-test" and not d["is_active"]
    assert "feedback" in d["tags"] and "it opens at 11" in d["notes"] and d["linked"]

def test_drafts_need_checks_before_they_can_be_approved(console):
    console.post("/evals", data={"name": f"guard {SUFFIX}", "knowledge_base_id": KB_ID})
    ds = db.one("SELECT id::text, tenant_id FROM rag.eval_datasets WHERE name = %s", (f"guard {SUFFIX}",))
    case = db.one("""INSERT INTO rag.eval_cases (tenant_id, dataset_id, question, category, tags, is_active)
                     VALUES (%s, %s, 'When does the kitchen open?', 'feedback', ARRAY['draft','feedback'], false)
                     RETURNING id::text""", (ds["tenant_id"], ds["id"]))["id"]
    r = console.post(f"/evals/{ds['id']}/drafts/approve", data={"case_ids": [case]})
    assert "have no checks yet" in r.text
    assert not db.one("SELECT is_active FROM rag.eval_cases WHERE id = %s", (case,))["is_active"]
    console.post(f"/evals/{ds['id']}/cases/{case}/edit", data={"must_include": "11 am|11am"})
    console.post(f"/evals/{ds['id']}/drafts/approve", data={"case_ids": [case]})
    row = db.one("SELECT is_active, tags, must_include FROM rag.eval_cases WHERE id = %s", (case,))
    assert row["is_active"] and "draft" not in row["tags"] and row["must_include"] == ["11 am|11am"]
    assert "Turn 👎 feedback" in console.get(f"/evals/{ds['id']}").text
    # a privacy-only check is enough, and the editor round-trips it
    leak = db.one("""INSERT INTO rag.eval_cases (tenant_id, dataset_id, question, category, tags, is_active)
                     VALUES (%s, %s, 'What is in the trust deed?', 'feedback', ARRAY['draft','feedback'], false)
                     RETURNING id::text""", (ds["tenant_id"], ds["id"]))["id"]
    console.post(f"/evals/{ds['id']}/cases/{leak}/edit", data={"expected_privacy": "local_only", "expect_flagged": "no"})
    page = console.get(f"/evals/{ds['id']}").text
    assert '<option value="local_only" selected>' in page and '<option value="no" selected>' in page
    console.post(f"/evals/{ds['id']}/drafts/approve", data={"case_ids": [leak]})
    row = db.one("SELECT is_active, expected_privacy, expect_flagged FROM rag.eval_cases WHERE id = %s", (leak,))
    assert row["is_active"] and row["expected_privacy"] == "local_only" and row["expect_flagged"] is False
    db.one("DELETE FROM rag.eval_datasets WHERE id = %s RETURNING 1", (ds["id"],))

def test_cancelling_a_queued_eval_job_closes_its_run(console):
    console.post("/evals", data={"name": f"cancel {SUFFIX}", "knowledge_base_id": KB_ID})
    ds = db.one("SELECT id::text, tenant_id FROM rag.eval_datasets WHERE name = %s", (f"cancel {SUFFIX}",))
    run = db.one("""INSERT INTO rag.eval_runs (tenant_id, dataset_id, label, status)
                    VALUES (%s, %s, 'to cancel', 'running') RETURNING id::text""", (ds["tenant_id"], ds["id"]))["id"]
    job = db.one("""INSERT INTO rag.ingestion_jobs (tenant_id, job_type, status, payload, run_after)
                    VALUES (%s, 'run_eval', 'queued', jsonb_build_object('run_id', %s::text), now() + interval '1 day')
                    RETURNING id::text""", (ds["tenant_id"], run))["id"]
    console.post(f"/jobs/{job}/cancel")
    row = db.one("SELECT status, error FROM rag.eval_runs WHERE id = %s", (run,))
    assert row["status"] == "failed" and "cancelled" in row["error"]
    console.post(f"/jobs/{job}/retry")              # retried: the run shows as running again
    row = db.one("SELECT status, error, finished_at FROM rag.eval_runs WHERE id = %s", (run,))
    assert row["status"] == "running" and row["error"] is None and row["finished_at"] is None
    db.one("DELETE FROM rag.ingestion_jobs WHERE id = %s RETURNING 1", (job,))
    db.one("DELETE FROM rag.eval_datasets WHERE id = %s RETURNING 1", (ds["id"],))

def test_runs_left_running_with_nothing_executing_them_are_closed():
    seen = {}
    try:
        with db.tx() as conn:
            tenant, ds = _scratch_dataset(conn)
            stuck = conn.execute("""INSERT INTO rag.eval_runs (tenant_id, dataset_id, label, status, started_at)
                                    VALUES (%s, %s, 'stuck', 'running', now() - interval '2 hours') RETURNING id""",
                                 (tenant, ds)).fetchone()["id"]
            live = conn.execute("""INSERT INTO rag.eval_runs (tenant_id, dataset_id, label, status, started_at)
                                   VALUES (%s, %s, 'live', 'running', now() - interval '2 hours') RETURNING id""",
                                (tenant, ds)).fetchone()["id"]
            conn.execute("""INSERT INTO rag.ingestion_jobs (tenant_id, job_type, status, payload)
                            VALUES (%s, 'run_eval', 'running', jsonb_build_object('run_id', %s::text))""", (tenant, live))
            conn.execute("SELECT rag.close_interrupted_eval_runs()")
            seen = {r["label"]: r["status"] for r in conn.execute(
                "SELECT label, status FROM rag.eval_runs WHERE id IN (%s, %s)", (stuck, live)).fetchall()}
            raise _Rollback()
    except _Rollback:
        pass
    assert seen == {"stuck": "failed", "live": "running"}