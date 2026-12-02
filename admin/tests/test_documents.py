"""Ingestion end to end: /v1/documents API, console folder upload, and folder-source sync.

Runs worker code in-process, so stop the live worker first. Everything created is removed afterwards.
"""
import io
import os
import shutil
import time
import uuid
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import db, storage, worker
from app.api import app as api_app
from app.main import app as console_app

SUFFIX = uuid.uuid4().hex[:8]
KB_ID = "00000000-0000-0000-0000-0000000000b1"
TENANT = "00000000-0000-0000-0000-000000000001"
INBOX = Path(os.environ.get("INBOX_ROOT", "/data/inbox"))
FOLDER = INBOX / f"test-{SUFFIX}"


def _live_workers() -> int:
    from app import cache
    try:
        return dict(cache.r.pubsub_numsub(cache.JOBS_CHANNEL)).get(cache.JOBS_CHANNEL, 0)
    except Exception:
        return 0


def run_jobs(where: str, params: tuple) -> list[str]:
    outcomes = []
    for _ in range(40):
        job = db.one(f"""UPDATE rag.ingestion_jobs SET status = 'running', attempts = attempts + 1, locked_at = now(),
                                started_at = now(), locked_by = 'test'
                         WHERE id = (SELECT id FROM rag.ingestion_jobs WHERE status = 'queued' AND run_after <= now()
                                       AND ({where}) ORDER BY priority DESC, created_at LIMIT 1)
                         RETURNING *""", params)
        if not job:
            break
        outcomes.append(f"{job['job_type']}:{worker.run_job(job)}")
    return outcomes


def make_zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


@pytest.fixture(scope="module")
def env():
    if _live_workers():
        pytest.skip("A live worker is running and would take these tests' jobs. Run with it stopped: "
                    "docker compose stop worker")
    with TestClient(console_app) as console, TestClient(api_app) as api:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        keys = {}
        for label, scopes in (("ingest", ["ingest", "query"]), ("query", ["query"])):
            page = console.post("/api-keys", data={"name": f"test {SUFFIX}", "principal_key": f"service:{label}-{SUFFIX}",
                                                   "scopes": scopes}).text
            keys[label] = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
        yield {"api": api, "console": console, "keys": keys}
        _cleanup()


def _cleanup():
    shutil.rmtree(FOLDER, ignore_errors=True)
    with db.tx() as conn:
        for d in conn.execute("""SELECT v.storage_uri, v.parsed_uri FROM rag.documents d
                                 JOIN rag.document_versions v ON v.document_id = d.id
                                 WHERE d.external_id LIKE %s""", (f"%{SUFFIX}%",)).fetchall():
            for uri in (d["storage_uri"], d["parsed_uri"]):
                if uri:
                    storage.remove(storage.key_from_uri(uri))
        conn.execute("DELETE FROM rag.documents WHERE external_id LIKE %s", (f"%{SUFFIX}%",))
        conn.execute("DELETE FROM rag.sources WHERE name LIKE %s", (f"%{SUFFIX}%",))
        conn.execute("DELETE FROM rag.api_keys WHERE name = %s", (f"test {SUFFIX}",))
        conn.execute("DELETE FROM rag.principals WHERE key LIKE %s", (f"%{SUFFIX}",))


def auth(env, label):
    return {"Authorization": f"Bearer {env['keys'][label]}"}


def test_upload_files_folder_paths_and_zip(env):
    files = [("files", ("a.txt", b"Volunteer briefing at 9 am.", "text/plain")),
             ("files", ("b.txt", b"Kitchen rota for Sunday.", "text/plain")),
             ("files", ("bundle.zip", make_zip({"policies/leave.md": "# Leave\n\n25 days.",
                                                "~$lock.docx": "x"}), "application/zip"))]
    data = {"knowledge_base": "default", "folder": f"api-{SUFFIX}", "tags": "test",
            "paths": ["events/a.txt", "events/b.txt", "bundle.zip"]}
    r = env["api"].post("/v1/documents", headers=auth(env, "ingest"), files=files, data=data)
    assert r.status_code == 200, r.text
    body = r.json()
    paths = {x["path"]: x["status"] for x in body["results"]}
    assert paths[f"api-{SUFFIX}/events/a.txt"] == "stored"
    assert paths[f"api-{SUFFIX}/bundle/policies/leave.md"] == "stored"
    assert paths[f"api-{SUFFIX}/bundle/~$lock.docx"] == "skipped"
    assert body["summary"] == {"stored": 3, "skipped": 1}

    again = env["api"].post("/v1/documents", headers=auth(env, "ingest"), files=files, data=data).json()
    assert again["summary"]["unchanged"] == 3              # same content: no new versions


def test_list_status_reprocess_and_delete(env):
    listing = env["api"].get("/v1/documents", headers=auth(env, "ingest"),
                             params={"knowledge_base": "default", "path_prefix": f"api-{SUFFIX}/events/"}).json()
    assert [d["path"] for d in listing["documents"]] == [f"api-{SUFFIX}/events/a.txt", f"api-{SUFFIX}/events/b.txt"]
    doc_id = listing["documents"][0]["id"]

    run_jobs("document_id = %s", (doc_id,))
    doc = env["api"].get(f"/v1/documents/{doc_id}", headers=auth(env, "ingest")).json()
    assert doc["ready"] and doc["chunks"] >= 1 and doc["chunking"]["method"]
    assert doc["versions"][0]["parser"] == "text"

    assert env["api"].post(f"/v1/documents/{doc_id}/reprocess", headers=auth(env, "ingest")).json() == {"status": "queued"}
    assert env["api"].delete(f"/v1/documents/{doc_id}", headers=auth(env, "ingest")).json() == {"status": "deleted"}
    assert db.one("SELECT status FROM rag.documents WHERE id = %s", (doc_id,))["status"] == "deleted"
    assert env["api"].get("/v1/documents/not-a-uuid", headers=auth(env, "ingest")).status_code == 404


def test_scopes_are_enforced(env):
    r = env["api"].post("/v1/documents", headers=auth(env, "query"),
                        files=[("files", ("x.txt", b"x", "text/plain"))], data={"knowledge_base": "default"})
    assert r.status_code == 403 and "ingest" in r.json()["detail"]
    assert env["api"].get("/v1/documents", headers=auth(env, "query"),
                          params={"knowledge_base": "default"}).status_code == 403
    me = env["api"].get("/v1/me", headers=auth(env, "ingest")).json()
    assert sorted(me["scopes"]) == ["ingest", "query"]


def test_console_folder_upload_keeps_paths(env):
    files = [("files", ("may.txt", b"May minutes.", "text/plain")), ("files", ("june.txt", b"June minutes.", "text/plain"))]
    r = env["console"].post(f"/kbs/{KB_ID}/upload", files=files,
                            data={"paths": [f"console-{SUFFIX}/minutes/may.txt", f"console-{SUFFIX}/minutes/june.txt"],
                                  "classification": "internal", "unzip": "on"})
    assert r.status_code == 200 and "2 stored" in r.text
    row = db.one("SELECT metadata FROM rag.documents WHERE external_id = %s", (f"console-{SUFFIX}/minutes/may.txt",))
    assert row["metadata"]["folder"] == f"console-{SUFFIX}/minutes"


def _sync(env, source_id) -> dict:
    env["console"].post(f"/sources/{source_id}/sync")
    assert run_jobs("source_id = %s", (source_id,)) == ["sync_source:succeeded"]
    return db.one("SELECT sync_cursor, last_error FROM rag.sources WHERE id = %s", (source_id,))


def test_folder_source_sync_add_change_delete(env):
    (FOLDER / "events").mkdir(parents=True)
    (FOLDER / "events" / "harvest.txt").write_text("Harvest dinner at 6 pm.")
    (FOLDER / "rules.md").write_text("# Rules\n\nShoes off in the hall.")
    (FOLDER / "~$open.docx").write_text("lock file")
    env["console"].post(f"/kbs/{KB_ID}/sources", data={"kind": "filesystem", "name": f"Folder {SUFFIX}",
                                                       "sync_mode": "manual",
                                                       "config": f'{{"path": "test-{SUFFIX}"}}'})
    source_id = db.one("SELECT id::text FROM rag.sources WHERE name = %s", (f"Folder {SUFFIX}",))["id"]

    first = _sync(env, source_id)
    assert first["sync_cursor"]["stored"] == 2 and first["sync_cursor"]["skipped"] == 1 and first["last_error"] is None
    docs = {r["external_id"] for r in db.all_rows("SELECT external_id FROM rag.documents WHERE source_id = %s",
                                                   (source_id,))}
    assert docs == {"events/harvest.txt", "rules.md"}

    assert _sync(env, source_id)["sync_cursor"]["unchanged"] == 2      # nothing changed: nothing read

    time.sleep(1.1)                                                    # make the modified time differ
    (FOLDER / "events" / "harvest.txt").write_text("Harvest dinner moved to 7 pm.")
    (FOLDER / "rules.md").unlink()
    third = _sync(env, source_id)["sync_cursor"]
    assert third["stored"] == 1 and third["deleted"] == 1
    versions = db.one("""SELECT max(v.version_no) AS v FROM rag.document_versions v JOIN rag.documents d
                         ON d.id = v.document_id WHERE d.source_id = %s AND d.external_id = 'events/harvest.txt'""",
                      (source_id,))["v"]
    assert versions == 2
    assert db.one("SELECT status FROM rag.documents WHERE source_id = %s AND external_id = 'rules.md'",
                  (source_id,))["status"] == "deleted"


def test_the_same_file_is_added_only_once(env):
    content = f"Governor contact sheet {SUFFIX}".encode()
    first = env["console"].post(f"/kbs/{KB_ID}/upload", files={"files": (f"dup-{SUFFIX}.txt", content)},
                                data={"classification": "internal"})
    assert first.status_code == 200
    original = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (f"dup-{SUFFIX}.txt",))["id"]
    # the same bytes again under another folder and name, now marked confidential
    r = env["api"].post("/v1/documents", headers=auth(env, "ingest"),
                        files=[("files", ("copy.txt", content, "text/plain"))],
                        data={"knowledge_base": "default", "folder": f"copies-{SUFFIX}", "classification": "confidential"})
    result = r.json()["results"][0]
    assert result["status"] == "duplicate" and result["document_id"] == original, result
    assert db.one("SELECT count(*) AS n FROM rag.documents WHERE content_hash = encode(sha256(%s), 'hex') "
                  "AND status <> 'deleted'", (content,))["n"] == 1
    doc = db.one("SELECT classification, metadata FROM rag.documents WHERE id = %s", (original,))
    assert doc["classification"] == "confidential"                       # the stricter label wins
    assert f"copies-{SUFFIX}/copy.txt" in doc["metadata"]["also_at"]
    # a synced folder holding the same file doesn't add it either
    (FOLDER / "dups").mkdir(parents=True, exist_ok=True)
    (FOLDER / "dups" / "sheet.txt").write_bytes(content)
    env["console"].post(f"/kbs/{KB_ID}/sources", data={"kind": "filesystem", "name": f"Dups {SUFFIX}",
                                                       "sync_mode": "manual", "config": f'{{"path": "test-{SUFFIX}/dups"}}'})
    source_id = db.one("SELECT id::text FROM rag.sources WHERE name = %s", (f"Dups {SUFFIX}",))["id"]
    assert _sync(env, source_id)["sync_cursor"]["duplicate"] == 1
    assert not db.one("SELECT 1 AS x FROM rag.documents WHERE source_id = %s", (source_id,))


def test_folder_source_cannot_escape_the_inbox(env):
    env["console"].post(f"/kbs/{KB_ID}/sources", data={"kind": "filesystem", "name": f"Escape {SUFFIX}",
                                                       "config": '{"path": "../../etc"}'})
    source_id = db.one("SELECT id::text FROM rag.sources WHERE name = %s", (f"Escape {SUFFIX}",))["id"]
    env["console"].post(f"/sources/{source_id}/sync")
    assert run_jobs("source_id = %s", (source_id,)) == ["sync_source:failed"]
    err = db.one("SELECT last_error FROM rag.sources WHERE id = %s", (source_id,))["last_error"]
    assert "outside the inbox" in err
