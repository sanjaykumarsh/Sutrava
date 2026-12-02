"""Documents: upload, details, permissions, reprocessing."""
from uuid import UUID

import psycopg
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, Response

from .. import cache, chunkers, db, ingest, storage
from .common import (
    CLASSIFICATIONS, _get_kb, _principal_keys, opt_uuid, page, parse_list, queue_chunk_jobs, redirect,
    strategies_for, tenant_of
)

router = APIRouter()


@router.post("/kbs/{kb_id}/upload")
def upload(request: Request, kb_id: UUID, files: list[UploadFile] = File(...), paths: list[str] = Form([]),
           folder: str = Form(""), acl: str = Form(""), tags: str = Form(""), classification: str = Form("internal"),
           unzip: str | None = Form("on")):
    """Files, a whole folder (the browser sends each file's relative path in 'paths'), or .zip archives."""
    t = tenant_of(request)
    if classification not in ingest.CLASSIFICATIONS:
        return redirect(f"/kbs/{kb_id}", err="Unknown classification.")
    with db.tx() as conn:
        bad = ingest.acl_problem(conn, t, parse_list(acl))
    if bad:
        return redirect(f"/kbs/{kb_id}", err=bad)
    with db.tx() as conn:
        source = ingest.find_upload_source(conn, kb_id)
    if not source or not _get_kb(kb_id, t):
        return redirect(f"/kbs/{kb_id}", err="This knowledge base has no 'upload' source. Add one first.")
    if paths and len(paths) != len(files):
        paths = []
    items = []
    for i, f in enumerate(files):
        if not f.filename:
            continue
        items.append((paths[i] if paths and paths[i] else f.filename, f.file.read(), f.content_type))
    opts = ingest.Options(acl=parse_list(acl), tags=parse_list(tags), classification=classification,
                          folder=folder.strip(), metadata={"uploaded_by": request.session.get("user"), "via": "console"})
    results = ingest.ingest_many(db.tx, t, str(kb_id), source, items, opts, unzip=bool(unzip))
    stored = sum(r.status == "stored" for r in results)
    if stored:
        cache.notify_jobs(t, "parse", stored)
    counts = ingest.summary(results)
    head = ", ".join(f"{n} {status}" for status, n in counts.items())
    # list problems first, then what was stored, at most 12 lines
    ordered = sorted(results, key=lambda r: {"failed": 0, "skipped": 1, "stored": 2}.get(r.status, 3))
    details = [f"{r.path}: {r.message}" for r in ordered][:12]
    more = f" (+{len(results) - 12} more)" if len(results) > 12 else ""
    msg = f"{len(results)} file(s): {head}. " + " · ".join(details) + more
    failed_only = not stored and any(r.status == "failed" for r in results)
    return redirect(f"/kbs/{kb_id}", msg=None if failed_only else msg, err=msg if failed_only else None)


def _get_doc(doc_id, tenant_id) -> dict | None:
    return db.one("""
        SELECT d.*, d.id::text AS id, d.knowledge_base_id::text AS kb_id, kb.name AS kb_name,
               s.name AS source_name, s.kind AS source_kind, es.name AS strategy_name, es.id::text AS strategy_id,
               es.method AS strategy_method, es.params AS strategy_params
        FROM rag.documents d
        JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
        JOIN rag.sources s ON s.id = d.source_id
        LEFT JOIN rag.chunking_strategies es ON es.id = rag.effective_chunking_strategy(d.id)
        WHERE d.id = %s AND d.tenant_id = %s""", (doc_id, tenant_id))


@router.get("/documents/{doc_id}", response_class=HTMLResponse)
def document_detail(request: Request, doc_id: UUID):
    t = tenant_of(request)
    doc = _get_doc(doc_id, t)
    if not doc:
        return redirect("/kbs", err="Document not found in this tenant.")
    versions = db.all_rows("SELECT * FROM rag.document_versions WHERE document_id = %s ORDER BY version_no DESC",
                           (doc_id,))
    chunks = db.all_rows("""SELECT c.chunk_index, c.chunk_type, c.level, c.token_count, c.section_path, c.page_start,
                                   c.is_active, c.chunking_params_hash, left(c.content, 400) AS content,
                                   cs.name AS strategy_name
                            FROM rag.chunks c LEFT JOIN rag.chunking_strategies cs ON cs.id = c.chunking_strategy_id
                            WHERE c.document_id = %s ORDER BY c.is_active DESC, c.chunk_index LIMIT 200""", (doc_id,))
    jobs = db.all_rows("SELECT id::text, job_type, status, attempts, error, created_at, finished_at "
                       "FROM rag.ingestion_jobs WHERE document_id = %s ORDER BY created_at DESC LIMIT 50", (doc_id,))
    current_hash = (chunkers.params_hash(doc["strategy_method"],
                                         chunkers.merged_params(doc["strategy_method"], doc["strategy_params"]))
                    if doc["strategy_method"] else None)
    can_preview = storage.is_text(doc["external_id"], doc["mime_type"])
    # With the Automatic strategy, show what it would choose for this document right now
    live_decision, live_error = None, None
    if doc["strategy_method"] == "auto":
        if can_preview and doc["current_version_id"]:
            try:
                uri = next(v["storage_uri"] for v in versions if v["id"] == doc["current_version_id"])
                text = storage.get(storage.key_from_uri(uri), max_bytes=2_000_000).decode("utf-8", "replace")
                live_decision = chunkers.choose_method(text, doc["external_id"], doc["strategy_params"])
            except Exception as exc:
                live_error = f"Couldn't read the file to decide: {exc}"
        else:
            live_error = "This file type is decided after the parser worker extracts its text."
    return page(request, "document.html", doc=doc, versions=versions, chunks=chunks, jobs=jobs,
                current_hash=current_hash, can_preview=can_preview, strategies=strategies_for(t),
                live_decision=live_decision, live_error=live_error, principal_keys=_principal_keys(t))


@router.post("/documents/{doc_id}/strategy")
def document_strategy(request: Request, doc_id: UUID, chunking_strategy_id: str = Form("")):
    t = tenant_of(request)
    with db.tx() as conn:
        row = conn.execute("UPDATE rag.documents SET chunking_strategy_id = %s WHERE id = %s AND tenant_id = %s "
                           "RETURNING id", (opt_uuid(chunking_strategy_id), doc_id, t)).fetchone()
    if not row:
        return redirect("/kbs", err="Document not found.")
    note = "Override saved" if chunking_strategy_id else "Override removed; the document inherits its strategy again"
    return redirect(f"/documents/{doc_id}", msg=f"{note}. Use Queue re-chunk to apply it.")


@router.get("/documents/{doc_id}/download")
def document_download(request: Request, doc_id: UUID, version: int | None = None):
    t = tenant_of(request)
    row = db.one("""
        SELECT d.external_id, d.mime_type, v.storage_uri, v.version_no FROM rag.documents d
        JOIN rag.document_versions v ON v.document_id = d.id
        WHERE d.id = %s AND d.tenant_id = %s AND (%s::int IS NULL AND v.id = d.current_version_id OR v.version_no = %s)""",
                 (doc_id, t, version, version))
    if not row:
        return Response("Not found", status_code=404)
    data = storage.get(storage.key_from_uri(row["storage_uri"]))
    return Response(data, media_type=row["mime_type"] or "application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{storage.safe_filename(row["external_id"])}"'})


@router.post("/documents/{doc_id}/rechunk")
def document_rechunk(request: Request, doc_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        n = queue_chunk_jobs(conn, t, "d.id = %(d)s", {"d": doc_id}, "manual_rechunk")
    if n:
        cache.notify_jobs(t, "chunk", n)
    return redirect(f"/documents/{doc_id}", msg="Re-chunk job queued." if n else "A chunk job is already pending.")


@router.post("/documents/{doc_id}/acl")
def document_acl(request: Request, doc_id: UUID, acl: str = Form(""), classification: str = Form("")):
    t = tenant_of(request)
    keys = parse_list(acl)
    if not keys:
        return redirect(f"/documents/{doc_id}", err="Give at least one principal key, e.g. public or group:hr.")
    with db.tx() as conn:
        bad = ingest.acl_problem(conn, t, keys)
    if bad:
        return redirect(f"/documents/{doc_id}", err=bad)
    if classification and classification not in CLASSIFICATIONS:
        return redirect(f"/documents/{doc_id}", err="Unknown classification.")
    cloud_model_ids: list[int] = []
    with db.tx() as conn:
        old = conn.execute("SELECT classification, knowledge_base_id FROM rag.documents WHERE id = %s AND tenant_id = %s",
                           (doc_id, t)).fetchone()
        if not old:
            return redirect("/kbs", err="Document not found.")
        removed = 0
        if classification in ("confidential", "restricted") and old["classification"] != classification:
            # counted for the message; the database trigger deletes them (and follows dependent wiki pages)
            removed = conn.execute("""SELECT count(*) AS n FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                                      JOIN rag.embedding_models m ON m.id = e.model_id
                                      WHERE c.document_id = %s AND m.provider NOT IN ('baai', 'ollama')""",
                                   (doc_id,)).fetchone()["n"]
        conn.execute("UPDATE rag.documents SET acl = %s, classification = coalesce(nullif(%s, ''), classification) "
                     "WHERE id = %s", (keys, classification, doc_id))
    cache.bump_config_version(old["knowledge_base_id"])     # cached answers may cite it under the old rules
    note = " Cloud-model vectors were removed; it stays searchable with the local model." if removed else ""
    return redirect(f"/documents/{doc_id}", msg="Permissions and classification updated. Chunks and dependent "
                                                "wiki pages were updated by the database triggers." + note)


@router.post("/documents/{doc_id}/delete")
def document_delete(request: Request, doc_id: UUID):
    t = tenant_of(request)
    try:
        with db.tx() as conn:
            row = conn.execute("""UPDATE rag.documents SET status = 'deleted', deleted_at = now()
                                  WHERE id = %s AND tenant_id = %s AND status <> 'deleted'
                                  RETURNING knowledge_base_id::text""", (doc_id, t)).fetchone()
    except psycopg.errors.RaiseException:            # change 0011: a legal hold covers it
        return redirect(f"/documents/{doc_id}", err="This document is on legal hold and can't be deleted. "
                                                    "Release the hold on the Data retention page first.")
    if not row:
        return redirect(f"/documents/{doc_id}", err="Document not found or already deleted.")
    cache.bump_config_version(row["knowledge_base_id"])
    return redirect(f"/kbs/{row['knowledge_base_id']}", msg="Document deleted (soft delete). Its chunks were "
                    "deactivated and wiki pages built from it are now stale. The original file stays in MinIO.")
