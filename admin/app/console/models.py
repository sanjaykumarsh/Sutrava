"""Embedding models (platform admins)."""
from uuid import UUID

import psycopg
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import cache, db, embeddings
from .common import CLASSIFICATIONS, opt_uuid, page, redirect, tenant_of

router = APIRouter()


@router.get("/models", response_class=HTMLResponse)
def models_list(request: Request):
    rows = db.all_rows("""
        SELECT m.*,
               -- vectors of current passages, and those left from replaced or deleted passages
               (SELECT count(*) FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                 WHERE e.model_id = m.id AND c.is_active) AS embeddings,
               (SELECT count(*) FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                 WHERE e.model_id = m.id AND NOT c.is_active) AS old_embeddings,
               coalesce((SELECT jsonb_agg(jsonb_build_object('kb', kb.name, 'role',
                                 CASE WHEN kb.embedding_model_id = m.id THEN 'primary' ELSE 'fallback' END)
                                 ORDER BY kb.name)
                         FROM rag.knowledge_bases kb
                         WHERE m.id IN (kb.embedding_model_id, kb.fallback_embedding_model_id)), '[]') AS used_by,
               -- current passages in those knowledge bases without a vector from this model
               (SELECT count(*) FILTER (WHERE d.classification IN ('confidential', 'restricted'))
                  FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
                  JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
                 WHERE m.id IN (kb.embedding_model_id, kb.fallback_embedding_model_id)
                   AND c.is_active AND c.level = 0 AND d.status <> 'deleted'
                   AND NOT EXISTS (SELECT 1 FROM rag.chunk_embeddings e WHERE e.chunk_id = c.id AND e.model_id = m.id)
               ) AS missing_private,
               (SELECT count(*) FILTER (WHERE d.classification NOT IN ('confidential', 'restricted'))
                  FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
                  JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
                 WHERE m.id IN (kb.embedding_model_id, kb.fallback_embedding_model_id)
                   AND c.is_active AND c.level = 0 AND d.status <> 'deleted'
                   AND NOT EXISTS (SELECT 1 FROM rag.chunk_embeddings e WHERE e.chunk_id = c.id AND e.model_id = m.id)
               ) AS missing_other
        FROM rag.embedding_models m ORDER BY m.id""")
    for r in rows:
        r["local"] = embeddings.is_local(r)
    return page(request, "models.html", rows=rows)


@router.post("/models")
def models_create(request: Request, provider: str = Form(...), name: str = Form(...), dimensions: int = Form(...),
                  distance: str = Form("cosine"), modality: str = Form("text"), notes: str = Form(""),
                  create_index: str | None = Form(None)):
    if dimensions > 4000 and create_index:
        return redirect("/models", err="HNSW indexes support up to 4000 dimensions.")
    try:
        with db.tx() as conn:
            mid = conn.execute("""INSERT INTO rag.embedding_models (provider, name, dimensions, distance, modality, notes)
                                  VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                               (provider.strip(), name.strip(), dimensions, distance, modality, notes or None)
                               ).fetchone()["id"]
            if create_index:
                conn.execute("SELECT rag.create_embedding_index(%s)", (mid,))
    except psycopg.errors.UniqueViolation:
        return redirect("/models", err="That provider, model and dimension combination already exists.")
    except psycopg.errors.CheckViolation as exc:
        return redirect("/models", err=f"Invalid value: {exc.diag.message_primary}")
    return redirect("/models", msg=f"Model added{' and its vector index created' if create_index else ''}.")


@router.post("/models/{model_id}/index")
def models_index(request: Request, model_id: int):
    try:
        with db.tx() as conn:
            name = conn.execute("SELECT rag.create_embedding_index(%s) AS n", (model_id,)).fetchone()["n"]
    except psycopg.Error as exc:
        return redirect("/models", err=exc.diag.message_primary or str(exc))
    return redirect("/models", msg=f"Index {name} is ready.")


@router.post("/models/{model_id}/status")
def models_status(request: Request, model_id: int, status: str = Form(...)):
    with db.tx() as conn:
        in_use = conn.execute("""SELECT count(*) AS n FROM rag.knowledge_bases
                                 WHERE %(m)s IN (embedding_model_id, fallback_embedding_model_id)""",
                              {"m": model_id}).fetchone()["n"]
        if status == "retired" and in_use:
            return redirect("/models", err="Knowledge bases still use this model (as primary or fallback). Switch them first.")
        conn.execute("UPDATE rag.embedding_models SET status = %s WHERE id = %s", (status, model_id))
    return redirect("/models", msg=f"Model marked {status}.")


@router.post("/models/{model_id}/backfill")
def models_backfill(request: Request, model_id: int):
    """Queue embed jobs for this tenant's documents whose active chunks lack vectors from this model."""
    t = tenant_of(request)
    with db.tx() as conn:
        model = conn.execute("SELECT * FROM rag.embedding_models WHERE id = %s", (model_id,)).fetchone()
        if not model:
            return redirect("/models", err="Model not found.")
        local_only = "" if embeddings.is_local(model) else "AND d.classification NOT IN ('confidential', 'restricted')"
        n = conn.execute(f"""
            INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, priority, payload)
            SELECT d.tenant_id, d.id, 'embed', 1, jsonb_build_object('model_id', %(m)s::int, 'reason', 'backfill')
            FROM rag.documents d
            WHERE d.tenant_id = %(t)s AND d.status <> 'deleted' {local_only}
              AND EXISTS (SELECT 1 FROM rag.chunks c WHERE c.document_id = d.id AND c.is_active AND c.level = 0
                          AND NOT EXISTS (SELECT 1 FROM rag.chunk_embeddings e
                                          WHERE e.chunk_id = c.id AND e.model_id = %(m)s))
              AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j WHERE j.document_id = d.id AND j.job_type = 'embed'
                              AND j.status = 'queued' AND (j.payload->>'model_id')::int = %(m)s)""",
                         {"m": model_id, "t": t}).rowcount
    if n:
        cache.notify_jobs(t, "embed", n)
    warn = "" if embeddings.available(model) else f" Note: {model['name']} isn't configured, so these jobs will fail."
    return redirect("/models", msg=f"Queued {n} backfill job(s) for {model['name']}.{warn}")


@router.post("/kbs/{kb_id}/classify")
def kb_classify(request: Request, kb_id: UUID, document_ids: list[str] = Form([]), classification: str = Form(...)):
    t = tenant_of(request)
    if classification not in CLASSIFICATIONS:
        return redirect(f"/kbs/{kb_id}", err="Unknown classification.")
    ids = [opt_uuid(d) for d in document_ids if d]
    if not ids:
        return redirect(f"/kbs/{kb_id}", err="Tick at least one document first.")
    with db.tx() as conn:
        removed = 0
        if classification in ("confidential", "restricted"):
            # counted for the message; the database trigger deletes them (and follows dependent wiki pages)
            removed = conn.execute("""SELECT count(*) AS n FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                                      JOIN rag.embedding_models m ON m.id = e.model_id JOIN rag.documents d ON d.id = c.document_id
                                      WHERE c.document_id = ANY(%s::uuid[]) AND m.provider NOT IN ('baai', 'ollama')
                                        AND d.classification NOT IN ('confidential', 'restricted')""",
                                   (ids,)).fetchone()["n"]
        n = conn.execute("""UPDATE rag.documents SET classification = %s
                            WHERE id = ANY(%s::uuid[]) AND tenant_id = %s AND knowledge_base_id = %s""",
                         (classification, ids, t, kb_id)).rowcount
    cache.bump_config_version(kb_id)                        # cached answers may cite them under the old label
    extra = f" Removed {removed} cloud-model vector(s)." if removed else ""
    return redirect(f"/kbs/{kb_id}", msg=f"Marked {n} document(s) as {classification}.{extra}")
