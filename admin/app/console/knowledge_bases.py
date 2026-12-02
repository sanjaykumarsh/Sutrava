"""Knowledge bases, their settings and sources."""
import json
from uuid import UUID

import psycopg
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse
from psycopg.types.json import Jsonb

from .. import cache, crawl, db, embeddings, guard, ingest, samples
from ..security_report import cloud_level
from .common import (
    FormError, _create_kb, _get_kb, _principal_keys, _unknown_keys_in_kb, opt_uuid, page, parse_json, parse_list,
    queue_chunk_jobs, redirect, strategies_for, tenant_of
)

router = APIRouter()


@router.get("/kbs", response_class=HTMLResponse)
def kbs_list(request: Request):
    t = tenant_of(request)
    rows = db.all_rows("""
        SELECT kb.id::text, kb.slug, kb.name, kb.description, m.name AS model_name, m.dimensions,
               coalesce(cs.name, '(tenant default)') AS strategy_name,
               (SELECT count(*) FROM rag.sources s WHERE s.knowledge_base_id = kb.id) AS sources,
               (SELECT count(*) FROM rag.documents d WHERE d.knowledge_base_id = kb.id AND d.status <> 'deleted') AS documents,
               (SELECT count(*) FROM rag.chunks c WHERE c.knowledge_base_id = kb.id AND c.is_active) AS chunks
        FROM rag.knowledge_bases kb
        JOIN rag.embedding_models m ON m.id = kb.embedding_model_id
        LEFT JOIN rag.chunking_strategies cs ON cs.id = kb.chunking_strategy_id
        WHERE kb.tenant_id = %s ORDER BY kb.name""", (t,))
    models = db.all_rows("SELECT id, name, dimensions FROM rag.embedding_models WHERE status = 'active' ORDER BY id")
    return page(request, "kbs.html", rows=rows, models=models, strategies=strategies_for(t))


@router.post("/kbs")
def kbs_create(request: Request, slug: str = Form(...), name: str = Form(...), description: str = Form(""),
               embedding_model_id: int = Form(...), chunking_strategy_id: str = Form("")):
    t = tenant_of(request)
    try:
        with db.tx() as conn:
            kb_id = _create_kb(conn, t, slug.strip().lower(), name.strip(), description,
                               embedding_model_id, opt_uuid(chunking_strategy_id))
    except psycopg.errors.UniqueViolation:
        return redirect("/kbs", err=f"A knowledge base with slug '{slug}' already exists.")
    except psycopg.errors.CheckViolation as exc:
        return redirect("/kbs", err=str(exc))
    return redirect(f"/kbs/{kb_id}", msg="Knowledge base created with an 'Uploads' and an 'LLM Wiki' source.")


@router.post("/kbs/sample")
def kbs_sample(request: Request):
    """Change 0036: add the made-up sample knowledge base (tenant admins and platform admins). Before /kbs/{kb_id}."""
    kb_id = samples.seed(tenant_of(request), _create_kb)
    return redirect(f"/kbs/{kb_id}", msg="Sample knowledge base added. Its documents are being processed; "
                                         "ask the questions in its description on the chat page in a minute or two.")


@router.get("/kbs/{kb_id}", response_class=HTMLResponse)
def kb_detail(request: Request, kb_id: UUID, show_deleted: bool = False):
    t = tenant_of(request)
    kb = _get_kb(kb_id, t)
    if not kb:
        return redirect("/kbs", err="Knowledge base not found in this tenant.")
    sources = db.all_rows("""
        SELECT s.*, s.id::text AS id, cs.name AS strategy_name,
               (SELECT count(*) FROM rag.documents d WHERE d.source_id = s.id AND d.status <> 'deleted') AS documents
        FROM rag.sources s LEFT JOIN rag.chunking_strategies cs ON cs.id = s.chunking_strategy_id
        WHERE s.knowledge_base_id = %s ORDER BY s.name""", (kb_id,))
    documents = db.all_rows("""
        SELECT d.id::text, coalesce(d.title, d.external_id) AS title, d.external_id AS path, d.status, d.mime_type,
               d.acl, d.tags, d.classification, d.chunking_decision->>'method' AS chunk_method,
               d.updated_at, s.name AS source_name, v.version_no, v.byte_size,
               (SELECT count(*) FROM rag.chunks c WHERE c.document_id = d.id AND c.is_active) AS chunk_count,
               es.name AS strategy_name, d.metadata->'also_at' AS also_at,
               dup.id::text AS duplicate_of_id, dup.external_id AS duplicate_of
        FROM rag.documents d
        JOIN rag.sources s ON s.id = d.source_id
        LEFT JOIN rag.document_versions v ON v.id = d.current_version_id
        LEFT JOIN rag.chunking_strategies es ON es.id = rag.effective_chunking_strategy(d.id)
        LEFT JOIN rag.documents dup ON dup.id::text = d.metadata->>'duplicate_of'
        WHERE d.knowledge_base_id = %(kb)s AND (%(all)s OR d.status <> 'deleted')
        ORDER BY d.updated_at DESC LIMIT 200""", {"kb": kb_id, "all": show_deleted})
    deleted_count = db.one("SELECT count(*) AS n FROM rag.documents WHERE knowledge_base_id = %s AND status = 'deleted'",
                           (kb_id,))["n"]
    models = db.all_rows("SELECT id, name, dimensions, status FROM rag.embedding_models ORDER BY id")
    folders = sorted({p.rsplit("/", i)[0] for d in documents if d["status"] != "deleted" and "/" in (d["path"] or "")
                      for p in [d["path"]] for i in range(1, p.count("/") + 1)})
    return page(request, "kb_detail.html", kb=kb, sources=sources, documents=documents, models=models,
                show_deleted=show_deleted, deleted_count=deleted_count, folders=folders,
                principal_keys=_principal_keys(t), unknown_keys=_unknown_keys_in_kb(t, kb_id), cloud=cloud_level(kb["config"]),
                strategies=strategies_for(t), cfgver=cache.config_version(kb_id),
                about=embeddings.kb_about(kb["config"]) or "", about_max=embeddings.ABOUT_MAX,
                indexing=indexing_status(kb_id, kb),
                mcp_enabled=bool(((kb["config"] or {}).get("mcp") or {}).get("enabled")),
                config_json=json.dumps({k: v for k, v in (kb["config"] or {}).items() if k not in ("about", "mcp")},
                                       indent=2))


def indexing_status(kb_id, kb: dict) -> dict:
    """Change 0025: is the knowledge base fully indexed? Per embedding model, how many searchable passages have a
    vector (a cloud model only counts passages it may read); ingestion jobs still waiting or failed; and when the
    last vector was made."""
    local_only = list(((kb.get("config") or {}).get("privacy") or {}).get("local_only_classifications")
                      or ["confidential", "restricted"])
    models = []
    for model_id in (kb.get("embedding_model_id"), kb.get("fallback_embedding_model_id")):
        if not model_id:
            continue
        m = db.one("SELECT * FROM rag.embedding_models WHERE id = %s", (model_id,))
        row = db.one("""
            SELECT count(*) AS expected, count(e.chunk_id) AS done
            FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
            LEFT JOIN rag.chunk_embeddings e ON e.chunk_id = c.id AND e.model_id = %(m)s
            WHERE c.knowledge_base_id = %(kb)s AND c.is_active AND c.level = 0 AND d.status <> 'deleted'
              AND (%(local)s OR d.classification <> ALL (%(lo)s))""",
                     {"m": model_id, "kb": kb_id, "local": embeddings.is_local(m), "lo": local_only})
        models.append({"name": m["name"], "expected": row["expected"], "done": row["done"]})
    jobs = db.one("""
        SELECT count(*) FILTER (WHERE j.status IN ('queued', 'running')) AS open,
               count(*) FILTER (WHERE j.status = 'failed') AS failed
        FROM rag.ingestion_jobs j JOIN rag.documents d ON d.id = j.document_id
        WHERE d.knowledge_base_id = %s AND d.status <> 'deleted'""", (kb_id,))
    last = db.one("""SELECT max(e.created_at) AS t FROM rag.chunk_embeddings e JOIN rag.chunks c ON c.id = e.chunk_id
                     WHERE c.knowledge_base_id = %s""", (kb_id,))["t"]
    complete = jobs["open"] == 0 and all(m["done"] >= m["expected"] for m in models)
    return {"models": models, "open": jobs["open"], "failed": jobs["failed"], "last": last, "complete": complete}


# change 0018: which classes may go to cloud models (OWASP LLM02); the rest use local models only
CLOUD_LEVELS = {"public_internal": ["confidential", "restricted"],
                "public": ["internal", "confidential", "restricted"],
                "none": ["public", "internal", "confidential", "restricted"]}


@router.post("/kbs/{kb_id}")
def kb_update(request: Request, kb_id: UUID, name: str = Form(...), description: str = Form(""),
              embedding_model_id: int = Form(...), fallback_embedding_model_id: str = Form(""),
              chunking_strategy_id: str = Form(""), config: str = Form("{}"), cloud: str = Form(""),
              about: str = Form(""), mcp_enabled: str = Form("")):
    t = tenant_of(request)
    try:
        parsed = parse_json(config, "Configuration")
    except FormError as exc:
        return redirect(f"/kbs/{kb_id}", err=str(exc))
    # change 0025: the About text is its own field; it goes in front of every passage's vector and reranker input
    about = " ".join(about.split())
    if len(about) > embeddings.ABOUT_MAX:
        return redirect(f"/kbs/{kb_id}", err=f"The About text can be at most {embeddings.ABOUT_MAX} characters.")
    if about:
        verdict = guard.scan_passages([about], {"guard": {"documents": "flag"}})[0]
        if verdict and verdict.get("flagged"):   # OWASP LLM01: it reaches every prompt that uses this knowledge base
            return redirect(f"/kbs/{kb_id}", err="The About text reads like instructions to the AI. Describe the "
                                                 "documents instead (whose they are, what they call things).")
        parsed["about"] = about
    else:
        parsed.pop("about", None)
    # change 0026: the MCP checkbox (AI tools see only public-access documents cloud models may read; db policy mcp_only)
    parsed["mcp"] = {**(parsed.get("mcp") if isinstance(parsed.get("mcp"), dict) else {}), "enabled": bool(mcp_enabled)}
    fallback_id = int(fallback_embedding_model_id) if fallback_embedding_model_id else None
    if fallback_id == embedding_model_id:
        return redirect(f"/kbs/{kb_id}", err="The fallback model must differ from the primary model.")
    if cloud:
        if cloud not in CLOUD_LEVELS:
            return redirect(f"/kbs/{kb_id}", err="Unknown cloud setting.")
        if cloud == "none":
            ids = [i for i in (embedding_model_id, fallback_id) if i]
            if not any(embeddings.is_local(m) for m in db.all_rows("SELECT * FROM rag.embedding_models WHERE id = ANY(%s)", (ids,))):
                return redirect(f"/kbs/{kb_id}", err="Keeping everything local needs a local embedding model "
                                                     "(for example bge-m3) as the primary or fallback model.")
        privacy = dict(parsed.get("privacy") or {})
        privacy["local_only_classifications"] = CLOUD_LEVELS[cloud]
        privacy["questions_local"] = cloud == "none"
        parsed["privacy"] = privacy
    with db.tx() as conn:
        old = conn.execute("SELECT embedding_model_id, chunking_strategy_id, config FROM rag.knowledge_bases "
                           "WHERE id = %s AND tenant_id = %s FOR UPDATE", (kb_id, t)).fetchone()
        if not old:
            return redirect("/kbs", err="Knowledge base not found.")
        new_strategy = opt_uuid(chunking_strategy_id)
        conn.execute("""UPDATE rag.knowledge_bases SET name = %s, description = %s, embedding_model_id = %s,
                               fallback_embedding_model_id = %s, chunking_strategy_id = %s, config = %s
                        WHERE id = %s""",
                     (name.strip(), description or None, embedding_model_id, fallback_id, new_strategy,
                      Jsonb(parsed), kb_id))
        reembed, about_changed = 0, False
        # vectors change only when the About text is (or was) part of them; the keyword index updates by itself
        in_vectors = lambda cfg: embeddings.about_in_vectors(cfg) and bool(embeddings.kb_about(cfg))
        if embeddings.kb_about(old["config"]) != embeddings.kb_about(parsed) or in_vectors(old["config"]) != in_vectors(parsed):
            about_changed = True
            reembed = apply_about(conn, t, kb_id, parsed,
                                  reembed=in_vectors(old["config"]) or in_vectors(parsed))
    if reembed:
        cache.notify_jobs(t, "embed", reembed)
    version = cache.bump_config_version(kb_id)
    notes = [f"Saved (config version {version})." if version else "Saved."]
    if reembed:
        notes.append(f"The About text changed: queued {reembed} re-embed job(s). Until they finish, passages "
                     "not yet re-embedded are found by keyword search only.")
    elif about_changed:
        notes.append("The About text changed: the keyword index and reranker use it now (no re-embedding needed).")
    if old["embedding_model_id"] != embedding_model_id:
        notes.append("The primary embedding model changed: use Backfill on the Embedding models page so "
                     "existing documents get vectors for it.")
    if str(old["chunking_strategy_id"] or "") != (new_strategy or ""):
        notes.append("The chunking strategy changed: use Re-chunk all to apply it.")
    return redirect(f"/kbs/{kb_id}", msg=" ".join(notes))


def apply_about(conn, tenant_id: str, kb_id, kb_config: dict, reembed: bool = True) -> int:
    """Change 0025: store the knowledge base's About text on its passages (the keyword index picks it up). With
    reembed (the About text is or was part of the vectors), also drop their vectors and queue embed jobs, one per
    document and model; passages a cloud model may not read get local models only. Nothing is re-chunked."""
    about = embeddings.kb_about(kb_config)
    conn.execute("UPDATE rag.chunks SET kb_context = %s WHERE knowledge_base_id = %s", (about, kb_id))
    if not reembed:
        return 0
    conn.execute("""DELETE FROM rag.chunk_embeddings e USING rag.chunks c
                    WHERE e.chunk_id = c.id AND c.knowledge_base_id = %s""", (kb_id,))
    kb = conn.execute("SELECT embedding_model_id, fallback_embedding_model_id FROM rag.knowledge_bases WHERE id = %s",
                      (kb_id,)).fetchone()
    models = conn.execute("SELECT * FROM rag.embedding_models WHERE id = ANY(%s)",
                          ([m for m in (kb["embedding_model_id"], kb["fallback_embedding_model_id"]) if m],)).fetchall()
    local_only = list(((kb_config or {}).get("privacy") or {}).get("local_only_classifications")
                      or ["confidential", "restricted"])
    queued = 0
    for m in models:
        queued += conn.execute("""
            INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, priority, payload)
            SELECT d.tenant_id, d.id, 'embed', 2, jsonb_build_object('model_id', %(m)s::int, 'reason', 'about changed')
            FROM rag.documents d
            WHERE d.knowledge_base_id = %(kb)s AND d.tenant_id = %(t)s AND d.status <> 'deleted'
              AND (%(local)s OR d.classification <> ALL (%(lo)s))
              AND EXISTS (SELECT 1 FROM rag.chunks c WHERE c.document_id = d.id AND c.is_active AND c.level = 0)
              AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j WHERE j.document_id = d.id AND j.job_type = 'embed'
                              AND j.status = 'queued' AND (j.payload->>'model_id')::int = %(m)s)""",
                               {"m": m["id"], "kb": kb_id, "t": tenant_id, "local": embeddings.is_local(m),
                                "lo": local_only}).rowcount
    return queued


@router.post("/kbs/{kb_id}/rechunk")
def kb_rechunk(request: Request, kb_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        n = queue_chunk_jobs(conn, t, "d.knowledge_base_id = %(kb)s", {"kb": kb_id}, "manual_rechunk")
    if n:
        cache.notify_jobs(t, "chunk", n)
    return redirect(f"/kbs/{kb_id}", msg=f"Queued {n} re-chunk job(s).")


@router.post("/kbs/{kb_id}/sources")
def source_create(request: Request, kb_id: UUID, kind: str = Form(...), name: str = Form(...),
                  default_acl: str = Form(""), sync_mode: str = Form("manual"), sync_schedule: str = Form(""),
                  chunking_strategy_id: str = Form(""), config: str = Form("{}")):
    t = tenant_of(request)
    if not _get_kb(kb_id, t):
        return redirect("/kbs", err="Knowledge base not found.")
    try:
        parsed = parse_json(config, "Connector settings")
        acl_keys = list(dict.fromkeys(parse_list(default_acl)))
        if kind == "web":                              # change 0028: checked, with defaults filled in
            try:
                parsed = crawl.settings(parsed)
            except ValueError as exc:
                raise FormError(f"Website settings: {exc}")
        with db.tx() as conn:
            if bad := ingest.acl_problem(conn, t, acl_keys):
                raise FormError(bad)
        if kind == "filesystem":
            _check_interval(parsed)
        if any(k.lower() in {"password", "secret", "token", "api_key", "client_secret"} for k in parsed):
            raise FormError("Don't store secrets in connector settings. Store the secret elsewhere and put its "
                            "name here, for example {\"secret_ref\": \"sharepoint-hr\"}.")
        with db.tx() as conn:
            conn.execute("""
                INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name, default_acl, sync_mode,
                                         sync_schedule, chunking_strategy_id, config)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                         (t, kb_id, kind, name.strip(), acl_keys, sync_mode,
                          sync_schedule.strip() or None, opt_uuid(chunking_strategy_id), Jsonb(parsed)))
    except FormError as exc:
        return redirect(f"/kbs/{kb_id}", err=str(exc))
    except psycopg.errors.UniqueViolation:
        return redirect(f"/kbs/{kb_id}", err=f"A source named '{name}' already exists in this knowledge base.")
    except psycopg.errors.CheckViolation as exc:
        return redirect(f"/kbs/{kb_id}", err=f"Invalid value: {exc.diag.message_primary}")
    cache.bump_config_version(kb_id)
    return redirect(f"/kbs/{kb_id}", msg=f"Source '{name}' added.")


def _check_interval(config: dict) -> None:
    """interval_minutes must be a whole number of minutes (the scheduler reads it for every tenant) (change 0028)."""
    v = config.get("interval_minutes")
    if v is not None and (isinstance(v, bool) or not str(v).isdigit() or not 1 <= int(v) <= 44640):
        raise FormError("interval_minutes must be a whole number of minutes (1 to 44640).")


@router.post("/sources/{source_id}/settings")
def source_settings(request: Request, source_id: UUID, sync_mode: str = Form("manual"), config: str = Form("{}")):
    """A website or folder source's sync mode and settings (change 0028). Website settings are checked and completed."""
    t = tenant_of(request)
    src = db.one("SELECT kind, name, knowledge_base_id FROM rag.sources WHERE id = %s AND tenant_id = %s", (source_id, t))
    if not src:
        return redirect("/kbs", err="Source not found in this tenant.")
    back = f"/kbs/{src['knowledge_base_id']}"
    if src["kind"] not in ("web", "filesystem") or sync_mode not in ("manual", "scheduled"):
        return redirect(back, err="Only website and folder sources have these settings (manual or scheduled).")
    try:
        parsed = parse_json(config, "Settings")
        if src["kind"] == "web":
            parsed = crawl.settings(parsed)
        elif any(k.lower() in {"password", "secret", "token", "api_key", "client_secret"} for k in parsed):
            raise FormError("Don't store secrets in source settings.")
        _check_interval(parsed)
    except (FormError, ValueError) as exc:
        return redirect(back, err=f"Settings of {src['name']}: {exc}")
    db.one("UPDATE rag.sources SET sync_mode = %s, config = %s WHERE id = %s RETURNING 1", (sync_mode, Jsonb(parsed), source_id))
    return redirect(back, msg=f"Settings of {src['name']} saved ({sync_mode}).")


@router.post("/sources/{source_id}/strategy")
def source_strategy(request: Request, source_id: UUID, chunking_strategy_id: str = Form("")):
    t = tenant_of(request)
    with db.tx() as conn:
        row = conn.execute("UPDATE rag.sources SET chunking_strategy_id = %s WHERE id = %s AND tenant_id = %s "
                           "RETURNING knowledge_base_id::text", (opt_uuid(chunking_strategy_id), source_id, t)).fetchone()
    if not row:
        return redirect("/kbs", err="Source not found.")
    cache.bump_config_version(row["knowledge_base_id"])
    return redirect(f"/kbs/{row['knowledge_base_id']}", msg="Source chunking override saved.")


@router.post("/sources/{source_id}/sync")
def source_sync(request: Request, source_id: UUID):
    t = tenant_of(request)
    with db.tx() as conn:
        row = conn.execute("""
            INSERT INTO rag.ingestion_jobs (tenant_id, source_id, job_type, priority, payload)
            SELECT tenant_id, id, 'sync_source', 5, jsonb_build_object('requested_by', 'admin:console')
            FROM rag.sources WHERE id = %s AND tenant_id = %s
            RETURNING (SELECT knowledge_base_id::text FROM rag.sources WHERE id = %s) AS kb""",
                           (source_id, t, source_id)).fetchone()
    if not row:
        return redirect("/kbs", err="Source not found.")
    cache.notify_jobs(t, "sync_source", 1)
    return redirect(f"/kbs/{row['kb']}", msg="Sync job queued.")
