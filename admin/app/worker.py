"""Ingestion worker: parse -> chunk -> embed, driven by rag.ingestion_jobs.

Run:  python -m app.worker        (the 'worker' service in docker-compose.yml)

* Connects as rag_ingest (tenant-isolated by row-level security). It finds work in any tenant through
  rag.claim_jobs_any(), then does all work inside that job's tenant context.
* Wakes immediately on Redis 'rag:jobs' notifications, and polls as a fallback.
* Embeddings: every chunk gets the knowledge base's FALLBACK (local) model and its PRIMARY (Gemini) model.
  - Local must succeed: the document becomes searchable as soon as it does.
  - Gemini failures don't block the document: a backfill job retries later.
  - Documents whose classification is in local_only_classifications (default confidential/restricted)
    are never sent to the cloud model.
* Every job is traced to Langfuse (when configured).
"""
from __future__ import annotations

import hashlib
import logging
import os
import posixpath
import signal
import socket
import time
import uuid
from datetime import datetime, timezone

from pathlib import Path

from psycopg.types.json import Jsonb

from . import cache, chunkers, crawl, db, embeddings, graph, guard, ingest, langfuse, llm, parsers, retention, storage, tables
from .utility import vector_literal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.worker")

WORKER_NAME = os.environ.get("WORKER_NAME") or f"{socket.gethostname()}-{os.getpid()}"
POLL_SECONDS = float(os.environ.get("WORKER_POLL_SECONDS", "10"))
EMBED_BATCH = int(os.environ.get("EMBED_BATCH", "64"))
BACKFILL_DELAY_MIN = int(os.environ.get("BACKFILL_DELAY_MINUTES", "10"))
DEFAULT_LOCAL_ONLY = ["confidential", "restricted"]
ALLOWED_CHUNK_TYPES = {"text", "table", "image", "code", "qa", "summary", "wiki", "transcript"}

_stop = False


class Permanent(Exception):
    """Retrying won't help (unsupported file, missing document...)."""


# --------------------------------------------------------------------------- job plumbing

def claim_job() -> dict | None:
    with db.tx(actor=f"worker:{WORKER_NAME}") as conn:
        return conn.execute("SELECT * FROM rag.claim_jobs_any(%s, NULL, 1)", (WORKER_NAME,)).fetchone()


def _tx(job: dict):
    return db.tx(actor=f"worker:{WORKER_NAME}", tenant_id=str(job["tenant_id"]))


def queue_job(conn, job: dict, job_type: str, payload: dict | None = None, priority: int = 0,
              delay_minutes: int = 0) -> bool:
    """Queue a follow-up job for the same document unless one of that type is already waiting."""
    cur = conn.execute("""
        INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, priority, payload, run_after)
        SELECT %(t)s, %(d)s, %(type)s, %(p)s, %(payload)s, now() + make_interval(mins => %(delay)s)
        WHERE NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs
                          WHERE document_id = %(d)s AND job_type = %(type)s AND status = 'queued'
                            AND (%(model)s::int IS NULL OR (payload->>'model_id')::int = %(model)s::int))""",
                       {"t": job["tenant_id"], "d": job["document_id"], "type": job_type, "p": priority,
                        "payload": Jsonb(payload or {}), "delay": delay_minutes,
                        "model": (payload or {}).get("model_id")})
    return cur.rowcount == 1


def heartbeat(job: dict) -> None:
    with _tx(job) as conn:
        conn.execute("UPDATE rag.ingestion_jobs SET locked_at = now() WHERE id = %s", (job["id"],))


def load_document(conn, document_id) -> dict | None:
    return conn.execute("""
        SELECT d.*, s.kind AS source_kind, kb.embedding_model_id, kb.fallback_embedding_model_id,
               kb.config AS kb_config, v.id AS version_id, v.version_no, v.storage_uri, v.parsed_uri
        FROM rag.documents d
        JOIN rag.sources s ON s.id = d.source_id
        JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
        LEFT JOIN rag.document_versions v ON v.id = d.current_version_id
        WHERE d.id = %s""", (document_id,)).fetchone()


def set_document_status(job: dict, status: str, error: str | None = None) -> None:
    with _tx(job) as conn:
        conn.execute("UPDATE rag.documents SET status = %s WHERE id = %s AND status <> 'deleted'",
                     (status, job["document_id"]))
        if error:
            conn.execute("""UPDATE rag.document_versions SET parse_error = %s
                            WHERE id = (SELECT current_version_id FROM rag.documents WHERE id = %s)""",
                         (error[:2000], job["document_id"]))


# --------------------------------------------------------------------------- parse

def handle_parse(job: dict) -> dict:
    with _tx(job) as conn:
        doc = load_document(conn, job["document_id"])
        if not doc or doc["status"] == "deleted":
            return {"skipped": "document deleted"}
        if not doc["storage_uri"]:
            raise Permanent("The document has no stored file.")
        conn.execute("UPDATE rag.documents SET status = 'processing' WHERE id = %s", (doc["id"],))

    key = storage.key_from_uri(doc["storage_uri"])
    data = storage.get(key)
    parsed = parsers.parse(data, doc["external_id"], doc["mime_type"])

    parsed_key = posixpath.join(posixpath.dirname(key), "parsed.md")
    storage.put(parsed_key, parsed.text.encode("utf-8"), "text/markdown; charset=utf-8")

    with _tx(job) as conn:
        conn.execute("DELETE FROM rag.document_elements WHERE version_id = %s", (doc["version_id"],))
        with conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO rag.document_elements (tenant_id, document_id, version_id, element_index, kind, page,
                                                   section_path, content)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                            [(doc["tenant_id"], doc["id"], doc["version_id"], i, e["kind"], e.get("page"),
                              e.get("section_path") or [], e.get("content")) for i, e in enumerate(parsed.elements)])
        conn.execute("""UPDATE rag.document_versions
                        SET parsed_uri = %s, parser = %s, page_count = %s, parse_stats = %s,
                            parsed_at = now(), parse_error = NULL
                        WHERE id = %s""",
                     (storage.uri_for(parsed_key), parsed.parser, parsed.page_count, Jsonb(parsed.stats),
                      doc["version_id"]))
        queued = queue_job(conn, job, "chunk", {"reason": "parsed"}, priority=4)
    if queued:
        cache.notify_jobs(str(job["tenant_id"]), "chunk", 1)
    loaded = _load_query_tables(job, doc, data)
    return {"parser": parsed.parser, **parsed.stats, **({"query_tables": loaded} if loaded else {})}


def handle_load_tables(job: dict) -> dict:
    """Load a spreadsheet's query tables from its stored file (for documents ingested before change 0007)."""
    with _tx(job) as conn:
        doc = load_document(conn, job["document_id"])
    if not doc or doc["status"] == "deleted":
        return {"skipped": "document deleted"}
    if not doc["storage_uri"]:
        raise Permanent("The document has no stored file.")
    loaded = _load_query_tables(job, doc, storage.get(storage.key_from_uri(doc["storage_uri"])))
    if isinstance(loaded, str):
        raise Permanent(f"Query tables {loaded}")
    return {"query_tables": loaded}


def _load_query_tables(job: dict, doc: dict, data: bytes) -> list | str:
    """Spreadsheets also become query tables (change 0007). A failure here never fails the parse:
    the document is still chunked and searchable as text."""
    if os.path.splitext(doc["external_id"].lower())[1] not in parsers.SHEET_EXTENSIONS:
        return []
    try:
        with _tx(job) as conn:
            return tables.load_document(conn, doc, data)
    except Exception as exc:          # noqa: BLE001 - logged and reported, never blocks ingestion
        log.warning("query tables for %s not loaded: %s", doc["external_id"], exc)
        return f"not loaded: {str(exc)[:200]}"


# --------------------------------------------------------------------------- chunk

def _local_embedder(job: dict, doc: dict):
    """Sentence embeddings for semantic chunking, from the knowledge base's LOCAL model only (so text
    of any classification stays on this machine). The model is looked up on first use; without a local
    model the chunker falls back to word overlap (it catches the error)."""
    def embed(sentences: list[str]) -> list[list[float]]:
        # looked up only when the semantic chunker actually runs, not on every chunk job
        with _tx(job) as conn:
            models = [m for m in (_model(conn, doc["fallback_embedding_model_id"]),
                                  _model(conn, doc["embedding_model_id"])) if m]
        local = next((m for m in models if embeddings.is_local(m)), None)
        if not local:
            raise RuntimeError("the knowledge base has no local embedding model")
        vectors: list[list[float]] = []
        for i in range(0, len(sentences), EMBED_BATCH):
            vectors += embeddings.embed(local, sentences[i:i + EMBED_BATCH], task="document")
        return vectors
    return embed


def handle_chunk(job: dict) -> dict:
    with _tx(job) as conn:
        doc = load_document(conn, job["document_id"])
        if not doc or doc["status"] == "deleted":
            return {"skipped": "document deleted"}
        if not doc["parsed_uri"]:
            pending = conn.execute("""SELECT 1 FROM rag.ingestion_jobs WHERE document_id = %s AND job_type = 'parse'
                                      AND status IN ('queued', 'running')""", (doc["id"],)).fetchone()
            if pending:
                return {"skipped": "not parsed yet; the parse job queues chunking when it finishes"}
            queue_job(conn, job, "parse", {"reason": "chunk requested before parsing"}, priority=5)
            return {"queued": "parse"}
        strategy = conn.execute("""SELECT * FROM rag.chunking_strategies
                                   WHERE id = rag.effective_chunking_strategy(%s)""", (doc["id"],)).fetchone()
    if not strategy:
        raise Permanent("No chunking strategy applies to this document (no default strategy is set).")

    text = storage.get(storage.key_from_uri(doc["parsed_uri"])).decode("utf-8", "replace")
    result = chunkers.chunk_text(strategy["method"], strategy["params"], text,
                                 title=doc["title"], filename=doc["external_id"], embed=_local_embedder(job, doc))
    params_hash = chunkers.params_hash(strategy["method"],
                                       chunkers.merged_params(strategy["method"], strategy["params"]))
    decision = {"strategy_id": str(strategy["id"]), "strategy_name": strategy["name"], "method": result.method,
                "params_hash": params_hash, "chunks": len(result.chunks), "warnings": result.warnings,
                "decided_at": datetime.now(timezone.utc).isoformat()}
    if result.decision:
        decision.update(reason=result.decision["reason"], confidence=result.decision["confidence"],
                        signals=result.decision["signals"])
    else:
        decision["reason"] = f"set by strategy '{strategy['name']}'"

    ids = [uuid.uuid4() for _ in result.chunks]
    default_type = "wiki" if doc["source_kind"] == "wiki" else "text"
    # prompt-injection scan: passages that read like instructions to the AI are quarantined
    verdicts = guard.scan_passages([c.content for c in result.chunks], doc["kb_config"])
    with _tx(job) as conn:   # an admin's earlier approval of the same text survives re-chunking
        approved = {r["content_hash"]: r["guard"] for r in conn.execute(
            """SELECT content_hash, guard FROM rag.chunks WHERE document_id = %s AND NOT quarantined
               AND guard->>'decision' = 'approved'""", (doc["id"],)).fetchall()}
    for i, c in enumerate(result.chunks):
        prior = approved.get(hashlib.sha256(c.content.encode()).hexdigest())
        if prior and verdicts[i]:
            verdicts[i] = {**verdicts[i], **{k: prior[k] for k in ("decision", "reviewed_by", "reviewed_at") if k in prior},
                           "quarantined": False}
    quarantined = sum(1 for v in verdicts if v and v.get("quarantined"))
    decision["guard"] = {"mode": guard.document_mode(doc["kb_config"]), "quarantined": quarantined,
                         "flagged": sum(1 for v in verdicts if v and v.get("flagged")),
                         "unscanned": any(v and "unscanned" in v for v in verdicts)}
    rows = []
    for i, c in enumerate(result.chunks):
        ctype = c.chunk_type if c.chunk_type in ALLOWED_CHUNK_TYPES else "text"
        rows.append((ids[i], doc["tenant_id"], doc["knowledge_base_id"], doc["id"], doc["version_id"],
                     ids[c.parent_index] if c.parent_index is not None else None, c.level, c.index,
                     default_type if ctype == "text" else ctype, c.content, c.context_prefix, c.section_path,
                     c.page, c.page_end or c.page, c.token_count, doc["tags"], hashlib.sha256(c.content.encode()).hexdigest(),
                     strategy["id"], params_hash, bool(verdicts[i] and verdicts[i].get("quarantined")),
                     Jsonb(verdicts[i]) if verdicts[i] else None, kb_about(doc["kb_config"])))
    with _tx(job) as conn:
        # replacing chunks also removes their embeddings, and marks wiki pages built from them stale
        conn.execute("DELETE FROM rag.chunks WHERE document_id = %s", (doc["id"],))
        with conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO rag.chunks (id, tenant_id, knowledge_base_id, document_id, version_id, parent_id, level,
                                        chunk_index, chunk_type, content, context_prefix, section_path,
                                        page_start, page_end, token_count, tags, content_hash,
                                        chunking_strategy_id, chunking_params_hash, quarantined, guard, kb_context)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""", rows)
        conn.execute("UPDATE rag.documents SET chunking_decision = %s WHERE id = %s", (Jsonb(decision), doc["id"]))
        queued = queue_job(conn, job, "embed", {"reason": "chunked"}, priority=3) if rows else False
        if not rows:
            conn.execute("UPDATE rag.documents SET status = 'active' WHERE id = %s AND status <> 'deleted'",
                         (doc["id"],))
    if queued:
        cache.notify_jobs(str(job["tenant_id"]), "embed", 1)
    return {k: v for k, v in decision.items() if k != "signals"}


EVAL_NIGHTLY_AT = os.environ.get("EVAL_NIGHTLY_AT", "03:00")      # local time, after the 02:00 backup
EVAL_TIMEZONE = os.environ.get("EVAL_TIMEZONE") or os.environ.get("TZ") or "America/New_York"


def nightly_window(now: datetime | None = None) -> datetime | None:
    """Today's scheduled time if it has passed (runs are queued once per day after it), else None."""
    from zoneinfo import ZoneInfo
    tz = ZoneInfo(EVAL_TIMEZONE)
    now = (now or datetime.now(timezone.utc)).astimezone(tz)
    hh, mm = (int(x) for x in EVAL_NIGHTLY_AT.split(":"))
    scheduled = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return scheduled if now >= scheduled else None


def queue_nightly_evals(now: datetime | None = None) -> int:
    """Queue tonight's run of every evaluation set marked nightly (once per day, across all workers)."""
    since = nightly_window(now)
    if not since:
        return 0
    try:
        with db.tx() as conn:
            n = conn.execute("SELECT rag.queue_nightly_evals(%s, %s) AS n",
                             (since, f"nightly {since:%Y-%m-%d}")).fetchone()["n"]
    except Exception as exc:                 # never let scheduling break the job loop
        log.warning("nightly evaluation scheduling failed: %s", exc)
        return 0
    if n:
        log.info("queued %s nightly evaluation run(s)", n)
        cache.notify_jobs("*", "run_eval", n)
    return n


def handle_run_eval(job: dict) -> dict:
    """An evaluation run queued from the console. Resumes where it stopped if the worker restarted."""
    from . import evals
    run_id = (job["payload"] or {}).get("run_id")
    if not run_id:
        raise Permanent("run_eval job without a run_id")
    with db.request_context(str(job["tenant_id"]), "system:evals"):
        run = db.one("SELECT status, config FROM rag.eval_runs WHERE id = %s", (run_id,))
        if not run:
            return {"skipped": "evaluation run deleted"}
        if (run["config"] or {}).get("scheduled") and "chains" not in run["config"]:
            # queued by the database scheduler: record the settings it is measured with
            db.one("UPDATE rag.eval_runs SET config = config || %s WHERE id = %s RETURNING 1",
                   (Jsonb(evals.runtime_config()), run_id))
        try:
            summary = evals.execute_run(run_id, heartbeat=lambda: heartbeat(job))
        except Exception as exc:          # recorded on the run; retrying would only repeat the failure
            raise Permanent(f"evaluation run failed: {type(exc).__name__}: {exc}"[:500]) from exc
    return {"run_id": run_id, "cases": summary["cases"], "passed": summary["passed"]}

# --------------------------------------------------------------------------- embed

def _model(conn, model_id) -> dict | None:
    return conn.execute("SELECT * FROM rag.embedding_models WHERE id = %s", (model_id,)).fetchone() \
        if model_id else None


kb_about = embeddings.kb_about
embed_text = embeddings.passage_text


def embed_missing(job: dict, doc: dict, model: dict) -> int:
    """Embed this document's active leaf chunks that don't have a vector from `model` yet. Resumable."""
    done = 0
    while True:
        with _tx(job) as conn:
            batch = conn.execute("""
                SELECT c.id, c.content, c.context_prefix, c.kb_context FROM rag.chunks c
                WHERE c.document_id = %s AND c.is_active AND c.level = 0
                  AND NOT EXISTS (SELECT 1 FROM rag.chunk_embeddings e WHERE e.chunk_id = c.id AND e.model_id = %s)
                ORDER BY c.chunk_index LIMIT %s""", (doc["id"], model["id"], EMBED_BATCH)).fetchall()
        if not batch:
            return done
        with_about = embeddings.about_in_vectors(doc["kb_config"])
        texts = [embed_text(c, with_about) for c in batch]
        vectors = embeddings.embed(model, texts, task="document")
        with _tx(job) as conn:
            with conn.cursor() as cur:
                cur.executemany("""INSERT INTO rag.chunk_embeddings (chunk_id, model_id, tenant_id, embedding)
                                   VALUES (%s, %s, %s, %s::vector) ON CONFLICT DO NOTHING""",
                                [(c["id"], model["id"], doc["tenant_id"],
                                  vector_literal(v)) for c, v in zip(batch, vectors)])
        done += len(batch)
        heartbeat(job)


def handle_embed(job: dict) -> dict:
    payload = job["payload"] or {}
    with _tx(job) as conn:
        doc = load_document(conn, job["document_id"])
        if not doc or doc["status"] == "deleted":
            return {"skipped": "document deleted"}
        primary = _model(conn, doc["embedding_model_id"])
        fallback = _model(conn, doc["fallback_embedding_model_id"])
        requested = _model(conn, payload.get("model_id"))
    privacy = (doc["kb_config"] or {}).get("privacy", {})
    local_only = set(privacy.get("local_only_classifications", DEFAULT_LOCAL_ONLY))
    targets = [requested] if requested else [m for m in (fallback, primary) if m]
    required = requested or fallback or primary   # this one must succeed for the job to succeed
    report: dict = {}
    if not targets:
        raise Permanent("The knowledge base has no embedding model.")

    for model in targets:
        name = model["name"]
        if not embeddings.is_local(model) and doc["classification"] in local_only:
            if model is required:
                raise Permanent(f"'{doc['classification']}' documents may only use local models, and this "
                                f"knowledge base has no local fallback model. Set one on the knowledge base page.")
            report[name] = f"skipped: '{doc['classification']}' documents stay local"
            continue
        if not embeddings.available(model):
            if model is required:
                raise embeddings.NotConfigured(f"{name} is not configured")
            report[name] = "skipped: not configured (use Backfill on the Embedding models page once it is)"
            continue
        try:
            report[name] = f"{embed_missing(job, doc, model)} chunk(s) embedded"
        except embeddings.EmbeddingError as exc:
            if model is required:
                raise
            # cloud model failed but the document is already searchable locally: retry it later
            with _tx(job) as conn:
                queue_job(conn, job, "embed", {"model_id": model["id"], "reason": "backfill after failure"},
                          priority=1, delay_minutes=BACKFILL_DELAY_MIN)
            report[name] = f"failed, backfill queued in {BACKFILL_DELAY_MIN} min: {str(exc)[:200]}"

    with _tx(job) as conn:
        conn.execute("UPDATE rag.documents SET status = 'active' WHERE id = %s AND status NOT IN ('deleted')",
                     (doc["id"],))
        # knowledge graph: extract entities once the document is searchable (if the knowledge base wants it)
        graph_on = ((doc["kb_config"] or {}).get("graph") or {}).get("enabled")
        graph_cfg = (doc["kb_config"] or {}).get("graph") or {}
        skip_private = doc["classification"] in local_only and not graph_cfg.get("include_confidential")
        if graph_on and doc["source_kind"] != "wiki" and not requested and not skip_private:
            if queue_job(conn, job, "extract_entities", {"reason": "embedded"}, priority=1):
                report["graph"] = "extraction queued"
    cache.bump_config_version(doc["knowledge_base_id"])   # new or changed content: cached answers expire
    return report


# --------------------------------------------------------------------------- knowledge graph and wiki

def queue_wiki_compile(conn, tenant_id, kb_id, delay_minutes: int = 2, force: bool = False) -> bool:
    """One pending compile per knowledge base; the delay lets a batch of documents finish first."""
    cur = conn.execute("""
        INSERT INTO rag.ingestion_jobs (tenant_id, job_type, priority, payload, run_after)
        SELECT %(t)s, 'compile_wiki', 0, jsonb_build_object('kb_id', %(kb)s::text, 'force', %(force)s),
               now() + make_interval(mins => %(d)s)
        WHERE NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs WHERE job_type = 'compile_wiki' AND status = 'queued'
                            AND payload->>'kb_id' = %(kb)s::text)""",
                       {"t": tenant_id, "kb": str(kb_id), "d": delay_minutes, "force": force})
    return cur.rowcount == 1


def handle_extract_entities(job: dict) -> dict:
    result = graph.extract_document(lambda: _tx(job), str(job["tenant_id"]), str(job["document_id"]))
    if "skipped" not in result:
        with _tx(job) as conn:
            kb = conn.execute("SELECT knowledge_base_id, kb.config FROM rag.documents d JOIN rag.knowledge_bases kb "
                              "ON kb.id = d.knowledge_base_id WHERE d.id = %s", (job["document_id"],)).fetchone()
            if kb and ((kb["config"] or {}).get("wiki") or {}).get("enabled", True):
                result["wiki"] = "compile queued" if queue_wiki_compile(conn, job["tenant_id"],
                                                                        kb["knowledge_base_id"]) else "compile already queued"
    return result


def handle_compile_wiki(job: dict) -> dict:
    payload = job["payload"] or {}
    if not payload.get("kb_id"):
        raise Permanent("compile_wiki jobs need a kb_id")
    result = graph.compile_wiki(lambda: _tx(job), str(job["tenant_id"]), payload["kb_id"],
                                force=bool(payload.get("force")))
    if result.get("built") or result.get("rebuilt"):
        cache.notify_jobs(str(job["tenant_id"]), "parse", result.get("built", 0) + result.get("rebuilt", 0))
    return result


def handle_lint_wiki(job: dict) -> dict:
    """Change 0022: re-run the wiki checks (stale, orphan, contradictions) without rebuilding pages."""
    from . import wikilint
    payload = job["payload"] or {}
    if not payload.get("kb_id"):
        raise Permanent("lint_wiki jobs need a kb_id")
    return wikilint.lint_kb(lambda: _tx(job), str(job["tenant_id"]), payload["kb_id"])


# --------------------------------------------------------------------------- folder sources

INBOX_ROOT = Path(os.environ.get("INBOX_ROOT", "/data/inbox"))


def source_folder(source: dict) -> Path:
    """The folder a 'filesystem' source reads, always inside INBOX_ROOT (the mounted inbox)."""
    rel = str((source["config"] or {}).get("path", "")).strip().lstrip("/\\")
    base = INBOX_ROOT.resolve()
    root = (base / rel).resolve()
    if root != base and base not in root.parents:
        raise Permanent(f"The folder path '{rel}' points outside the inbox folder.")
    if not root.is_dir():
        raise Permanent(f"Folder '{rel or '.'}' wasn't found inside the inbox folder (INBOX_DIR in .env, "
                        f"mounted at {INBOX_ROOT}).")
    return root


def handle_sync_source(job: dict) -> dict:
    with _tx(job) as conn:
        source = conn.execute("SELECT *, id::text AS id, knowledge_base_id::text AS kb_id FROM rag.sources "
                              "WHERE id = %s", (job["source_id"],)).fetchone()
    if not source:
        return {"skipped": "source deleted"}
    if source["kind"] == "web":
        return sync_website(job, source)
    if source["kind"] != "filesystem":
        raise Permanent(f"Syncing '{source['kind']}' sources isn't supported yet; only folder (filesystem) and "
                        "website (web) sources.")
    root = source_folder(source)
    config = source["config"] or {}
    with _tx(job) as conn:
        existing = {r["external_id"]: r for r in conn.execute(
            """SELECT id::text, external_id, status, metadata->>'size' AS size, metadata->>'mtime' AS mtime
               FROM rag.documents WHERE source_id = %s""", (source["id"],)).fetchall()}

    counts = {"stored": 0, "unchanged": 0, "duplicate": 0, "skipped": 0, "failed": 0, "deleted": 0}
    problems: list[str] = []
    seen: set[str] = set()
    for i, file in enumerate(sorted(p for p in root.rglob("*") if p.is_file())):
        rel = file.relative_to(root).as_posix()
        if ingest.is_ignored(rel):
            counts["skipped"] += 1
            continue
        try:
            path = ingest.safe_path(rel)
        except ingest.IngestError as exc:
            counts["failed"] += 1
            problems.append(f"{rel}: {exc}")
            continue
        seen.add(path)
        stat = file.stat()
        size, mtime = str(stat.st_size), str(int(stat.st_mtime))
        known = existing.get(path)
        if known and known["status"] != "deleted" and known["size"] == size and known["mtime"] == mtime:
            counts["unchanged"] += 1          # same size and modified time: don't even read it
            continue
        if stat.st_size > ingest.MAX_FILE_BYTES:
            counts["skipped"] += 1
            problems.append(f"{rel}: larger than {ingest.MAX_FILE_BYTES // 1024 // 1024} MB")
            continue
        try:
            opts = ingest.Options(metadata={"size": size, "mtime": mtime, "source_path": rel})
            with _tx(job) as conn:
                result = ingest.store_file(conn, str(job["tenant_id"]), source["kb_id"], source, path,
                                           file.read_bytes(), None, opts)
            counts[result.status] += 1
            if result.status == "failed":
                problems.append(f"{rel}: {result.message}")
        except Exception as exc:
            counts["failed"] += 1
            problems.append(f"{rel}: {type(exc).__name__}: {exc}"[:200])
        if i % 50 == 49:
            heartbeat(job)

    if config.get("delete_missing", True):
        gone = [r["id"] for p, r in existing.items() if p not in seen and r["status"] != "deleted"]
        if gone:
            with _tx(job) as conn:
                counts["deleted"] = conn.execute(
                    "UPDATE rag.documents SET status = 'deleted', deleted_at = now() WHERE id = ANY(%s::uuid[]) "
                    "AND NOT rag.is_document_held(id)",      # held files stay until the hold is released (0011)
                    (gone,)).rowcount
    with _tx(job) as conn:
        conn.execute("""UPDATE rag.sources SET last_synced_at = now(), last_error = %s, sync_cursor = %s
                        WHERE id = %s""",
                     ("; ".join(problems)[:2000] or None, Jsonb({**counts, "folder": config.get("path", "")}),
                      source["id"]))
    if counts["stored"]:
        cache.notify_jobs(str(job["tenant_id"]), "parse", counts["stored"])
    return {**counts, "problems": problems[:20]}


# --------------------------------------------------------------------------- website sources (change 0028)

def sync_website(job: dict, source: dict) -> dict:
    """Read the source's website (crawl.py) and store its pages like uploads. Pages answering 404/410 are removed;
    pages no longer reached are removed only after a healthy crawl; pages on legal hold never."""
    try:
        st = crawl.settings(source["config"])
    except ValueError as exc:
        raise Permanent(f"Website settings: {exc}")
    with _tx(job) as conn:
        existing = {r["external_id"]: r for r in conn.execute(
            """SELECT id::text, external_id, status, metadata->>'etag' AS etag,
                      metadata->>'last_modified' AS last_modified, metadata->>'url' AS url
               FROM rag.documents WHERE source_id = %s""", (source["id"],)).fetchall()}
    known = {p: {"etag": r["etag"], "last_modified": r["last_modified"], "url": r["url"]}
             for p, r in existing.items() if r["status"] != "deleted"}
    counts = {"stored": 0, "unchanged": 0, "duplicate": 0, "skipped": 0, "failed": 0, "deleted": 0}
    problems: list[str] = []

    def store(page) -> None:
        """Called by the crawl for each page as soon as it is read, so documents aren't all held in memory."""
        if page.unchanged:
            counts["unchanged"] += 1
            return
        meta = {"url": page.url, "etag": page.etag, "last_modified": page.last_modified, "via": "website"}
        try:
            with _tx(job) as conn:
                stored = ingest.store_file(conn, str(job["tenant_id"]), source["kb_id"], source, page.path, page.content,
                                           page.content_type, ingest.Options(classification=st["classification"],
                                                                             metadata={k: v for k, v in meta.items() if v}))
                if page.title and stored.document_id:
                    conn.execute("UPDATE rag.documents SET title = %s WHERE id = %s", (page.title[:300], stored.document_id))
            counts[stored.status] = counts.get(stored.status, 0) + 1
            if stored.status == "failed":
                problems.append(f"{page.path}: {stored.message}"[:200])
        except Exception as exc:
            counts["failed"] += 1
            problems.append(f"{page.path}: {type(exc).__name__}"[:200])

    fetcher = crawl.fetcher()
    try:
        result = crawl.crawl(st["start_url"], st, fetcher, known, on_page=store,
                             heartbeat=(lambda: heartbeat(job)) if job.get("id") else None)
    finally:
        fetcher.close()
    counts["skipped"] += result.counts["skipped"]
    counts["failed"] += result.counts["failed"]
    problems = [p[:200] for p in result.problems] + problems

    remove = {p for p in result.gone if p in known}
    if result.healthy:
        remove |= {p for p in known if p not in result.seen}
    if remove:
        ids = [existing[p]["id"] for p in remove]
        with _tx(job) as conn:
            counts["deleted"] = conn.execute(
                "UPDATE rag.documents SET status = 'deleted', deleted_at = now() WHERE id = ANY(%s::uuid[]) "
                "AND NOT rag.is_document_held(id)", (ids,)).rowcount
    elif not result.healthy and result.reason:
        problems.insert(0, f"Nothing removed: {result.reason}.")
    summary = {**counts, "site": result.site, "healthy": result.healthy, "reason": result.reason,
               "read": result.counts["read"]}
    with _tx(job) as conn:
        conn.execute("""UPDATE rag.sources SET last_synced_at = now(), last_error = %s, sync_cursor = %s
                        WHERE id = %s""", ("; ".join(problems)[:2000] or None, Jsonb(summary), source["id"]))
    if counts["stored"]:
        cache.notify_jobs(str(job["tenant_id"]), "parse", counts["stored"])
    return {**summary, "problems": problems[:20]}


HANDLERS = {"parse": handle_parse, "chunk": handle_chunk, "embed": handle_embed, "sync_source": handle_sync_source,
            "extract_entities": handle_extract_entities, "compile_wiki": handle_compile_wiki, "lint_wiki": handle_lint_wiki,
            "run_eval": handle_run_eval, "load_tables": handle_load_tables}


# --------------------------------------------------------------------------- run loop

def run_job(job: dict) -> str:
    started = time.monotonic()
    job_type = job["job_type"]
    outcome, result, error = "succeeded", None, None
    try:
        handler = HANDLERS.get(job_type)
        if not handler:
            raise Permanent(f"'{job_type}' jobs aren't handled by this worker yet.")
        result = handler(job)
        with _tx(job) as conn:
            conn.execute("SELECT rag.complete_job(%s, true, %s)", (job["id"], Jsonb(result)))
    except (Permanent, parsers.UnsupportedFormat) as exc:
        outcome, error = "failed", str(exc)
        with _tx(job) as conn:
            conn.execute("""UPDATE rag.ingestion_jobs SET status = 'failed', error = %s, finished_at = now(),
                            locked_by = NULL WHERE id = %s""", (error, job["id"]))
        if job["document_id"]:
            set_document_status(job, "failed", error)
        if job["source_id"]:
            with _tx(job) as conn:
                conn.execute("UPDATE rag.sources SET last_error = %s WHERE id = %s", (error[:2000], job["source_id"]))
    except Exception as exc:  # retried with backoff by rag.complete_job
        log.exception("job %s (%s) failed", job["id"], job_type)
        error = f"{type(exc).__name__}: {exc}"[:2000]
        with _tx(job) as conn:
            outcome = conn.execute("SELECT rag.complete_job(%s, false, NULL, %s) AS o",
                                   (job["id"], error)).fetchone()["o"]
        if outcome == "failed" and job["document_id"]:
            set_document_status(job, "failed", error)
    seconds = round(time.monotonic() - started, 2)
    log.info("job %s %s %s in %ss %s", str(job["id"])[:8], job_type, outcome, seconds, error or "")
    langfuse.trace(f"ingest-{job_type}", input={"job_id": str(job["id"]), "document_id": str(job["document_id"]),
                                                "payload": job["payload"], "attempt": job["attempts"]},
                   output=result if outcome == "succeeded" else {"error": error, "outcome": outcome},
                   metadata={"tenant_id": str(job["tenant_id"]), "worker": WORKER_NAME, "seconds": seconds},
                   tags=["ingestion", job_type, outcome])
    return outcome


def run_once() -> str | None:
    """Claim and run one job. Returns its outcome, or None if the queue is empty."""
    job = claim_job()
    return run_job(job) if job else None


def local_models_to_prepare(conn) -> list[str]:
    """Ollama models this installation may use: local embedding models that are active or used by a knowledge base,
    and the Ollama models in the answer chains (change 0036: a fresh install has no knowledge bases yet, and without
    the local answer model it couldn't answer at all when no cloud key is set)."""
    rows = conn.execute("""SELECT DISTINCT m.* FROM rag.embedding_models m
                           WHERE m.status = 'active' OR EXISTS (
                               SELECT 1 FROM rag.knowledge_bases kb
                               WHERE m.id IN (kb.fallback_embedding_model_id, kb.embedding_model_id))""").fetchall()
    names = {m["name"] for m in rows if embeddings.is_local(m)}
    for var, default in (("GEN_CHAIN", llm.DEFAULT_GEN_CHAIN), ("REWRITE_CHAIN", llm.DEFAULT_REWRITE_CHAIN),
                         ("LOCAL_CHAIN", llm.DEFAULT_LOCAL_CHAIN)):
        names |= {m.name for m in llm.chain_from_env(var, default) if m.provider == "ollama"}
    return sorted(names)


def _prepare_local_models() -> None:
    with db.tx() as conn:
        names = local_models_to_prepare(conn)
    for name in names:
        for attempt in range(60):
            try:
                embeddings.ensure_ollama_model(name)
                break
            except embeddings.EmbeddingError as exc:
                log.warning("waiting for Ollama (%s)", exc)
                time.sleep(5)


def main() -> None:
    def stop(*_):
        global _stop
        _stop = True
        log.info("stopping after the current job")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    db.open_pool(timeout=60)
    storage.ensure_bucket()
    _prepare_local_models()
    log.info("worker %s started (Gemini %s, Langfuse %s)", WORKER_NAME,
             "configured" if embeddings.GEMINI_API_KEY else "NOT configured: local embeddings only",
             "configured" if langfuse.configured() else "not configured")

    pubsub = None
    try:
        pubsub = cache.r.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(cache.JOBS_CHANNEL)
    except Exception as exc:
        log.warning("Redis notifications unavailable, polling only: %s", exc)
        pubsub = None

    last_requeue = 0.0
    while not _stop:
        if time.monotonic() - last_requeue > 60:
            with db.tx() as conn:
                n = conn.execute("SELECT rag.requeue_stale_jobs() AS n").fetchone()["n"]
                due = conn.execute("SELECT rag.queue_scheduled_syncs() AS n").fetchone()["n"]
                closed = conn.execute("SELECT rag.close_interrupted_eval_runs() AS n").fetchone()["n"]
                dropped = tables.drop_orphan_tables(conn)        # query tables of deleted spreadsheets
            if dropped:
                log.info("dropped %s query table(s) of deleted spreadsheets", dropped)
            if closed:
                log.warning("closed %s interrupted evaluation run(s)", closed)
            if n:
                log.warning("requeued %s stale job(s)", n)
            if due:
                log.info("queued %s scheduled folder sync(s)", due)
            queue_nightly_evals()
            try:
                retention.run_due()                              # nightly retention rules (change 0011)
            except Exception as exc:                             # never let it break the job loop
                log.warning("retention run failed: %s", exc)
            last_requeue = time.monotonic()
        try:
            if run_once():
                continue
        except Exception:
            log.exception("worker loop error")
            time.sleep(5)
            continue
        # queue empty: wait for a notification or the poll interval
        if pubsub:
            try:
                pubsub.get_message(timeout=POLL_SECONDS)
                continue
            except Exception:
                pubsub = None
        time.sleep(POLL_SECONDS)
    db.close_pool()


if __name__ == "__main__":
    main()
