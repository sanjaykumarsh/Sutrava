-- 08: ingestion worker support - Gemini primary + local fallback embeddings, job claiming
-- Apply to an existing database once with:
--   Get-Content db/init/08-ingestion-worker.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

-- 1. Gemini embeddings (1536 of its 3072 dimensions, so it fits a regular HNSW vector index)
INSERT INTO embedding_models (provider, name, dimensions, distance, modality, notes)
VALUES ('google', 'gemini-embedding-001', 1536, 'cosine', 'text',
        'Primary. Google API; output_dimensionality=1536, vectors normalised.')
ON CONFLICT (provider, name, dimensions) DO NOTHING;
SELECT create_embedding_index(id) FROM embedding_models WHERE provider = 'google' AND name = 'gemini-embedding-001';

UPDATE embedding_models SET notes = 'Fallback. Runs locally in the Ollama container; private and always available.'
WHERE provider = 'baai' AND name = 'bge-m3';

-- 2. Every knowledge base: primary model (embedding_model_id) + fallback model.
--    Chunks are embedded with BOTH, so search can switch models without missing documents.
ALTER TABLE knowledge_bases ADD COLUMN fallback_embedding_model_id int REFERENCES embedding_models(id);

UPDATE knowledge_bases
SET fallback_embedding_model_id = (SELECT id FROM embedding_models WHERE provider = 'baai' AND name = 'bge-m3'),
    embedding_model_id = (SELECT id FROM embedding_models WHERE provider = 'google' AND name = 'gemini-embedding-001');

ALTER TABLE knowledge_bases ADD CONSTRAINT knowledge_bases_fallback_differs
  CHECK (fallback_embedding_model_id IS NULL OR fallback_embedding_model_id <> embedding_model_id);

-- 3. Parsing details on each version
ALTER TABLE document_versions ADD COLUMN parsed_at timestamptz;
ALTER TABLE document_versions ADD COLUMN parse_error text;

-- 4. Job claiming for workers.
-- Workers run as rag_ingest, which is tenant-isolated by row-level security. To find work across all
-- tenants they call this one SECURITY DEFINER function; everything else they do runs under the job's
-- own tenant context, so a bug in a worker still can't touch another tenant's data.
CREATE FUNCTION claim_jobs_any(p_worker text, p_job_types text[] DEFAULT NULL, p_limit int DEFAULT 1)
RETURNS SETOF ingestion_jobs
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  UPDATE rag.ingestion_jobs j
  SET status = 'running', locked_by = p_worker, locked_at = now(), started_at = now(), attempts = j.attempts + 1
  WHERE j.id IN (
    SELECT id FROM rag.ingestion_jobs
    WHERE status = 'queued' AND run_after <= now()
      AND (p_job_types IS NULL OR job_type = ANY (p_job_types))
    ORDER BY priority DESC, created_at
    FOR UPDATE SKIP LOCKED
    LIMIT p_limit)
  RETURNING j.*
$$;

-- Jobs whose worker died mid-way go back to the queue
CREATE FUNCTION requeue_stale_jobs(p_older_than interval DEFAULT '30 minutes') RETURNS int
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  WITH r AS (
    UPDATE rag.ingestion_jobs SET status = 'queued', locked_by = NULL, error = 'requeued: worker stopped responding'
    WHERE status = 'running' AND locked_at < now() - p_older_than RETURNING 1)
  SELECT count(*)::int FROM r
$$;

REVOKE EXECUTE ON FUNCTION claim_jobs_any(text, text[], int), requeue_stale_jobs(interval) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION claim_jobs_any(text, text[], int), requeue_stale_jobs(interval) TO rag_ingest, rag_console;
