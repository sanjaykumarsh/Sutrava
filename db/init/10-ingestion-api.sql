-- 10: ingestion API and folder sources
-- Apply to an existing database once with:
--   Get-Content db/init/10-ingestion-api.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

-- 1. API key scopes: 'query' (ask, search, own conversations) and 'ingest' (add, list, delete documents)
ALTER TABLE api_keys ADD COLUMN scopes text[] NOT NULL DEFAULT '{query}';
ALTER TABLE api_keys ADD CONSTRAINT api_keys_scopes_check CHECK (scopes <@ ARRAY['query', 'ingest']::text[] AND scopes <> '{}');

DROP FUNCTION authenticate_api_key(text);
CREATE FUNCTION authenticate_api_key(p_key_hash text)
RETURNS TABLE (key_id uuid, tenant_id uuid, principal_key text, scopes text[])
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  UPDATE rag.api_keys k SET last_used_at = now()
  WHERE k.key_hash = p_key_hash AND k.revoked_at IS NULL AND (k.expires_at IS NULL OR k.expires_at > now())
  RETURNING k.id, k.tenant_id, k.principal_key, k.scopes
$$;
REVOKE EXECUTE ON FUNCTION authenticate_api_key(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION authenticate_api_key(text) TO rag_app, rag_ingest;

-- 2. Folder sources: config {"path": "handbook", "interval_minutes": 60, "delete_missing": true}
--    'path' is relative to the inbox folder mounted into the worker (INBOX_DIR in .env).
--    Scheduled sources are synced every interval_minutes. The worker calls this every minute;
--    it queues a sync for every due source in any tenant that has no sync waiting already.
CREATE FUNCTION queue_scheduled_syncs() RETURNS int
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  WITH due AS (
    INSERT INTO rag.ingestion_jobs (tenant_id, source_id, job_type, priority, payload)
    SELECT s.tenant_id, s.id, 'sync_source', 2, '{"reason": "scheduled"}'
    FROM rag.sources s
    WHERE s.sync_mode = 'scheduled' AND s.status = 'active' AND s.kind = 'filesystem'
      AND (s.last_synced_at IS NULL OR
           s.last_synced_at < now() - make_interval(mins => greatest(coalesce((s.config->>'interval_minutes')::int, 60), 1)))
      AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j WHERE j.source_id = s.id AND j.job_type = 'sync_source'
                        AND j.status IN ('queued', 'running'))
    RETURNING 1)
  SELECT count(*)::int FROM due
$$;
REVOKE EXECUTE ON FUNCTION queue_scheduled_syncs() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION queue_scheduled_syncs() TO rag_ingest, rag_console;
