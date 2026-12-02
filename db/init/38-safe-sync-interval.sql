-- 38: one bad interval_minutes can't stop scheduled syncs (change 0028, found in review)
-- Applied automatically by the migrate service.
--
-- queue_scheduled_syncs() runs for every tenant at once. With migration 37 it cast config.interval_minutes to int,
-- so a single source with a value like "60.5" or "soon" made the whole function fail, and no tenant's sources
-- synced. The console now refuses such values; here the cast is also made safe: anything that isn't a whole number
-- falls back to the default.

SET search_path = rag, public;

CREATE OR REPLACE FUNCTION queue_scheduled_syncs() RETURNS int
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  WITH due AS (
    INSERT INTO rag.ingestion_jobs (tenant_id, source_id, job_type, priority, payload)
    SELECT s.tenant_id, s.id, 'sync_source', 2, '{"reason": "scheduled"}'
    FROM rag.sources s
    WHERE s.sync_mode = 'scheduled' AND s.status = 'active' AND s.kind IN ('filesystem', 'web')
      AND (s.last_synced_at IS NULL OR
           s.last_synced_at < now() - make_interval(mins => greatest(
             CASE WHEN s.config->>'interval_minutes' ~ '^[0-9]{1,6}$' THEN (s.config->>'interval_minutes')::int
                  WHEN s.kind = 'web' THEN 1440 ELSE 60 END,
             CASE s.kind WHEN 'web' THEN 15 ELSE 1 END)))
      AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j WHERE j.source_id = s.id AND j.job_type = 'sync_source'
                        AND j.status IN ('queued', 'running'))
    RETURNING 1)
  SELECT count(*)::int FROM due
$$;
REVOKE EXECUTE ON FUNCTION queue_scheduled_syncs() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION queue_scheduled_syncs() TO rag_ingest, rag_console;
