-- 37: website sources (change 0028)
-- Applied automatically by the migrate service.
--
-- A source of kind 'web' reads one public website (admin/app/crawl.py) and, like folder sources, can sync on a
-- schedule. Folder sources keep their default of every 60 minutes; website sources default to once a day
-- (config.interval_minutes, at least 15).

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
             coalesce((s.config->>'interval_minutes')::int, CASE s.kind WHEN 'web' THEN 1440 ELSE 60 END),
             CASE s.kind WHEN 'web' THEN 15 ELSE 1 END)))
      AND NOT EXISTS (SELECT 1 FROM rag.ingestion_jobs j WHERE j.source_id = s.id AND j.job_type = 'sync_source'
                        AND j.status IN ('queued', 'running'))
    RETURNING 1)
  SELECT count(*)::int FROM due
$$;
REVOKE EXECUTE ON FUNCTION queue_scheduled_syncs() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION queue_scheduled_syncs() TO rag_ingest, rag_console;
