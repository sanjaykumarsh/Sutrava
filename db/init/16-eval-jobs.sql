-- 16: evaluation runs execute in the worker (job type run_eval), not in a console thread
-- Applied automatically by the migrate service (app/migrate.py).

ALTER TABLE rag.ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_job_type_check;
ALTER TABLE rag.ingestion_jobs ADD CONSTRAINT ingestion_jobs_job_type_check CHECK (job_type IN (
  'sync_source', 'parse', 'chunk', 'enrich', 'embed', 'extract_entities', 'compile_wiki', 'lint_wiki',
  'reindex', 'delete', 'permission_sync', 'run_eval'));
