-- 27: questions over spreadsheets (change 0007)
-- Applied automatically by the migrate service.
--
-- Each sheet of an ingested .xlsx / .xls / .csv with a header row is also loaded into a typed table in the
-- rag_data schema (by the worker, as rag_ingest), and registered in rag.structured_datasets with the
-- document's permissions and classification. Questions about counts, totals, averages, rankings or date
-- ranges are answered from one model-written SELECT, which runs:
--   * as rag_sql, a role that can only read rag_data (no rag schema, no writes),
--   * in a read-only transaction with a 5 s statement timeout and a row cap,
--   * only on tables of datasets the asker can see (row-level security on structured_datasets), which the
--     application checks with a SQL parser before running anything.

SET search_path = rag, public;

CREATE SCHEMA IF NOT EXISTS rag_data AUTHORIZATION rag_ingest;
REVOKE ALL ON SCHEMA rag_data FROM PUBLIC;

DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_sql') THEN
    CREATE ROLE rag_sql NOLOGIN;
  END IF;
END $$;
GRANT USAGE ON SCHEMA rag_data TO rag_sql;
GRANT SELECT ON ALL TABLES IN SCHEMA rag_data TO rag_sql;
ALTER DEFAULT PRIVILEGES FOR ROLE rag_ingest IN SCHEMA rag_data GRANT SELECT ON TABLES TO rag_sql;
-- the query API (and the console, for previews) switch to rag_sql with SET LOCAL ROLE for the query only
GRANT rag_sql TO rag_app, rag_console;
GRANT USAGE ON SCHEMA rag_data TO rag_console;

-- link a dataset to the document and sheet it came from, and keep its classification
ALTER TABLE structured_datasets
  ADD COLUMN IF NOT EXISTS document_id uuid REFERENCES documents (id) ON DELETE CASCADE,
  ADD COLUMN IF NOT EXISTS sheet text,
  ADD COLUMN IF NOT EXISTS table_name text,
  ADD COLUMN IF NOT EXISTS columns jsonb NOT NULL DEFAULT '[]',
  ADD COLUMN IF NOT EXISTS row_count integer NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS classification text NOT NULL DEFAULT 'internal',
  ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now();
CREATE UNIQUE INDEX IF NOT EXISTS structured_datasets_table_name_key ON structured_datasets (table_name)
  WHERE table_name IS NOT NULL;

-- a dataset follows its document: permissions and classification change with it; a deleted document's
-- datasets go (their tables are dropped by the worker's maintenance, which owns them)
CREATE OR REPLACE FUNCTION sync_document_datasets() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
BEGIN
  IF NEW.status = 'deleted' THEN
    DELETE FROM rag.structured_datasets WHERE document_id = NEW.id;
  ELSIF NEW.acl IS DISTINCT FROM OLD.acl OR NEW.classification IS DISTINCT FROM OLD.classification THEN
    UPDATE rag.structured_datasets SET acl = NEW.acl, classification = NEW.classification, updated_at = now()
    WHERE document_id = NEW.id;
  END IF;
  RETURN NULL;
END $$;
-- Tables whose dataset row is gone, across tenants. SECURITY DEFINER because the worker's maintenance runs
-- without a tenant, and row-level security would otherwise hide every dataset and make every table look orphaned.
CREATE OR REPLACE FUNCTION orphan_data_tables() RETURNS SETOF text
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT c.relname::text FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
  WHERE n.nspname = 'rag_data' AND c.relkind = 'r'
    AND NOT EXISTS (SELECT 1 FROM rag.structured_datasets d WHERE d.table_name = c.relname)
$$;
REVOKE ALL ON FUNCTION orphan_data_tables() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION orphan_data_tables() TO rag_ingest;

DROP TRIGGER IF EXISTS trg_sync_document_datasets ON documents;
CREATE TRIGGER trg_sync_document_datasets AFTER UPDATE OF acl, classification, status ON documents
  FOR EACH ROW EXECUTE FUNCTION sync_document_datasets();

-- a job that (re)loads one document's query tables without re-parsing, re-chunking or re-embedding it
ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_job_type_check;
ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_job_type_check CHECK (job_type IN
  ('sync_source', 'parse', 'chunk', 'enrich', 'embed', 'extract_entities', 'compile_wiki', 'lint_wiki', 'reindex',
   'delete', 'permission_sync', 'run_eval', 'load_tables'));

-- query tables are always owned by rag_ingest: the loader switches to it (SET LOCAL ROLE) even when the console
-- or a test runs a worker step, so the worker can later replace or drop every table
GRANT rag_ingest TO rag_console;
