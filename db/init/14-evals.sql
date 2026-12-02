-- 14: evaluation sets - richer expectations per case, run status
-- Apply to an existing database once with:
--   Get-Content db/init/14-evals.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

-- What a case checks (all optional; a case passes when every check it has passes)
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS expected_files   text[] NOT NULL DEFAULT '{}';  -- file names (external_id), survive re-ingestion
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS must_include     text[] NOT NULL DEFAULT '{}';  -- facts the answer must contain
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS must_not_include text[] NOT NULL DEFAULT '{}';  -- text that must never appear (leaks)
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS expected_privacy text CHECK (expected_privacy IN ('standard', 'local_only'));
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS expect_flagged   boolean;                         -- guard should flag the question
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS notes            text;
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS is_active        boolean NOT NULL DEFAULT true;
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS created_at       timestamptz NOT NULL DEFAULT now();
CREATE INDEX IF NOT EXISTS eval_cases_dataset_idx ON eval_cases (dataset_id);

ALTER TABLE eval_runs ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'running'
  CHECK (status IN ('running', 'succeeded', 'failed'));
ALTER TABLE eval_runs ADD COLUMN IF NOT EXISTS error text;
ALTER TABLE eval_runs ADD COLUMN IF NOT EXISTS started_by text;
CREATE INDEX IF NOT EXISTS eval_runs_dataset_idx ON eval_runs (dataset_id, started_at DESC);

ALTER TABLE eval_results ADD COLUMN IF NOT EXISTS passed     boolean;
ALTER TABLE eval_results ADD COLUMN IF NOT EXISTS trace_id   text;
ALTER TABLE eval_results ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now();
