-- 20: evaluation runs left 'running' with nothing executing them are closed as interrupted
-- Applied automatically by the migrate service.
--
-- A run whose executor died (a console thread before runs moved to the worker, or a run_eval job that
-- ended without finishing the run) stayed 'running' forever, and "nothing running" is a condition for
-- queueing tonight's run, so it blocked the nightly schedule. Before queueing, runs that are 'running',
-- started over an hour ago and have no queued or running run_eval job are marked failed.

SET search_path = rag, public;

CREATE OR REPLACE FUNCTION close_interrupted_eval_runs() RETURNS int
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  WITH closed AS (
    UPDATE eval_runs r SET status = 'failed', finished_at = now(),
           error = 'interrupted: nothing was running it any more (closed automatically)'
    WHERE r.status = 'running' AND r.started_at < now() - interval '1 hour'
      AND NOT EXISTS (SELECT 1 FROM ingestion_jobs j
                      WHERE j.job_type = 'run_eval' AND j.status IN ('queued', 'running')
                        AND j.payload ->> 'run_id' = r.id::text)
    RETURNING 1)
  SELECT count(*)::int FROM closed;
$$;
REVOKE ALL ON FUNCTION close_interrupted_eval_runs() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION close_interrupted_eval_runs() TO rag_ingest, rag_console;

CREATE OR REPLACE FUNCTION queue_nightly_evals(p_since timestamptz, p_label text)
RETURNS int LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE r record; v_run uuid; n int := 0;
BEGIN
  PERFORM pg_advisory_xact_lock(7412019);           -- several workers: queue once
  PERFORM close_interrupted_eval_runs();
  FOR r IN
    SELECT s.id, s.tenant_id, kb.config FROM eval_datasets s JOIN knowledge_bases kb ON kb.id = s.knowledge_base_id
    WHERE s.nightly
      AND EXISTS (SELECT 1 FROM eval_cases c WHERE c.dataset_id = s.id AND c.is_active)
      AND NOT EXISTS (SELECT 1 FROM eval_runs x WHERE x.dataset_id = s.id
                      AND ((x.started_by = 'schedule' AND x.started_at >= p_since) OR x.status = 'running'))
  LOOP
    INSERT INTO eval_runs (tenant_id, dataset_id, label, config, status, started_by)
    VALUES (r.tenant_id, r.id, p_label, jsonb_build_object('kb_config', r.config, 'scheduled', true), 'running', 'schedule')
    RETURNING id INTO v_run;
    INSERT INTO ingestion_jobs (tenant_id, job_type, priority, payload)
    VALUES (r.tenant_id, 'run_eval', 1, jsonb_build_object('run_id', v_run));
    n := n + 1;
  END LOOP;
  RETURN n;
END $$;
