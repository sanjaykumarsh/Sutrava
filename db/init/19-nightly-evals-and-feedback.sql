-- 19: nightly evaluation runs, and thumbs-down feedback becoming draft eval cases
-- Applied automatically by the migrate service.

SET search_path = rag, public;

ALTER TABLE eval_datasets ADD COLUMN IF NOT EXISTS nightly boolean NOT NULL DEFAULT false;
ALTER TABLE eval_datasets ADD COLUMN IF NOT EXISTS collect_feedback boolean NOT NULL DEFAULT false;
ALTER TABLE eval_cases ADD COLUMN IF NOT EXISTS source_message_id uuid;   -- the answer a 👎 was given to

-- Queue tonight's run for every dataset with nightly = true that has no scheduled run since p_since
-- (today's scheduled time) and nothing running. Called by the worker about once a minute after that
-- time; SECURITY DEFINER because the worker's role only sees one tenant at a time. Returns runs queued.
CREATE OR REPLACE FUNCTION queue_nightly_evals(p_since timestamptz, p_label text)
RETURNS int LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE r record; v_run uuid; n int := 0;
BEGIN
  PERFORM pg_advisory_xact_lock(7412019);           -- several workers: queue once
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
REVOKE ALL ON FUNCTION queue_nightly_evals(timestamptz, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION queue_nightly_evals(timestamptz, text) TO rag_ingest, rag_console;

-- A thumbs-down becomes an inactive draft case in the knowledge base's dataset that collects feedback.
-- The question is the standalone (rewritten) one when there was history, else the user's message. It is
-- asked as the person who gave the feedback, so their permissions apply when it runs. A draft has no
-- checks yet: an admin adds what a good answer must contain before approving it.
CREATE OR REPLACE FUNCTION trg_feedback_to_eval_draft() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE v_msg record; v_q text; v_ds uuid; v_files text;
BEGIN
  IF NEW.rating <> -1 THEN RETURN NULL; END IF;
  SELECT m.conversation_id, m.created_at, m.rewritten_query, c.knowledge_base_id INTO v_msg
  FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE m.id = NEW.message_id;
  IF NOT FOUND THEN RETURN NULL; END IF;
  SELECT s.id INTO v_ds FROM eval_datasets s
  WHERE s.knowledge_base_id = v_msg.knowledge_base_id AND s.collect_feedback ORDER BY s.created_at LIMIT 1;
  IF v_ds IS NULL THEN RETURN NULL; END IF;
  v_q := coalesce(v_msg.rewritten_query,
                  (SELECT content FROM messages WHERE conversation_id = v_msg.conversation_id AND role = 'user'
                     AND created_at <= v_msg.created_at ORDER BY created_at DESC LIMIT 1));
  IF v_q IS NULL OR EXISTS (SELECT 1 FROM eval_cases WHERE dataset_id = v_ds AND lower(question) = lower(v_q)) THEN
    RETURN NULL;
  END IF;
  SELECT string_agg(DISTINCT d.external_id, ', ') INTO v_files
  FROM message_citations mc JOIN chunks ch ON ch.id = mc.chunk_id JOIN documents d ON d.id = ch.document_id
  WHERE mc.message_id = NEW.message_id;
  INSERT INTO eval_cases (tenant_id, dataset_id, question, asked_as, category, tags, notes, is_active, source_message_id)
  VALUES (NEW.tenant_id, v_ds, left(v_q, 1000), NEW.principal_key, 'feedback', ARRAY['draft', 'feedback'],
          left(format('thumbs down%s%s, %s. The answer cited: %s', coalesce(' (' || NEW.reason || ')', ''),
                      coalesce(': ' || NEW.comment, ''), to_char(NEW.created_at, 'YYYY-MM-DD'), coalesce(v_files, 'nothing')), 1000),
          false, NEW.message_id);
  RETURN NULL;
END $$;

DROP TRIGGER IF EXISTS trg_feedback_eval_draft ON feedback;
CREATE TRIGGER trg_feedback_eval_draft AFTER INSERT OR UPDATE OF rating ON feedback
  FOR EACH ROW EXECUTE FUNCTION trg_feedback_to_eval_draft();
