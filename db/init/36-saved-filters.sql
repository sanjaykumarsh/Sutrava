-- 36: saved filters and the search scope (change 0027)
-- Applied automatically by the migrate service.
--
-- Each person can save named filters (folders and/or tags) per knowledge base and ask within one. A chosen filter
-- becomes the request's search scope: rag.set_search_scope() sets transaction-local settings, and the restrictive
-- search_scope policies below hide every document, passage, spreadsheet table and wiki page outside it. Search and
-- answers need no other change, and the permission policies still apply on top: a filter only narrows.
--
-- Matching: a document is in scope when its external_id is a chosen folder or lies below one ("<folder>/…"), and,
-- when tags are chosen, it has one of them. Wiki documents (metadata.wiki) and wiki pages are left out, because
-- they summarise documents from many folders. Feedback on a filtered answer drafts no eval case, because the case
-- would be replayed against the whole knowledge base.

SET search_path = rag, public;

CREATE TABLE IF NOT EXISTS saved_filters (
  id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id          uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
  knowledge_base_id  uuid NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  principal_key      text NOT NULL,
  name               text NOT NULL CHECK (length(name) BETWEEN 1 AND 80),
  folders            text[] NOT NULL DEFAULT '{}' CHECK (cardinality(folders) <= 50),
  tags               text[] NOT NULL DEFAULT '{}' CHECK (cardinality(tags) <= 50),
  created_at         timestamptz NOT NULL DEFAULT now(),
  updated_at         timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, principal_key, knowledge_base_id, name)
);

ALTER TABLE saved_filters ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON saved_filters;
CREATE POLICY tenant_isolation ON saved_filters TO rag_app, rag_ingest
  USING (tenant_id = (SELECT rag.current_tenant()))
  WITH CHECK (tenant_id = (SELECT rag.current_tenant()));
DROP POLICY IF EXISTS own_rows ON saved_filters;
CREATE POLICY own_rows ON saved_filters AS RESTRICTIVE TO rag_app
  USING (principal_key = (SELECT rag.current_actor()))
  WITH CHECK (principal_key = (SELECT rag.current_actor()));
GRANT SELECT, INSERT, UPDATE, DELETE ON saved_filters TO rag_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON saved_filters TO rag_ingest;

-- --------------------------------------------------------------------------- the search scope

CREATE OR REPLACE FUNCTION set_search_scope(p_folders text[], p_tags text[]) RETURNS void
LANGUAGE sql AS $$
  SELECT set_config('app.scope_folders', to_jsonb(coalesce(p_folders, '{}'))::text, true),
         set_config('app.scope_tags', to_jsonb(coalesce(p_tags, '{}'))::text, true),
         set_config('app.scoped', '1', true);
$$;

CREATE OR REPLACE FUNCTION scope_active() RETURNS boolean LANGUAGE sql STABLE AS $$
  SELECT coalesce(current_setting('app.scoped', true), '') = '1'
$$;

CREATE OR REPLACE FUNCTION scope_folders() RETURNS text[] LANGUAGE sql STABLE AS $$
  SELECT coalesce(ARRAY(SELECT jsonb_array_elements_text(NULLIF(current_setting('app.scope_folders', true), '')::jsonb)),
                  '{}')
$$;

CREATE OR REPLACE FUNCTION scope_tags() RETURNS text[] LANGUAGE sql STABLE AS $$
  SELECT coalesce(ARRAY(SELECT jsonb_array_elements_text(NULLIF(current_setting('app.scope_tags', true), '')::jsonb)),
                  '{}')
$$;

-- Literal prefix match (no LIKE, so % and _ in folder names are ordinary characters).
CREATE OR REPLACE FUNCTION in_scope(p_external_id text, p_tags text[], p_metadata jsonb) RETURNS boolean
LANGUAGE sql STABLE AS $$
  SELECT coalesce(p_metadata->>'wiki', '') <> 'true'
     AND (cardinality(rag.scope_folders()) = 0
          OR EXISTS (SELECT 1 FROM unnest(rag.scope_folders()) AS f
                     WHERE p_external_id = f OR left(p_external_id, length(f) + 1) = f || '/'))
     AND (cardinality(rag.scope_tags()) = 0 OR coalesce(p_tags, '{}') && rag.scope_tags())
$$;

DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['documents', 'chunks', 'structured_datasets', 'wiki_pages'] LOOP
    EXECUTE format('DROP POLICY IF EXISTS search_scope ON rag.%I', t);
  END LOOP;
END $$;

CREATE POLICY search_scope ON documents AS RESTRICTIVE FOR SELECT TO rag_app
  USING (NOT (SELECT rag.scope_active()) OR rag.in_scope(external_id, tags, metadata));
CREATE POLICY search_scope ON chunks AS RESTRICTIVE FOR SELECT TO rag_app
  USING (NOT (SELECT rag.scope_active()) OR EXISTS (SELECT 1 FROM rag.documents d WHERE d.id = document_id));
CREATE POLICY search_scope ON structured_datasets AS RESTRICTIVE FOR SELECT TO rag_app
  USING (NOT (SELECT rag.scope_active())
         OR (document_id IS NOT NULL AND EXISTS (SELECT 1 FROM rag.documents d WHERE d.id = document_id)));
CREATE POLICY search_scope ON wiki_pages AS RESTRICTIVE FOR SELECT TO rag_app
  USING (NOT (SELECT rag.scope_active()));

-- --------------------------------------------------------------------------- feedback drafts skip filtered answers

CREATE OR REPLACE FUNCTION trg_feedback_to_eval_draft() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE v_msg record; v_q text; v_ds uuid; v_files text;
BEGIN
  IF NEW.rating <> -1 THEN RETURN NULL; END IF;
  SELECT m.conversation_id, m.created_at, m.rewritten_query, m.flags, c.knowledge_base_id INTO v_msg
  FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE m.id = NEW.message_id;
  IF NOT FOUND THEN RETURN NULL; END IF;
  -- change 0027: an answer from a saved filter would be replayed against the whole knowledge base
  IF coalesce(v_msg.flags, '{}'::jsonb) ? 'search_scope' THEN RETURN NULL; END IF;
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
