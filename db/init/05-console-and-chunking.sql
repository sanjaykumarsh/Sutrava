-- 05: admin console role + configurable chunking strategies
-- Runs automatically on a fresh volume. On an existing database apply it once with:
--   Get-Content db/init/05-console-and-chunking.sql -Raw |
--     docker exec -i rag-postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1'

SET search_path = rag, public;

-- =====================================================================
-- Admin console role: a platform operator that manages every tenant.
-- BYPASSRLS (sees all tenants) but is NOT a superuser: it cannot change the schema,
-- cannot read or edit the audit log contents, and every change it makes is audited.
-- =====================================================================
\getenv console_pw RAG_CONSOLE_PASSWORD
CREATE ROLE rag_console LOGIN BYPASSRLS PASSWORD :'console_pw';
ALTER ROLE rag_console SET statement_timeout = '60s';
GRANT USAGE ON SCHEMA rag TO rag_console;

-- Index creation needs table ownership, so this one function runs as its owner
ALTER FUNCTION create_embedding_index(int, int, int) SECURITY DEFINER SET search_path = rag, public;
REVOKE EXECUTE ON FUNCTION create_embedding_index(int, int, int) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION create_embedding_index(int, int, int) TO rag_console;

-- =====================================================================
-- Chunking strategies: named, reusable chunking configurations.
-- Global presets have tenant_id NULL; tenants can add their own.
-- Resolution order for a document: source override -> knowledge base -> global default.
-- =====================================================================
CREATE TABLE chunking_strategies (
  id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id    uuid REFERENCES tenants(id) ON DELETE CASCADE,
  name         text NOT NULL,
  method       text NOT NULL CHECK (method IN (
                 'fixed', 'recursive', 'sentence', 'structure', 'markdown', 'page',
                 'semantic', 'parent_child', 'code', 'qa', 'table')),
  params       jsonb NOT NULL DEFAULT '{}',
  description  text,
  is_default   boolean NOT NULL DEFAULT false,
  created_at   timestamptz NOT NULL DEFAULT now(),
  updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX ON chunking_strategies (coalesce(tenant_id, '00000000-0000-0000-0000-000000000000'), name);
CREATE UNIQUE INDEX ON chunking_strategies (coalesce(tenant_id, '00000000-0000-0000-0000-000000000000')) WHERE is_default;
CREATE TRIGGER trg_chunking_strategies_updated_at BEFORE UPDATE ON chunking_strategies
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

ALTER TABLE knowledge_bases ADD COLUMN chunking_strategy_id uuid REFERENCES chunking_strategies(id) ON DELETE SET NULL;
ALTER TABLE sources         ADD COLUMN chunking_strategy_id uuid REFERENCES chunking_strategies(id) ON DELETE SET NULL;
-- Which strategy produced each chunk, and a fingerprint of its params at that time,
-- so the console can show which documents are out of date after an edit.
ALTER TABLE chunks ADD COLUMN chunking_strategy_id uuid REFERENCES chunking_strategies(id) ON DELETE SET NULL;
ALTER TABLE chunks ADD COLUMN chunking_params_hash text;

-- Strategy that applies to a document
CREATE FUNCTION effective_chunking_strategy(p_document_id uuid) RETURNS uuid LANGUAGE sql STABLE AS $$
  SELECT coalesce(s.chunking_strategy_id, kb.chunking_strategy_id,
                  (SELECT cs.id FROM rag.chunking_strategies cs
                   WHERE cs.is_default AND (cs.tenant_id = d.tenant_id OR cs.tenant_id IS NULL)
                   ORDER BY cs.tenant_id NULLS LAST LIMIT 1))
  FROM rag.documents d
  JOIN rag.sources s ON s.id = d.source_id
  JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
  WHERE d.id = p_document_id
$$;

ALTER TABLE chunking_strategies ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_or_global ON chunking_strategies TO rag_app, rag_ingest
  USING (tenant_id IS NULL OR tenant_id = (SELECT current_tenant()))
  WITH CHECK (tenant_id = (SELECT current_tenant()));

CREATE TRIGGER trg_audit_chunking_strategies AFTER INSERT OR UPDATE OR DELETE ON chunking_strategies
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();
CREATE TRIGGER trg_audit_knowledge_bases AFTER INSERT OR UPDATE OR DELETE ON knowledge_bases
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();

-- The audit trigger reads NEW.tenant_id; global presets have none, which is fine (NULL).

-- =====================================================================
-- Grants
-- =====================================================================
GRANT SELECT ON chunking_strategies TO rag_app, rag_ingest;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA rag TO rag_console;
REVOKE INSERT, UPDATE, DELETE ON audit_log FROM rag_console;   -- read-only audit view

-- =====================================================================
-- Global preset strategies
-- =====================================================================
INSERT INTO chunking_strategies (name, method, is_default, description, params) VALUES
  ('Structure-aware', 'structure', true,
   'Splits on headings and sections first, keeps tables whole, then packs paragraphs up to the size limit. Best general default.',
   '{"max_tokens": 600, "min_tokens": 80, "overlap_tokens": 60, "keep_tables_whole": true, "add_context_prefix": true}'),
  ('Fixed size', 'fixed', false,
   'Equal-size windows with overlap. Simple and predictable; ignores document structure.',
   '{"max_tokens": 512, "overlap_tokens": 64}'),
  ('Recursive', 'recursive', false,
   'Tries paragraph breaks, then lines, then sentences, then words until pieces fit.',
   '{"max_tokens": 800, "overlap_tokens": 100, "separators": ["\n\n", "\n", ". ", " "]}'),
  ('Sentence window', 'sentence', false,
   'Groups whole sentences. Good for precise fact lookup.',
   '{"sentences_per_chunk": 5, "overlap_sentences": 1, "max_tokens": 400}'),
  ('Markdown headings', 'markdown', false,
   'One chunk per Markdown section (#, ##, ###), split further if too long. For docs and wikis.',
   '{"heading_levels": [1, 2, 3], "max_tokens": 1000, "overlap_tokens": 50}'),
  ('Page', 'page', false,
   'One chunk per page (form-feed separated). For slides, forms and scanned documents.',
   '{"max_tokens": 1500}'),
  ('Semantic', 'semantic', false,
   'Starts a new chunk where the topic changes between sentences. Preview uses word overlap; production uses embeddings.',
   '{"max_tokens": 800, "min_tokens": 100, "breakpoint_percentile": 85}'),
  ('Parent-child', 'parent_child', false,
   'Small child chunks for precise search, linked to larger parent sections sent to the LLM.',
   '{"parent_max_tokens": 1500, "child_max_tokens": 300, "child_overlap_tokens": 40}'),
  ('Source code', 'code', false,
   'Splits on function and class boundaries.',
   '{"max_tokens": 1200, "overlap_tokens": 0}'),
  ('FAQ / Q&A', 'qa', false,
   'One chunk per question and its answer.',
   '{"question_pattern": "^(Q:|Question:|\\d+\\.|#+ ).*\\?\\s*$", "max_tokens": 600}'),
  ('Table rows', 'table', false,
   'CSV/table data in row groups, repeating the header row in every chunk.',
   '{"rows_per_chunk": 25, "max_tokens": 1000}');

UPDATE knowledge_bases SET chunking_strategy_id = (SELECT id FROM chunking_strategies WHERE name = 'Structure-aware' AND tenant_id IS NULL);
