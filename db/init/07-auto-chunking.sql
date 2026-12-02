-- 07: automatic (content-based) chunking
-- Apply to an existing database once with:
--   Get-Content db/init/07-auto-chunking.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

-- 1. Allow the 'auto' method
ALTER TABLE chunking_strategies DROP CONSTRAINT chunking_strategies_method_check;
ALTER TABLE chunking_strategies ADD CONSTRAINT chunking_strategies_method_check CHECK (method IN (
  'auto', 'fixed', 'recursive', 'sentence', 'structure', 'markdown', 'page',
  'semantic', 'parent_child', 'code', 'qa', 'table'));

-- 2. Per-document override (wins over source and knowledge base), and the recorded decision.
--    chunking_decision is written by the chunker each time it runs, e.g.
--    {"strategy_id": "...", "method": "table", "reason": "94% of lines are table rows",
--     "confidence": 0.94, "signals": {...}, "decided_at": "..."}
ALTER TABLE documents ADD COLUMN chunking_strategy_id uuid REFERENCES chunking_strategies(id) ON DELETE SET NULL;
ALTER TABLE documents ADD COLUMN chunking_decision jsonb;

-- 3. Resolution order: document -> source -> knowledge base -> tenant default -> global default
CREATE OR REPLACE FUNCTION effective_chunking_strategy(p_document_id uuid) RETURNS uuid LANGUAGE sql STABLE AS $$
  SELECT coalesce(d.chunking_strategy_id, s.chunking_strategy_id, kb.chunking_strategy_id,
                  (SELECT cs.id FROM rag.chunking_strategies cs
                   WHERE cs.is_default AND (cs.tenant_id = d.tenant_id OR cs.tenant_id IS NULL)
                   ORDER BY cs.tenant_id NULLS LAST LIMIT 1))
  FROM rag.documents d
  JOIN rag.sources s ON s.id = d.source_id
  JOIN rag.knowledge_bases kb ON kb.id = d.knowledge_base_id
  WHERE d.id = p_document_id
$$;

-- 4. Global preset. Not the default: assign it to a knowledge base (or make it default) to use it.
INSERT INTO chunking_strategies (name, method, is_default, description, params) VALUES
  ('Automatic (content-based)', 'auto', false,
   'Inspects each document (file type, tables, code, Q&A pairs, pages, headings, length) and picks the best '
   || 'method, recording the reason. Overrides set parameters for the method it picks.',
   '{"table_ratio": 0.8, "code_ratio": 0.5, "qa_min_pairs": 3, "qa_ratio": 0.3, "short_doc_tokens": 500,
     "long_prose_tokens": 3000, "short_page_tokens": 200, "min_headings": 2, "overrides": {}}');
