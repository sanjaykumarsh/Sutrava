-- 34: a knowledge base's About text on every passage (change 0025)
-- Applied automatically by the migrate service.
--
-- Documents often name their organisation once and then say "the Corporation". A passage that never names it
-- can't be found by a question that does. The knowledge base's About text (config.about, set on its settings
-- page) is copied to each passage as kb_context. The worker puts it in front of the passage when embedding,
-- and the keyword index includes it at the lowest weight (D), so the passage's own words still decide its rank.
-- Changing the About text rewrites kb_context and re-embeds (admin console); the passages aren't re-chunked.

SET search_path = rag, public;

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS kb_context text;

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_schema = 'rag' AND table_name = 'chunks' AND column_name = 'tsv'
                   AND generation_expression LIKE '%kb_context%') THEN
    ALTER TABLE rag.chunks DROP COLUMN tsv;   -- drops its GIN index too
    ALTER TABLE rag.chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS (
      setweight(to_tsvector(fts_config, content), 'A') ||
      setweight(to_tsvector(fts_config, coalesce(context_prefix, '')), 'B') ||
      setweight(to_tsvector(fts_config, coalesce(kb_context, '')), 'D')
    ) STORED;
    CREATE INDEX chunks_tsv_idx ON rag.chunks USING gin (tsv);
  END IF;
END $$;

-- existing passages get their knowledge base's current About text (none is set before this change)
UPDATE chunks c SET kb_context = nullif(btrim(kb.config->>'about'), '')
FROM knowledge_bases kb
WHERE kb.id = c.knowledge_base_id AND c.kb_context IS DISTINCT FROM nullif(btrim(kb.config->>'about'), '');
