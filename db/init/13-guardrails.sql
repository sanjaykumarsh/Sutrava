-- 13: security guardrails - quarantined passages, flagged questions
-- Apply to an existing database once with:
--   Get-Content db/init/13-guardrails.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

-- Passages that look like instructions aimed at the AI (prompt injection) are quarantined at
-- ingestion: excluded from search, answers, the knowledge graph and wiki until an admin reviews them.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS quarantined boolean NOT NULL DEFAULT false;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS guard jsonb;          -- {"injection": 0.97, "scanned_by": "...", "reviewed_by": ...}
CREATE INDEX IF NOT EXISTS chunks_quarantined_idx ON chunks (knowledge_base_id) WHERE quarantined;

-- Questions flagged by the guard (score, decision)
ALTER TABLE messages ADD COLUMN IF NOT EXISTS flags jsonb;

-- Search never returns quarantined passages (same function, one extra filter in each branch)
CREATE OR REPLACE FUNCTION hybrid_search(
  p_knowledge_base_id uuid,
  p_query_embedding   vector,
  p_query_text        text,
  p_k                 int DEFAULT 10,
  p_candidates        int DEFAULT 50,
  p_model_id          int DEFAULT NULL,      -- NULL = the knowledge base's model
  p_chunk_types       text[] DEFAULT NULL,
  p_tags              text[] DEFAULT NULL,
  p_valid_at          timestamptz DEFAULT NULL,  -- only documents effective at this time
  p_fts_config        regconfig DEFAULT 'english',
  p_vector_weight     float8 DEFAULT 1.0,
  p_keyword_weight    float8 DEFAULT 1.0,
  p_rrf_k             int DEFAULT 60
)
RETURNS TABLE (
  chunk_id      uuid,
  document_id   uuid,
  parent_id     uuid,
  chunk_type    text,
  content       text,
  section_path  text[],
  page_start    int,
  vector_rank   int,
  keyword_rank  int,
  score         float8
)
LANGUAGE plpgsql STABLE
SET hnsw.ef_search = 100
SET hnsw.iterative_scan = 'relaxed_order'   -- keep scanning when filters remove results
AS $$
DECLARE
  m rag.embedding_models;
  v_type text;
  v_op text;
BEGIN
  IF p_model_id IS NULL THEN
    SELECT kb.embedding_model_id INTO p_model_id FROM rag.knowledge_bases kb WHERE kb.id = p_knowledge_base_id;
  END IF;
  SELECT * INTO m FROM rag.embedding_models WHERE id = p_model_id;
  IF NOT FOUND THEN RAISE EXCEPTION 'embedding model % not found', p_model_id; END IF;
  IF p_query_embedding IS NOT NULL AND vector_dims(p_query_embedding) <> m.dimensions THEN
    RAISE EXCEPTION 'query embedding has % dimensions, model expects %', vector_dims(p_query_embedding), m.dimensions;
  END IF;

  v_type := rag.embedding_cast_type(m.dimensions);
  v_op   := rag.distance_operator(m.distance);

  RETURN QUERY EXECUTE format($q$
    WITH vec_raw AS (
      SELECT e.chunk_id AS id, e.embedding::%1$s(%2$s) %3$s $1::%1$s(%2$s) AS dist
      FROM rag.chunk_embeddings e
      JOIN rag.chunks c ON c.id = e.chunk_id
      JOIN rag.documents d ON d.id = c.document_id
      WHERE $1 IS NOT NULL
        AND e.model_id = $2
        AND c.knowledge_base_id = $3 AND c.is_active AND NOT c.quarantined
        AND ($4::text[] IS NULL OR c.chunk_type = ANY ($4))
        AND ($5::text[] IS NULL OR c.tags && $5)
        AND ($6::timestamptz IS NULL OR ((d.valid_from IS NULL OR d.valid_from <= $6)
                                     AND (d.valid_to   IS NULL OR d.valid_to   >  $6)))
      ORDER BY dist
      LIMIT $7
    ), vec AS (
      SELECT id, row_number() OVER (ORDER BY dist) AS rnk FROM vec_raw
    ), kw_raw AS (
      SELECT c.id, ts_rank_cd(c.tsv, q) AS rank
      FROM rag.chunks c
      JOIN rag.documents d ON d.id = c.document_id,
           websearch_to_tsquery($8, coalesce($9, '')) q
      WHERE c.tsv @@ q
        AND c.knowledge_base_id = $3 AND c.is_active AND NOT c.quarantined
        AND ($4::text[] IS NULL OR c.chunk_type = ANY ($4))
        AND ($5::text[] IS NULL OR c.tags && $5)
        AND ($6::timestamptz IS NULL OR ((d.valid_from IS NULL OR d.valid_from <= $6)
                                     AND (d.valid_to   IS NULL OR d.valid_to   >  $6)))
      ORDER BY rank DESC
      LIMIT $7
    ), kw AS (
      SELECT id, row_number() OVER (ORDER BY rank DESC) AS rnk FROM kw_raw
    ), fused AS (
      SELECT coalesce(vec.id, kw.id) AS id,
             vec.rnk AS vr,
             kw.rnk  AS kr,
             coalesce($10 / ($12 + vec.rnk), 0) + coalesce($11 / ($12 + kw.rnk), 0) AS s
      FROM vec FULL OUTER JOIN kw ON vec.id = kw.id
    )
    SELECT c.id, c.document_id, c.parent_id, c.chunk_type, c.content, c.section_path,
           c.page_start, f.vr::int, f.kr::int, f.s
    FROM fused f JOIN rag.chunks c ON c.id = f.id
    ORDER BY f.s DESC
    LIMIT $13
  $q$, v_type, m.dimensions, v_op)
  USING p_query_embedding, p_model_id, p_knowledge_base_id, p_chunk_types, p_tags, p_valid_at,
        p_candidates, p_fts_config, p_query_text, p_vector_weight, p_keyword_weight, p_rrf_k, p_k;
END $$;

-- Quarantine reviews are written to audit_log by the console as metadata only (no passage text),
-- so no row trigger here: audit_row_change would copy whole passages into the log.
DROP TRIGGER IF EXISTS trg_audit_chunk_quarantine ON chunks;

-- App-written audit entries (e.g. quarantine reviews). Append-only; the actor comes from app.actor.
CREATE OR REPLACE FUNCTION audit_event(p_tenant_id uuid, p_action text, p_object_type text, p_object_id text,
                                       p_details jsonb DEFAULT '{}')
RETURNS void LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  INSERT INTO rag.audit_log (tenant_id, actor, action, object_type, object_id, details)
  VALUES (p_tenant_id, nullif(current_setting('app.actor', true), ''), p_action, p_object_type, p_object_id,
          coalesce(p_details, '{}'));
$$;
REVOKE ALL ON FUNCTION audit_event(uuid, text, text, text, jsonb) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION audit_event(uuid, text, text, text, jsonb) TO rag_console, rag_app, rag_ingest;
