-- 18: keyword search sees leaf passages only; a document turning confidential leaves the graph
-- Applied automatically by the migrate service.
--
-- * hybrid_search: both branches now filter level = 0. Vector search only ever found leaves (parents
--   aren't embedded), but keyword search also matched level-1 parent sections of parent_child documents;
--   parents have no vectors, so fusion took them for local-only passages and counted them twice, and
--   parent folding couldn't fold a parent with its own children. Widening to the parent section is
--   done after ranking (search.expand_parents).
-- * trg_document_privacy_graph: when a document becomes confidential/restricted and the knowledge base
--   doesn't include confidential documents in its graph (the default), its mentions and relationships
--   are deleted and the graph refreshed.

SET search_path = rag, public;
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
        AND c.knowledge_base_id = $3 AND c.is_active AND NOT c.quarantined AND c.level = 0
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
        AND c.knowledge_base_id = $3 AND c.is_active AND NOT c.quarantined AND c.level = 0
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

CREATE OR REPLACE FUNCTION trg_document_privacy_graph() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE v_pages uuid[];
BEGIN
  IF NEW.classification IN ('confidential', 'restricted')
     AND OLD.classification IS DISTINCT FROM NEW.classification
     AND OLD.classification NOT IN ('confidential', 'restricted') THEN
    DELETE FROM chunk_embeddings e USING chunks c, embedding_models m
    WHERE e.chunk_id = c.id AND c.document_id = NEW.id AND m.id = e.model_id
      AND m.provider NOT IN ('baai', 'ollama');
    SELECT array_agg(DISTINCT s.page_id) INTO v_pages
    FROM wiki_page_sources s JOIN chunks c ON c.id = s.chunk_id WHERE c.document_id = NEW.id;
    IF v_pages IS NOT NULL THEN
      UPDATE wiki_pages SET status = 'stale', classification = 'confidential' WHERE id = ANY (v_pages);
      UPDATE documents SET classification = 'confidential'
      WHERE id IN (SELECT document_id FROM wiki_pages WHERE id = ANY (v_pages) AND document_id IS NOT NULL)
        AND classification NOT IN ('confidential', 'restricted');
    END IF;
    -- confidential documents stay out of the knowledge graph unless the knowledge base opts in
    IF NOT coalesce((SELECT (config -> 'graph' ->> 'include_confidential')::boolean
                     FROM knowledge_bases WHERE id = NEW.knowledge_base_id), false) THEN
      DELETE FROM relations WHERE evidence_chunk_id IN (SELECT id FROM chunks WHERE document_id = NEW.id);
      DELETE FROM entity_mentions WHERE document_id = NEW.id;
      PERFORM refresh_graph(NEW.knowledge_base_id);
    END IF;
  END IF;
  IF NEW.acl IS DISTINCT FROM OLD.acl OR (NEW.status = 'deleted' AND OLD.status IS DISTINCT FROM 'deleted') THEN
    PERFORM refresh_graph(NEW.knowledge_base_id);
  END IF;
  RETURN NULL;
END $$;
