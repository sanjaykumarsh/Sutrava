-- 24: glossary synonyms don't raise the keyword-match minimum
-- Applied automatically by the migrate service.
--
-- search.expand_keywords appends glossary synonyms to the keyword query ('How many governors are there?
-- or "governer"'). Migration 23 counted the synonym as another question term, so a one-term question
-- became two terms and a passage needed both 'governors' and 'governer'. The minimum ("at least two terms,
-- or one for a one-term question") now comes from the question's own words, before the appended
-- ' or "..."' synonyms; a synonym still counts towards a passage's matched terms and its rank.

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
    ), kw_all AS (
      SELECT q_all,
             CASE WHEN q_all::text = '' OR position('!' IN q_all::text) > 0 THEN q_all
                  ELSE replace(q_all::text, ' & ', ' | ')::tsquery END AS q_any,
             ARRAY(SELECT DISTINCT x[1] FROM regexp_matches(q_all::text, '''((?:[^'']|'''')+)''', 'g') x) AS every_term,
             -- the question's own words: glossary synonyms are appended as ' or "..."' (search.expand_keywords)
             ARRAY(SELECT DISTINCT x[1] FROM regexp_matches(
                     websearch_to_tsquery($8, split_part(coalesce($9, ''), ' or "', 1))::text,
                     '''((?:[^'']|'''')+)''', 'g') x) AS question_term
      FROM (SELECT websearch_to_tsquery($8, coalesce($9, '')) AS q_all) w
    ), kw_lead AS (
      -- stems of question-lead words ('how many', 'tell me', 'list the') aren't subject words
      SELECT ARRAY['mani', 'much', 'tell', 'show', 'give', 'list', 'find', 'explain', 'describ', 'pleas',
                   'know', 'want'] AS words
    ), kw_terms AS (
      -- terms a passage is scored on (question words and synonyms), and how many it needs: two of the
      -- question's subject words' worth, or one for a one-term question. Lead words count only when the
      -- question has nothing else.
      SELECT q_all, q_any,
             coalesce(nullif(ARRAY(SELECT l FROM unnest(every_term) l WHERE l <> ALL (k.words)), '{}'),
                      every_term) AS lexemes,
             least(2, cardinality(coalesce(nullif(ARRAY(SELECT l FROM unnest(question_term) l
                                                        WHERE l <> ALL (k.words)), '{}'),
                                           question_term))) AS needed
      FROM kw_all, kw_lead k
    ), kw_raw AS (
      SELECT c.id,
             cardinality(ARRAY(SELECT unnest(tsvector_to_array(c.tsv)) INTERSECT SELECT unnest(t.lexemes))) AS matched,
             ts_rank_cd(c.tsv, t.q_any) AS rank,
             t.needed, t.q_any::text = t.q_all::text AS strict
      FROM kw_terms t
      JOIN rag.chunks c ON c.tsv @@ t.q_any
      JOIN rag.documents d ON d.id = c.document_id
      WHERE c.knowledge_base_id = $3 AND c.is_active AND NOT c.quarantined AND c.level = 0
        AND ($4::text[] IS NULL OR c.chunk_type = ANY ($4))
        AND ($5::text[] IS NULL OR c.tags && $5)
        AND ($6::timestamptz IS NULL OR ((d.valid_from IS NULL OR d.valid_from <= $6)
                                     AND (d.valid_to   IS NULL OR d.valid_to   >  $6)))
    ), kw_top AS (
      SELECT id, matched, rank FROM kw_raw
      WHERE strict OR matched >= needed                      -- one common word alone is not a match
      ORDER BY matched DESC, rank DESC
      LIMIT $7
    ), kw AS (
      SELECT id, row_number() OVER (ORDER BY matched DESC, rank DESC) AS rnk FROM kw_top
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
