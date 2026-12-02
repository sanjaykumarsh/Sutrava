-- 02: functions and triggers
SET search_path = rag, public;

-- =====================================================================
-- Request context
-- The API calls set_request_context() at the start of each transaction.
-- Row-level security policies read these settings.
-- =====================================================================

CREATE FUNCTION current_tenant() RETURNS uuid LANGUAGE sql STABLE AS $$
  SELECT NULLIF(current_setting('app.tenant_id', true), '')::uuid
$$;

CREATE FUNCTION current_principals() RETURNS text[] LANGUAGE sql STABLE AS $$
  SELECT coalesce(string_to_array(NULLIF(current_setting('app.principals', true), ''), ','), '{}')
$$;

CREATE FUNCTION current_actor() RETURNS text LANGUAGE sql STABLE AS $$
  SELECT NULLIF(current_setting('app.actor', true), '')
$$;

-- All principal keys for a user: the user, every group they belong to (nested), and 'public'
CREATE FUNCTION resolve_principal_keys(p_user_key text) RETURNS text[]
LANGUAGE sql STABLE AS $$
  WITH RECURSIVE me AS (
    SELECT id, key FROM rag.principals
    WHERE tenant_id = rag.current_tenant() AND key = p_user_key AND is_active
  ), grp AS (
    SELECT m.group_id AS id FROM rag.principal_memberships m JOIN me ON m.member_id = me.id
    UNION
    SELECT m.group_id FROM rag.principal_memberships m JOIN grp ON m.member_id = grp.id
  )
  SELECT array_agg(DISTINCT k ORDER BY k) FROM (
    SELECT key AS k FROM me
    UNION SELECT p.key FROM rag.principals p JOIN grp ON p.id = grp.id WHERE p.is_active
    UNION SELECT 'public'
  ) s
$$;

-- p_local = true scopes settings to the current transaction (safe with connection pools)
CREATE FUNCTION set_request_context(p_tenant_id uuid, p_actor text DEFAULT NULL, p_local boolean DEFAULT true)
RETURNS text[] LANGUAGE plpgsql AS $$
DECLARE v_keys text[];
BEGIN
  PERFORM set_config('app.tenant_id', p_tenant_id::text, p_local);
  PERFORM set_config('app.actor', coalesce(p_actor, ''), p_local);
  v_keys := CASE WHEN p_actor IS NULL THEN ARRAY['public'] ELSE rag.resolve_principal_keys(p_actor) END;
  PERFORM set_config('app.principals', array_to_string(v_keys, ','), p_local);
  RETURN v_keys;
END $$;

-- =====================================================================
-- Embedding indexes
-- One partial HNSW index per model. Models up to 2000 dims index as vector,
-- up to 4000 dims as halfvec (half precision).
-- =====================================================================

CREATE FUNCTION embedding_cast_type(p_dims int) RETURNS text LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE WHEN p_dims <= 2000 THEN 'vector' ELSE 'halfvec' END
$$;

CREATE FUNCTION distance_operator(p_distance text) RETURNS text LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE p_distance WHEN 'cosine' THEN '<=>' WHEN 'l2' THEN '<->' ELSE '<#>' END
$$;

CREATE FUNCTION create_embedding_index(p_model_id int, p_m int DEFAULT 16, p_ef_construction int DEFAULT 64)
RETURNS text LANGUAGE plpgsql AS $$
DECLARE
  m rag.embedding_models;
  v_type text;
  v_ops text;
  v_name text;
BEGIN
  SELECT * INTO m FROM rag.embedding_models WHERE id = p_model_id;
  IF NOT FOUND THEN RAISE EXCEPTION 'embedding model % not found', p_model_id; END IF;
  IF m.dimensions > 4000 THEN
    RAISE EXCEPTION 'HNSW supports up to 4000 dimensions (halfvec); model % has %', m.name, m.dimensions;
  END IF;

  v_type := rag.embedding_cast_type(m.dimensions);
  v_ops  := v_type || CASE m.distance WHEN 'cosine' THEN '_cosine_ops' WHEN 'l2' THEN '_l2_ops' ELSE '_ip_ops' END;
  v_name := format('chunk_embeddings_hnsw_model_%s', m.id);

  EXECUTE format(
    'CREATE INDEX IF NOT EXISTS %I ON rag.chunk_embeddings
       USING hnsw ((embedding::%s(%s)) %s) WITH (m = %s, ef_construction = %s)
       WHERE model_id = %s',
    v_name, v_type, m.dimensions, v_ops, p_m, p_ef_construction, m.id);

  UPDATE rag.embedding_models SET index_created = true WHERE id = m.id;
  RETURN v_name;
END $$;

-- Reject vectors whose size does not match the model
CREATE FUNCTION check_embedding_dims() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE v_dims int;
BEGIN
  SELECT dimensions INTO v_dims FROM rag.embedding_models WHERE id = NEW.model_id;
  IF vector_dims(NEW.embedding) <> v_dims THEN
    RAISE EXCEPTION 'embedding has % dimensions, model % expects %',
      vector_dims(NEW.embedding), NEW.model_id, v_dims;
  END IF;
  RETURN NEW;
END $$;

CREATE TRIGGER trg_chunk_embeddings_dims BEFORE INSERT OR UPDATE ON chunk_embeddings
  FOR EACH ROW EXECUTE FUNCTION check_embedding_dims();

-- =====================================================================
-- Hybrid search: vector + keyword, fused with Reciprocal Rank Fusion (RRF)
-- Permissions are applied automatically by row-level security on chunks.
-- The API then sends the top results to a reranker.
-- =====================================================================

CREATE FUNCTION hybrid_search(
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
        AND c.knowledge_base_id = $3 AND c.is_active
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
        AND c.knowledge_base_id = $3 AND c.is_active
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

-- Small-to-big: swap matched leaf chunks for their parent sections before sending to the LLM
CREATE FUNCTION expand_to_parents(p_chunk_ids uuid[])
RETURNS TABLE (chunk_id uuid, document_id uuid, content text, section_path text[], matched_children int)
LANGUAGE sql STABLE AS $$
  SELECT coalesce(p.id, c.id), c.document_id, coalesce(p.content, c.content),
         coalesce(p.section_path, c.section_path), count(*)::int
  FROM rag.chunks c LEFT JOIN rag.chunks p ON p.id = c.parent_id
  WHERE c.id = ANY (p_chunk_ids)
  GROUP BY coalesce(p.id, c.id), c.document_id, coalesce(p.content, c.content),
           coalesce(p.section_path, c.section_path)
$$;

-- =====================================================================
-- Ontology helpers
-- =====================================================================

-- Glossary expansion: every term and synonym in groups that the query mentions
CREATE FUNCTION expand_query_terms(p_knowledge_base_id uuid, p_query text)
RETURNS text[] LANGUAGE sql STABLE AS $$
  SELECT coalesce(array_agg(DISTINCT t ORDER BY t), '{}')
  FROM rag.glossary_terms g
  CROSS JOIN LATERAL unnest(g.synonyms || g.term) AS t
  WHERE (g.knowledge_base_id IS NULL OR g.knowledge_base_id = p_knowledge_base_id)
    AND EXISTS (
      SELECT 1 FROM unnest(g.synonyms || g.term) AS x
      WHERE p_query ~* ('\m' || regexp_replace(x, '([.*+?^${}()|\[\]\\])', '\\\1', 'g') || '\M')
    )
$$;

-- Entity linking: find entities whose name or alias appears (fuzzily) in the text
CREATE FUNCTION find_entities(p_knowledge_base_id uuid, p_text text, p_min_similarity real DEFAULT 0.6)
RETURNS TABLE (entity_id uuid, canonical_name text, type_name text, similarity real)
LANGUAGE sql STABLE AS $$
  SELECT e.id, e.canonical_name, t.name,
         greatest(word_similarity(e.canonical_name, p_text),
                  coalesce((SELECT max(word_similarity(a, p_text)) FROM unnest(e.aliases) a), 0)) AS sim
  FROM rag.entities e JOIN rag.entity_types t ON t.id = e.type_id
  WHERE e.knowledge_base_id = p_knowledge_base_id
    AND greatest(word_similarity(e.canonical_name, p_text),
                 coalesce((SELECT max(word_similarity(a, p_text)) FROM unnest(e.aliases) a), 0)) >= p_min_similarity
  ORDER BY sim DESC
$$;

-- Graph traversal in both directions, up to p_max_depth hops (no graph database needed)
CREATE FUNCTION graph_neighbors(p_entity_id uuid, p_max_depth int DEFAULT 2)
RETURNS TABLE (entity_id uuid, canonical_name text, depth int, path_relations text[], path_entities uuid[])
LANGUAGE sql STABLE AS $$
  WITH RECURSIVE walk AS (
    SELECT p_entity_id AS id, 0 AS depth, ARRAY[]::text[] AS rels, ARRAY[p_entity_id] AS ents
    UNION ALL
    SELECT nxt.id, w.depth + 1, w.rels || nxt.rel, w.ents || nxt.id
    FROM walk w
    CROSS JOIN LATERAL (
      SELECT r.target_entity_id AS id, rt.name AS rel
      FROM rag.relations r JOIN rag.relation_types rt ON rt.id = r.type_id
      WHERE r.source_entity_id = w.id
      UNION ALL
      SELECT r.source_entity_id, '~' || rt.name     -- '~' marks an incoming edge
      FROM rag.relations r JOIN rag.relation_types rt ON rt.id = r.type_id
      WHERE r.target_entity_id = w.id
    ) nxt
    WHERE w.depth < p_max_depth AND NOT nxt.id = ANY (w.ents)
  )
  SELECT DISTINCT ON (w.id) w.id, e.canonical_name, w.depth, w.rels, w.ents
  FROM walk w JOIN rag.entities e ON e.id = w.id
  WHERE w.depth > 0
  ORDER BY w.id, w.depth
$$;

-- =====================================================================
-- Ingestion job queue (Postgres as a queue: FOR UPDATE SKIP LOCKED)
-- =====================================================================

CREATE FUNCTION claim_jobs(p_worker text, p_job_types text[] DEFAULT NULL, p_limit int DEFAULT 1)
RETURNS SETOF ingestion_jobs LANGUAGE sql AS $$
  UPDATE rag.ingestion_jobs j
  SET status = 'running', locked_by = p_worker, locked_at = now(),
      started_at = now(), attempts = j.attempts + 1
  WHERE j.id IN (
    SELECT id FROM rag.ingestion_jobs
    WHERE status = 'queued' AND run_after <= now()
      AND (p_job_types IS NULL OR job_type = ANY (p_job_types))
    ORDER BY priority DESC, created_at
    FOR UPDATE SKIP LOCKED
    LIMIT p_limit
  )
  RETURNING j.*
$$;

-- Failed jobs retry with exponential backoff (1, 2, 4, 8 ... minutes) until max_attempts
CREATE FUNCTION complete_job(p_job_id uuid, p_ok boolean, p_result jsonb DEFAULT NULL, p_error text DEFAULT NULL)
RETURNS text LANGUAGE plpgsql AS $$
DECLARE j rag.ingestion_jobs;
BEGIN
  SELECT * INTO j FROM rag.ingestion_jobs WHERE id = p_job_id FOR UPDATE;
  IF NOT FOUND THEN RAISE EXCEPTION 'job % not found', p_job_id; END IF;
  IF p_ok THEN
    UPDATE rag.ingestion_jobs SET status = 'succeeded', result = p_result, error = NULL,
      finished_at = now(), locked_by = NULL WHERE id = p_job_id;
    RETURN 'succeeded';
  ELSIF j.attempts < j.max_attempts THEN
    UPDATE rag.ingestion_jobs SET status = 'queued', error = p_error, locked_by = NULL,
      run_after = now() + make_interval(mins => power(2, j.attempts - 1)::int) WHERE id = p_job_id;
    RETURN 'retrying';
  ELSE
    UPDATE rag.ingestion_jobs SET status = 'failed', error = p_error,
      finished_at = now(), locked_by = NULL WHERE id = p_job_id;
    RETURN 'failed';
  END IF;
END $$;

-- =====================================================================
-- Consistency triggers
-- =====================================================================

-- Permission sync: a document's ACL/classification change flows to its chunks immediately.
-- Deleting a document (status 'deleted' or deleted_at set) deactivates its chunks.
CREATE FUNCTION propagate_document_changes() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.acl IS DISTINCT FROM OLD.acl OR NEW.classification IS DISTINCT FROM OLD.classification THEN
    UPDATE rag.chunks SET acl = NEW.acl, classification = NEW.classification
    WHERE document_id = NEW.id;
  END IF;
  IF (NEW.status = 'deleted' OR NEW.deleted_at IS NOT NULL)
     AND NOT (OLD.status = 'deleted' OR OLD.deleted_at IS NOT NULL) THEN
    UPDATE rag.chunks SET is_active = false WHERE document_id = NEW.id AND is_active;
  END IF;
  RETURN NEW;
END $$;

CREATE TRIGGER trg_documents_propagate AFTER UPDATE ON documents
  FOR EACH ROW EXECUTE FUNCTION propagate_document_changes();

-- New chunks inherit the document's ACL unless the worker sets one explicitly
CREATE FUNCTION inherit_document_acl() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.acl = '{}' THEN
    SELECT d.acl, d.classification INTO NEW.acl, NEW.classification
    FROM rag.documents d WHERE d.id = NEW.document_id;
  END IF;
  RETURN NEW;
END $$;

CREATE TRIGGER trg_chunks_inherit_acl BEFORE INSERT ON chunks
  FOR EACH ROW EXECUTE FUNCTION inherit_document_acl();

-- Wiki staleness: when a source chunk is deactivated or deleted, dependent pages become 'stale'
CREATE FUNCTION mark_wiki_pages_stale() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  UPDATE rag.wiki_pages w SET status = 'stale'
  WHERE w.status = 'published'
    AND w.id IN (SELECT s.page_id FROM rag.wiki_page_sources s WHERE s.chunk_id = OLD.id);
  RETURN OLD;  -- a BEFORE DELETE trigger must return OLD, or the delete is skipped
END $$;

CREATE TRIGGER trg_chunks_deactivated_wiki AFTER UPDATE OF is_active ON chunks
  FOR EACH ROW WHEN (OLD.is_active AND NOT NEW.is_active)
  EXECUTE FUNCTION mark_wiki_pages_stale();
CREATE TRIGGER trg_chunks_deleted_wiki BEFORE DELETE ON chunks
  FOR EACH ROW EXECUTE FUNCTION mark_wiki_pages_stale();

-- Wiki permissions: a page is visible only to principals who can see ALL of its sources
-- (the intersection of the source ACLs). Also applied to the page's backing document,
-- which propagates to the page's chunks.
CREATE FUNCTION refresh_wiki_page_acl(p_page_id uuid) RETURNS text[] LANGUAGE plpgsql AS $$
DECLARE v_acl text[];
BEGIN
  SELECT coalesce(array_agg(k ORDER BY k), '{}') INTO v_acl FROM (
    SELECT k FROM rag.wiki_page_sources s
    JOIN rag.chunks c ON c.id = s.chunk_id
    CROSS JOIN LATERAL unnest(c.acl) AS k
    WHERE s.page_id = p_page_id
    GROUP BY k
    HAVING count(DISTINCT s.chunk_id) = (SELECT count(*) FROM rag.wiki_page_sources WHERE page_id = p_page_id)
  ) x;
  UPDATE rag.wiki_pages SET acl = v_acl WHERE id = p_page_id AND acl IS DISTINCT FROM v_acl;
  UPDATE rag.documents SET acl = v_acl
  WHERE id = (SELECT document_id FROM rag.wiki_pages WHERE id = p_page_id) AND acl IS DISTINCT FROM v_acl;
  RETURN v_acl;
END $$;

CREATE FUNCTION trg_wiki_sources_changed() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM rag.refresh_wiki_page_acl(coalesce(NEW.page_id, OLD.page_id));
  RETURN NULL;
END $$;

CREATE TRIGGER trg_wiki_page_sources_acl AFTER INSERT OR DELETE ON wiki_page_sources
  FOR EACH ROW EXECUTE FUNCTION trg_wiki_sources_changed();

-- When a source chunk's ACL changes, recompute the ACL of wiki pages built from it
CREATE FUNCTION trg_chunk_acl_changed_wiki() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE pid uuid;
BEGIN
  FOR pid IN SELECT page_id FROM rag.wiki_page_sources WHERE chunk_id = NEW.id LOOP
    PERFORM rag.refresh_wiki_page_acl(pid);
  END LOOP;
  RETURN NULL;
END $$;

CREATE TRIGGER trg_chunks_acl_wiki AFTER UPDATE OF acl ON chunks
  FOR EACH ROW WHEN (OLD.acl IS DISTINCT FROM NEW.acl)
  EXECUTE FUNCTION trg_chunk_acl_changed_wiki();

-- =====================================================================
-- Audit trail for sensitive tables (SECURITY DEFINER so it can always write)
-- =====================================================================

CREATE FUNCTION audit_row_change() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE
  r record := coalesce(NEW, OLD);
  v_details jsonb := '{}';
BEGIN
  IF TG_OP = 'UPDATE' THEN
    SELECT coalesce(jsonb_object_agg(n.key, jsonb_build_object('old', o.value, 'new', n.value)), '{}')
    INTO v_details
    FROM jsonb_each(to_jsonb(NEW)) n JOIN jsonb_each(to_jsonb(OLD)) o USING (key)
    WHERE n.value IS DISTINCT FROM o.value
      AND n.key NOT IN ('updated_at', 'content_md', 'tsv');
  END IF;
  INSERT INTO rag.audit_log (tenant_id, db_role, actor, action, object_type, object_id, details)
  VALUES (r.tenant_id, session_user, rag.current_actor(), TG_OP, TG_TABLE_NAME, r.id::text, v_details);
  RETURN NULL;
END $$;

CREATE TRIGGER trg_audit_documents AFTER INSERT OR UPDATE OR DELETE ON documents
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();
CREATE TRIGGER trg_audit_sources AFTER INSERT OR UPDATE OR DELETE ON sources
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();
CREATE TRIGGER trg_audit_principals AFTER INSERT OR UPDATE OR DELETE ON principals
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();
CREATE TRIGGER trg_audit_wiki_pages AFTER INSERT OR UPDATE OR DELETE ON wiki_pages
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();
