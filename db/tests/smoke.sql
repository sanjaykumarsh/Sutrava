-- Smoke test: exercises every feature, then rolls back (leaves no data behind).
-- Run:  Get-Content db/tests/smoke.sql | docker exec -i rag-postgres psql -U rag_admin -d rag
\set ON_ERROR_STOP on
\pset tuples_only on
\pset format unaligned

BEGIN;
SET search_path = rag, public;

CREATE FUNCTION public.t_assert(ok boolean, msg text) RETURNS text LANGUAGE plpgsql AS $$
BEGIN
  IF ok IS NOT TRUE THEN RAISE EXCEPTION 'FAIL: %', msg; END IF;
  RETURN 'PASS: ' || msg;
END $$;

\set tenant '''00000000-0000-0000-0000-000000000001'''
\set kb     '''00000000-0000-0000-0000-0000000000b1'''
-- one-hot 1024-dim test vectors
\set v1 '(array_fill(0::real, ARRAY[0]) || 1::real || array_fill(0::real, ARRAY[1023]))::vector'
\set v2 '(array_fill(0::real, ARRAY[1]) || 1::real || array_fill(0::real, ARRAY[1022]))::vector'
\set v3 '(array_fill(0::real, ARRAY[2]) || 1::real || array_fill(0::real, ARRAY[1021]))::vector'

-- ------------------------------------------------------------------
-- Ingestion (as the worker role)
-- ------------------------------------------------------------------
SET ROLE rag_ingest;
SELECT set_request_context(:tenant, 'service:ingest') IS NOT NULL AS ctx \gset

INSERT INTO documents (id, tenant_id, knowledge_base_id, source_id, external_id, title, acl, status)
SELECT v.id::uuid, :tenant, :kb, s.id, v.ext, v.title, v.acl::text[], 'active'
FROM (VALUES
  ('00000000-0000-0000-0000-0000000000d1', 'holiday.pdf', 'Holiday policy', '{group:all-staff}'),
  ('00000000-0000-0000-0000-0000000000d2', 'salary.xlsx', 'Salary bands',   '{group:hr}')
) v(id, ext, title, acl)
JOIN sources s ON s.name = 'Uploads' AND s.knowledge_base_id = :kb;

INSERT INTO chunks (id, tenant_id, knowledge_base_id, document_id, chunk_index, content, section_path) VALUES
  ('00000000-0000-0000-0000-0000000000c1', :tenant, :kb, '00000000-0000-0000-0000-0000000000d1', 0,
   'Employees get 25 days of paid time off per year, plus public holidays.', '{Leave,Annual leave}'),
  ('00000000-0000-0000-0000-0000000000c2', :tenant, :kb, '00000000-0000-0000-0000-0000000000d2', 0,
   'Salary bands for engineers range from level 1 to level 5.', '{Compensation}');

INSERT INTO chunk_embeddings (chunk_id, model_id, tenant_id, embedding) VALUES
  ('00000000-0000-0000-0000-0000000000c1', 1, :tenant, :v1),
  ('00000000-0000-0000-0000-0000000000c2', 1, :tenant, :v2);

SELECT t_assert((SELECT acl FROM chunks WHERE id = '00000000-0000-0000-0000-0000000000c1') = '{group:all-staff}',
  'chunks inherit the document ACL');

DO $$
DECLARE v_ok boolean := false;
BEGIN
  BEGIN
    INSERT INTO rag.chunk_embeddings (chunk_id, model_id, tenant_id, embedding)
    VALUES ('00000000-0000-0000-0000-0000000000c1', 2, rag.current_tenant(), array_fill(0.1::real, ARRAY[10])::vector);
  EXCEPTION WHEN others THEN
    v_ok := SQLERRM LIKE 'embedding has 10 dimensions%';
  END;
  IF NOT v_ok THEN RAISE EXCEPTION 'FAIL: wrong-size embedding was not rejected'; END IF;
END $$;
SELECT 'PASS: embeddings with the wrong dimensions are rejected';

-- ------------------------------------------------------------------
-- Retrieval with permissions (as the query API role)
-- ------------------------------------------------------------------
RESET ROLE;
SET ROLE rag_app;

SELECT t_assert(set_request_context(:tenant, 'user:bob') = '{group:all-staff,public,user:bob}',
  'bob resolves to his groups');
SELECT t_assert((SELECT count(*) FROM hybrid_search(:kb, :v2, 'salary bands engineers', p_model_id => 1)
                 WHERE chunk_id = '00000000-0000-0000-0000-0000000000c2') = 0,
  'bob cannot retrieve the HR-only salary chunk');
SELECT t_assert((SELECT count(*) FROM chunk_embeddings
                 WHERE chunk_id IN ('00000000-0000-0000-0000-0000000000c1', '00000000-0000-0000-0000-0000000000c2')) = 1,
  'bob cannot read embeddings of chunks he cannot see');
SELECT t_assert((SELECT chunk_id FROM hybrid_search(:kb, :v1, 'paid time off', p_model_id => 1) LIMIT 1) = '00000000-0000-0000-0000-0000000000c1',
  'bob finds the holiday chunk with hybrid search');
SELECT t_assert((SELECT keyword_rank IS NULL AND vector_rank = 1 FROM hybrid_search(:kb, :v1, 'zzzz nomatch', p_model_id => 1)),
  'vector-only match still returns (keyword rank empty)');
SELECT t_assert((SELECT vector_rank IS NULL AND keyword_rank = 1 FROM hybrid_search(:kb, NULL, 'holidays', p_model_id => 1)),
  'keyword-only search works without an embedding');

SELECT t_assert(set_request_context(:tenant, 'user:alice') @> '{group:hr,group:all-staff}',
  'alice resolves nested groups (hr is inside all-staff)');
SELECT t_assert((SELECT chunk_id FROM hybrid_search(:kb, :v2, 'salary bands', p_model_id => 1) LIMIT 1) = '00000000-0000-0000-0000-0000000000c2',
  'alice (HR) retrieves the salary chunk');
SELECT t_assert((SELECT count(*) FROM documents WHERE id IN ('00000000-0000-0000-0000-0000000000d1',
                                                             '00000000-0000-0000-0000-0000000000d2')) = 2,
  'alice sees both documents');

SELECT set_request_context(gen_random_uuid(), 'user:alice') IS NOT NULL AS ctx \gset
SELECT t_assert((SELECT count(*) FROM chunks) = 0 AND (SELECT count(*) FROM knowledge_bases) = 0,
  'another tenant sees nothing');

SELECT set_config('app.tenant_id', '', true) IS NOT NULL AS ctx \gset
SELECT t_assert((SELECT count(*) FROM chunks) = 0, 'no request context means no rows');

SELECT set_request_context(:tenant, 'user:alice') IS NOT NULL AS ctx \gset
SELECT t_assert(expand_query_terms(:kb, 'How much PTO do I get?') @> '{annual leave,paid time off}',
  'glossary expands PTO to its synonyms');

-- Conversation privacy
INSERT INTO conversations (id, tenant_id, principal_key, title)
VALUES ('00000000-0000-0000-0000-0000000000e1', :tenant, 'user:alice', 'Leave question');
INSERT INTO messages (tenant_id, conversation_id, role, content)
VALUES (:tenant, '00000000-0000-0000-0000-0000000000e1', 'user', 'How much PTO do I get?');
SELECT set_request_context(:tenant, 'user:bob') IS NOT NULL AS ctx \gset
SELECT t_assert((SELECT count(*) FROM conversations) = 0 AND (SELECT count(*) FROM messages) = 0,
  'bob cannot see alice''s conversation');

-- ------------------------------------------------------------------
-- LLM Wiki: provenance, permission intersection, staleness
-- ------------------------------------------------------------------
RESET ROLE;
SET ROLE rag_ingest;
SELECT set_request_context(:tenant, 'service:wiki-compiler') IS NOT NULL AS ctx \gset

INSERT INTO documents (id, tenant_id, knowledge_base_id, source_id, external_id, title, status)
SELECT '00000000-0000-0000-0000-0000000000d9', :tenant, :kb, id, 'wiki/people-policies', 'People policies', 'active'
FROM sources WHERE name = 'LLM Wiki' AND knowledge_base_id = :kb;
INSERT INTO wiki_pages (id, tenant_id, knowledge_base_id, document_id, slug, title, page_type, content_md, status)
VALUES ('00000000-0000-0000-0000-0000000000f1', :tenant, :kb, '00000000-0000-0000-0000-0000000000d9',
        'people-policies', 'People policies', 'summary', '# People policies ...', 'published');
INSERT INTO chunks (tenant_id, knowledge_base_id, document_id, chunk_index, chunk_type, content)
VALUES (:tenant, :kb, '00000000-0000-0000-0000-0000000000d9', 0, 'wiki', 'Summary of leave and pay policies.');
INSERT INTO wiki_page_sources (page_id, chunk_id, tenant_id) VALUES
  ('00000000-0000-0000-0000-0000000000f1', '00000000-0000-0000-0000-0000000000c1', :tenant),
  ('00000000-0000-0000-0000-0000000000f1', '00000000-0000-0000-0000-0000000000c2', :tenant);

SELECT t_assert((SELECT acl FROM wiki_pages WHERE slug = 'people-policies') = '{}',
  'wiki page built from all-staff + HR-only sources is hidden (safe intersection)');

UPDATE documents SET acl = '{group:all-staff}' WHERE id = '00000000-0000-0000-0000-0000000000d2';
SELECT t_assert((SELECT acl FROM chunks WHERE id = '00000000-0000-0000-0000-0000000000c2') = '{group:all-staff}',
  'document permission change propagates to its chunks');
SELECT t_assert((SELECT acl FROM wiki_pages WHERE slug = 'people-policies') = '{group:all-staff}'
            AND (SELECT acl FROM chunks WHERE document_id = '00000000-0000-0000-0000-0000000000d9') = '{group:all-staff}',
  'wiki page and its chunks recompute permissions from their sources');

UPDATE documents SET status = 'deleted', deleted_at = now() WHERE id = '00000000-0000-0000-0000-0000000000d1';
SELECT t_assert(NOT (SELECT is_active FROM chunks WHERE id = '00000000-0000-0000-0000-0000000000c1'),
  'deleting a document deactivates its chunks');
SELECT t_assert((SELECT status FROM wiki_pages WHERE slug = 'people-policies') = 'stale',
  'wiki page becomes stale when a source is removed');

-- ------------------------------------------------------------------
-- Ontology and graph traversal
-- ------------------------------------------------------------------
INSERT INTO entity_types (id, tenant_id, name) VALUES
  ('00000000-0000-0000-0000-000000000a01', :tenant, 'SmokeEmployee'),
  ('00000000-0000-0000-0000-000000000a02', :tenant, 'SmokeDepartment'),
  ('00000000-0000-0000-0000-000000000a03', :tenant, 'SmokePolicy');
INSERT INTO relation_types (id, tenant_id, name, source_type_id, target_type_id) VALUES
  ('00000000-0000-0000-0000-000000000a11', :tenant, 'WORKS_IN',   '00000000-0000-0000-0000-000000000a01', '00000000-0000-0000-0000-000000000a02'),
  ('00000000-0000-0000-0000-000000000a12', :tenant, 'APPLIES_TO', '00000000-0000-0000-0000-000000000a03', '00000000-0000-0000-0000-000000000a02');
INSERT INTO entities (id, tenant_id, knowledge_base_id, type_id, canonical_name, aliases, acl) VALUES
  ('00000000-0000-0000-0000-000000000e01', :tenant, :kb, '00000000-0000-0000-0000-000000000a01', 'Priya Sharma', '{Priya}', '{group:all-staff}'),
  ('00000000-0000-0000-0000-000000000e02', :tenant, :kb, '00000000-0000-0000-0000-000000000a02', 'Sales', '{Sales team}', '{group:all-staff}'),
  ('00000000-0000-0000-0000-000000000e03', :tenant, :kb, '00000000-0000-0000-0000-000000000a03', 'Travel Policy HR-12', '{HR-12}', '{group:all-staff}');
INSERT INTO relations (tenant_id, knowledge_base_id, type_id, source_entity_id, target_entity_id, acl) VALUES
  (:tenant, :kb, '00000000-0000-0000-0000-000000000a11', '00000000-0000-0000-0000-000000000e01', '00000000-0000-0000-0000-000000000e02', '{group:all-staff}'),
  (:tenant, :kb, '00000000-0000-0000-0000-000000000a12', '00000000-0000-0000-0000-000000000e03', '00000000-0000-0000-0000-000000000e02', '{group:all-staff}');

SELECT t_assert((SELECT canonical_name FROM find_entities(:kb, 'Which policy covers Priya''s team?') LIMIT 1) = 'Priya Sharma',
  'entity linking finds Priya in the question');
SELECT t_assert((SELECT path_relations FROM graph_neighbors('00000000-0000-0000-0000-000000000e01', 2)
                 WHERE canonical_name = 'Travel Policy HR-12') = '{WORKS_IN,~APPLIES_TO}',
  'two-hop graph walk: Priya -> Sales <- Travel Policy');

-- ------------------------------------------------------------------
-- Job queue
-- ------------------------------------------------------------------
INSERT INTO ingestion_jobs (id, tenant_id, job_type, priority) VALUES
  ('00000000-0000-0000-0000-000000000101', :tenant, 'parse', 10),
  ('00000000-0000-0000-0000-000000000102', :tenant, 'embed', 0);

SELECT t_assert((SELECT id FROM claim_jobs('worker-1')) = '00000000-0000-0000-0000-000000000101',
  'worker claims the highest-priority job first');
SELECT t_assert(complete_job('00000000-0000-0000-0000-000000000101', false, NULL, 'parser timeout') = 'retrying',
  'failed job is scheduled for retry');
SELECT t_assert((SELECT run_after > now() FROM ingestion_jobs WHERE id = '00000000-0000-0000-0000-000000000101'),
  'retry is delayed (backoff)');
SELECT t_assert((SELECT id FROM claim_jobs('worker-2', '{embed}')) = '00000000-0000-0000-0000-000000000102',
  'next worker gets the next available job');
SELECT t_assert(complete_job('00000000-0000-0000-0000-000000000102', true, '{"chunks": 12}') = 'succeeded',
  'job completes');

-- ------------------------------------------------------------------
-- Admin checks: audit trail and vector index usage
-- ------------------------------------------------------------------
RESET ROLE;
SELECT t_assert((SELECT count(*) FROM audit_log
                 WHERE object_id = '00000000-0000-0000-0000-0000000000d2' AND action = 'UPDATE'
                   AND details ? 'acl') = 1,
  'audit log records the permission change with old and new values');

CREATE FUNCTION public.t_plan(q text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE line text; acc text := '';
BEGIN
  FOR line IN EXECUTE 'EXPLAIN ' || q LOOP acc := acc || line || E'\n'; END LOOP;
  RETURN acc;
END $$;

-- With little data the planner rightly prefers "read all rows for the model and sort"; turning off
-- seq scans and sorts checks that the HNSW index can serve this query shape at all.
SET LOCAL enable_seqscan = off;
SET LOCAL enable_sort = off;
SELECT t_assert(position('chunk_embeddings_hnsw_model_1' IN t_plan(
  'SELECT chunk_id FROM rag.chunk_embeddings WHERE model_id = 1
   ORDER BY embedding::vector(1024) <=> (array_fill(0.5::real, ARRAY[1024]))::vector(1024) LIMIT 10')) > 0,
  'vector search uses the HNSW index for model 1');
SELECT t_assert(position('chunk_embeddings_hnsw_model_3' IN t_plan(
  'SELECT chunk_id FROM rag.chunk_embeddings WHERE model_id = 3
   ORDER BY embedding::halfvec(3072) <=> (array_fill(0.5::real, ARRAY[3072]))::halfvec(3072) LIMIT 10')) > 0,
  '3072-dim model uses its halfvec HNSW index');

ROLLBACK;
\echo 'All smoke tests passed; transaction rolled back.'
