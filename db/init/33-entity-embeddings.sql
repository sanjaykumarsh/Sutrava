-- 33: entities found by meaning, and two hops through the graph (change 0023)
-- Applied automatically by the migrate service.
--
-- * entity_embeddings: one vector per entity, from its name, type, aliases and description. Always embedded with a
--   LOCAL model (entity names and descriptions come from the documents), so nothing leaves the machine.
--   text_hash tells when the entity's text changed and the vector must be redone. Readers see a vector only when
--   they may see its entity (row-level security), like chunk_embeddings.
-- * match_entities: the entities a question is about, by spelling (find_entities, trigram) or by meaning
--   (cosine similarity of the question's local vector); name matches first, then the closest in meaning.

SET search_path = rag, public;

CREATE TABLE IF NOT EXISTS entity_embeddings (
  entity_id   uuid NOT NULL REFERENCES entities (id) ON DELETE CASCADE,
  model_id    int NOT NULL REFERENCES embedding_models (id),
  tenant_id   uuid NOT NULL REFERENCES tenants (id) ON DELETE CASCADE,
  text_hash   text NOT NULL,
  embedding   vector NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (entity_id, model_id)
);
CREATE INDEX IF NOT EXISTS entity_embeddings_model_idx ON entity_embeddings (model_id);

ALTER TABLE entity_embeddings ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON entity_embeddings;
CREATE POLICY tenant_isolation ON entity_embeddings TO rag_app, rag_ingest
  USING (tenant_id = (SELECT rag.current_tenant()))
  WITH CHECK (tenant_id = (SELECT rag.current_tenant()));
DROP POLICY IF EXISTS acl_read ON entity_embeddings;
CREATE POLICY acl_read ON entity_embeddings AS RESTRICTIVE FOR SELECT TO rag_app
  USING (EXISTS (SELECT 1 FROM rag.entities e WHERE e.id = entity_id));

GRANT SELECT, INSERT, UPDATE, DELETE ON entity_embeddings TO rag_ingest, rag_console;
GRANT SELECT ON entity_embeddings TO rag_app;

CREATE OR REPLACE FUNCTION match_entities(p_knowledge_base_id uuid, p_text text, p_embedding vector,
                                          p_model_id int, p_min_similarity real DEFAULT 0.6,
                                          p_min_cosine real DEFAULT 0.6, p_limit int DEFAULT 3)
RETURNS TABLE (entity_id uuid, canonical_name text, similarity real, matched_by text)
LANGUAGE sql STABLE AS $$
  WITH spelled AS (
    SELECT f.entity_id, f.similarity::real AS sim, 'name'::text AS how
    FROM rag.find_entities(p_knowledge_base_id, p_text, p_min_similarity) f
  ), meant AS (
    SELECT x.entity_id, x.sim, 'meaning'::text AS how
    FROM (SELECT ee.entity_id, (1 - (ee.embedding <=> p_embedding))::real AS sim
          FROM rag.entity_embeddings ee JOIN rag.entities e ON e.id = ee.entity_id
          WHERE p_embedding IS NOT NULL AND ee.model_id = p_model_id
            AND e.knowledge_base_id = p_knowledge_base_id
            AND vector_dims(ee.embedding) = vector_dims(p_embedding)) x
    WHERE x.sim >= p_min_cosine
  ), best AS (
    SELECT DISTINCT ON (u.entity_id) u.entity_id, u.sim, u.how
    FROM (SELECT * FROM spelled UNION ALL SELECT * FROM meant) u
    ORDER BY u.entity_id, (u.how = 'name') DESC, u.sim DESC
  )
  SELECT b.entity_id, e.canonical_name, b.sim, b.how
  FROM best b JOIN rag.entities e ON e.id = b.entity_id
  ORDER BY (b.how = 'name') DESC, b.sim DESC, e.canonical_name   -- a name match is surer than a match by meaning
  LIMIT p_limit
$$;
GRANT EXECUTE ON FUNCTION match_entities(uuid, text, vector, int, real, real, int) TO rag_app, rag_ingest, rag_console;
