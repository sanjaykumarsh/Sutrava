-- 35: the MCP channel (change 0026)
-- Applied automatically by the migrate service.
--
-- AI tools reach the query API over MCP (/mcp), and whatever a tool gets back is read by the tool's own model,
-- usually a cloud model. So a request arriving over MCP reads only:
--   * documents whose access includes 'public' (the caller's groups are ignored, even for an admin's key), and
--   * classifications the knowledge base lets cloud models read: {public, internal} minus its
--     privacy.local_only_classifications (default confidential and restricted), and nothing at all when the
--     knowledge base keeps questions local ("nothing leaves this machine") or hasn't turned MCP on
--     (config.mcp.enabled).
-- Entities, relations and spreadsheet tables are hidden under MCP: entity names can come from documents MCP may
-- not see. The API marks MCP transactions with set_request_context(..., p_channel => 'mcp'); the restrictive
-- policies below apply only then. Child tables (chunk_embeddings, document_versions, document_elements) already
-- follow their parents.

SET search_path = rag, public;

CREATE OR REPLACE FUNCTION current_channel() RETURNS text LANGUAGE sql STABLE AS $$
  SELECT coalesce(current_setting('app.channel', true), '')
$$;

DROP FUNCTION IF EXISTS set_request_context(uuid, text, boolean);
CREATE OR REPLACE FUNCTION set_request_context(p_tenant_id uuid, p_actor text DEFAULT NULL, p_local boolean DEFAULT true,
                                               p_channel text DEFAULT NULL)
RETURNS text[] LANGUAGE plpgsql AS $$
DECLARE v_keys text[];
BEGIN
  PERFORM set_config('app.tenant_id', p_tenant_id::text, p_local);
  PERFORM set_config('app.actor', coalesce(p_actor, ''), p_local);
  PERFORM set_config('app.channel', coalesce(p_channel, ''), p_local);
  v_keys := CASE WHEN p_actor IS NULL OR p_channel = 'mcp' THEN ARRAY['public']
                 ELSE rag.resolve_principal_keys(p_actor) END;
  PERFORM set_config('app.principals', array_to_string(v_keys, ','), p_local);
  RETURN v_keys;
END $$;

-- The classifications a knowledge base offers over MCP: at most public and internal (confidential and restricted
-- never), minus the ones it keeps local. SECURITY DEFINER so it reads the knowledge base's config without going
-- through the policies it is part of.
CREATE OR REPLACE FUNCTION mcp_classes(p_kb uuid) RETURNS text[]
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, pg_temp AS $$
  SELECT coalesce((
    SELECT array_agg(c ORDER BY c)
    FROM knowledge_bases kb, unnest(ARRAY['public', 'internal']) AS c
    WHERE kb.id = p_kb
      AND kb.config->'mcp'->>'enabled' = 'true'
      AND coalesce(kb.config->'privacy'->>'questions_local', 'false') <> 'true'
      AND c <> ALL (ARRAY(SELECT jsonb_array_elements_text(
                            CASE WHEN jsonb_typeof(kb.config->'privacy'->'local_only_classifications') = 'array'
                                 THEN kb.config->'privacy'->'local_only_classifications' ELSE '[]' END)))
  ), '{}'::text[])
$$;
REVOKE ALL ON FUNCTION mcp_classes(uuid) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION mcp_classes(uuid) TO rag_app;

DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['knowledge_bases', 'documents', 'chunks', 'wiki_pages', 'entities', 'relations',
                           'structured_datasets'] LOOP
    EXECUTE format('DROP POLICY IF EXISTS mcp_only ON rag.%I', t);
  END LOOP;
END $$;

CREATE POLICY mcp_only ON knowledge_bases AS RESTRICTIVE FOR SELECT TO rag_app
  USING ((SELECT rag.current_channel()) <> 'mcp' OR cardinality(rag.mcp_classes(id)) > 0);

-- Wiki pages carry their own access and classification (the strictest of their sources), so they follow the same rule.
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['documents', 'chunks', 'wiki_pages'] LOOP
    EXECUTE format(
      'CREATE POLICY mcp_only ON rag.%I AS RESTRICTIVE FOR SELECT TO rag_app
         USING ((SELECT rag.current_channel()) <> ''mcp''
                OR (''public'' = ANY(acl) AND classification = ANY(rag.mcp_classes(knowledge_base_id))))', t);
  END LOOP;
  FOREACH t IN ARRAY ARRAY['entities', 'relations', 'structured_datasets'] LOOP
    EXECUTE format(
      'CREATE POLICY mcp_only ON rag.%I AS RESTRICTIVE FOR SELECT TO rag_app
         USING ((SELECT rag.current_channel()) <> ''mcp'')', t);
  END LOOP;
END $$;
