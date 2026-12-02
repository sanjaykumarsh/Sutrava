-- 03: row-level security and grants
--
-- Layer 1 (both app roles): tenant isolation on every tenant-owned table.
-- Layer 2 (rag_app only):   document permissions (acl overlaps the reader's principal keys),
--                           and users only see their own conversations and feedback.
-- The admin superuser bypasses RLS and is used only for migrations and maintenance.
--
-- Functions are wrapped in (SELECT ...) so Postgres evaluates them once per query, not per row.

SET search_path = rag, public;

DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY[
    'principals', 'principal_memberships', 'knowledge_bases', 'sources', 'documents',
    'document_versions', 'document_elements', 'ingestion_jobs', 'chunks', 'chunk_embeddings',
    'entity_types', 'relation_types', 'entities', 'entity_mentions', 'relations', 'glossary_terms',
    'wiki_pages', 'wiki_page_sources', 'wiki_page_links', 'wiki_lint_findings',
    'conversations', 'messages', 'message_citations', 'retrieval_traces', 'feedback', 'query_cache',
    'structured_datasets', 'eval_datasets', 'eval_cases', 'eval_runs', 'eval_results'
  ] LOOP
    EXECUTE format('ALTER TABLE rag.%I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format(
      'CREATE POLICY tenant_isolation ON rag.%I TO rag_app, rag_ingest
         USING (tenant_id = (SELECT rag.current_tenant()))
         WITH CHECK (tenant_id = (SELECT rag.current_tenant()))', t);
  END LOOP;

  -- Document permissions for readers
  FOREACH t IN ARRAY ARRAY['documents', 'chunks', 'entities', 'relations', 'wiki_pages', 'structured_datasets'] LOOP
    EXECUTE format(
      'CREATE POLICY acl_read ON rag.%I AS RESTRICTIVE FOR SELECT TO rag_app
         USING (acl && (SELECT rag.current_principals()))', t);
  END LOOP;
END $$;

-- Child rows are visible only when the parent is visible (the subquery is itself RLS-filtered)
CREATE POLICY acl_read ON document_versions AS RESTRICTIVE FOR SELECT TO rag_app
  USING (EXISTS (SELECT 1 FROM rag.documents d WHERE d.id = document_id));
CREATE POLICY acl_read ON document_elements AS RESTRICTIVE FOR SELECT TO rag_app
  USING (EXISTS (SELECT 1 FROM rag.documents d WHERE d.id = document_id));
CREATE POLICY acl_read ON chunk_embeddings AS RESTRICTIVE FOR SELECT TO rag_app
  USING (EXISTS (SELECT 1 FROM rag.chunks c WHERE c.id = chunk_id));

-- Users see and change only their own conversations, messages and feedback
CREATE POLICY own_rows ON conversations AS RESTRICTIVE TO rag_app
  USING (principal_key = (SELECT rag.current_actor()))
  WITH CHECK (principal_key = (SELECT rag.current_actor()));
CREATE POLICY own_rows ON messages AS RESTRICTIVE TO rag_app
  USING (EXISTS (SELECT 1 FROM rag.conversations c WHERE c.id = conversation_id))
  WITH CHECK (EXISTS (SELECT 1 FROM rag.conversations c WHERE c.id = conversation_id));
CREATE POLICY own_rows ON feedback AS RESTRICTIVE TO rag_app
  USING (principal_key = (SELECT rag.current_actor()))
  WITH CHECK (principal_key = (SELECT rag.current_actor()));

-- Tenants see only their own tenant row
ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
CREATE POLICY own_tenant ON tenants TO rag_app, rag_ingest
  USING (id = (SELECT rag.current_tenant()));

-- Prompt templates: global (tenant_id NULL) plus the tenant's own
ALTER TABLE prompt_templates ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_or_global ON prompt_templates TO rag_app, rag_ingest
  USING (tenant_id IS NULL OR tenant_id = (SELECT rag.current_tenant()))
  WITH CHECK (tenant_id = (SELECT rag.current_tenant()));

-- Audit log: written only by the SECURITY DEFINER trigger; no app role can read or change it
ALTER TABLE audit_log ENABLE ROW LEVEL SECURITY;

-- =====================================================================
-- Grants
-- =====================================================================

-- Ingestion workers: full read/write on content (still tenant-isolated)
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA rag TO rag_ingest;
REVOKE ALL ON audit_log FROM rag_ingest;
REVOKE INSERT, UPDATE, DELETE ON embedding_models, tenants FROM rag_ingest;

-- Query API: read content, write only chat, tracing, feedback and cache tables
GRANT SELECT ON ALL TABLES IN SCHEMA rag TO rag_app;
REVOKE ALL ON audit_log FROM rag_app;
GRANT INSERT, UPDATE, DELETE ON conversations, messages, message_citations,
  retrieval_traces, feedback, query_cache TO rag_app;
