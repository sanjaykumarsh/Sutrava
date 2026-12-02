-- 06: link prompt templates to Langfuse prompt management
-- Langfuse is the system of record for prompts (versions, labels, history, playground).
-- rag.prompt_templates keeps a copy of the version labelled 'production', so the API
-- still works if Langfuse is unreachable, and records which Langfuse version it came from.
-- Apply to an existing database once with:
--   Get-Content db/init/06-langfuse-prompts.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

ALTER TABLE prompt_templates ADD COLUMN langfuse_name text;       -- e.g. 'rag/answer' or 'rag/tenants/acme/answer'
ALTER TABLE prompt_templates ADD COLUMN langfuse_version int;     -- Langfuse version this row matches
ALTER TABLE prompt_templates ADD COLUMN commit_message text;
ALTER TABLE prompt_templates ADD COLUMN synced_at timestamptz;

-- At most one active version per (tenant, name)
CREATE UNIQUE INDEX prompt_templates_one_active
  ON prompt_templates (coalesce(tenant_id, '00000000-0000-0000-0000-000000000000'), name) WHERE is_active;

UPDATE prompt_templates SET langfuse_name = 'rag/' || name WHERE tenant_id IS NULL;

-- Messages already store trace_id; also keep the exact prompt version used for each answer
ALTER TABLE messages ADD COLUMN langfuse_prompt text;             -- 'rag/answer@3'

-- Prompts the ingestion pipeline uses
INSERT INTO prompt_templates (tenant_id, name, version, is_active, langfuse_name, template) VALUES
  (NULL, 'chunk_context', 1, true, 'rag/chunk_context',
   'Here is a document titled "{{title}}":' || E'\n<document>\n{{document}}\n</document>\n\n'
   || 'Here is a chunk from that document:' || E'\n<chunk>\n{{chunk}}\n</chunk>\n\n'
   || 'Write one or two sentences that situate this chunk within the overall document, to improve '
   || 'search retrieval of the chunk. Answer only with the sentences.'),
  (NULL, 'entity_extract', 1, true, 'rag/entity_extract',
   'Extract entities and relationships from the text. Use only these entity types: {{entity_types}}. '
   || 'Use only these relationship types: {{relation_types}}. Return JSON: '
   || '{"entities": [{"name", "type", "aliases"}], "relations": [{"source", "type", "target"}]}. '
   || 'Do not invent facts that are not stated in the text.' || E'\n\nText:\n{{text}}'),
  (NULL, 'wiki_compile', 1, true, 'rag/wiki_compile',
   'You maintain a wiki page titled "{{page_title}}". Update it using the new source excerpts. '
   || 'Keep existing correct content, add new facts, and mark contradictions explicitly. '
   || 'Every claim must cite its source as [chunk:<id>]. Write Markdown.'
   || E'\n\nCurrent page:\n{{current_page}}\n\nNew sources:\n{{sources}}');
