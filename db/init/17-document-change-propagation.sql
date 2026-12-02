-- 17: when a document changes, everything derived from it follows - in the database, for every caller
-- (console, API, folder sync, duplicate uploads). Applied automatically by the migrate service.
--
-- * Becomes confidential/restricted: its cloud-model vectors are deleted; wiki pages built from it are
--   marked stale and classified confidential, and their backing wiki documents become confidential too
--   (which deletes THEIR cloud vectors through this same trigger). The next wiki compile rebuilds those
--   pages with the local model.
-- * Permissions change or it is deleted: the knowledge graph's entity / relation ACLs are recomputed and
--   orphans pruned (rag.refresh_graph), instead of waiting for the next extraction job.
--
-- Named trg_documents_zz_* so it fires after trg_documents_propagate (same-event triggers fire in name
-- order): by then the document's chunks carry the new ACL / classification and deleted ones are inactive.

SET search_path = rag, public;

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
  END IF;
  IF NEW.acl IS DISTINCT FROM OLD.acl OR (NEW.status = 'deleted' AND OLD.status IS DISTINCT FROM 'deleted') THEN
    PERFORM refresh_graph(NEW.knowledge_base_id);
  END IF;
  RETURN NULL;
END $$;

DROP TRIGGER IF EXISTS trg_documents_zz_privacy_graph ON documents;
CREATE TRIGGER trg_documents_zz_privacy_graph AFTER UPDATE OF classification, acl, status ON documents
  FOR EACH ROW EXECUTE FUNCTION trg_document_privacy_graph();
