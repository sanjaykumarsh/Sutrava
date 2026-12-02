-- 12: knowledge graph extraction and LLM wiki compilation
-- Apply to an existing database once with:
--   Get-Content db/init/12-graph-and-wiki.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

-- 1. Default ontology: what extraction looks for. Tenants can add their own types.
CREATE FUNCTION seed_default_ontology(p_tenant uuid) RETURNS void LANGUAGE sql AS $$
  INSERT INTO rag.entity_types (tenant_id, name, description) VALUES
    (p_tenant, 'Person',       'A named individual'),
    (p_tenant, 'Role',         'A position or office, e.g. Treasurer, Coordinator, Secretary'),
    (p_tenant, 'Committee',    'A group with a purpose, e.g. Board of Governors, Operations Committee'),
    (p_tenant, 'Organization', 'A company, trust, bank or other organisation'),
    (p_tenant, 'Event',        'Something that happens at a time, e.g. harvest dinner, book fair, monthly meeting'),
    (p_tenant, 'Policy',       'A rule, guideline, by-law or procedure'),
    (p_tenant, 'Place',        'A location, hall or address')
  ON CONFLICT (tenant_id, name) DO NOTHING;
  INSERT INTO rag.relation_types (tenant_id, name, description) VALUES
    (p_tenant, 'HOLDS_ROLE',      'Person holds a Role'),
    (p_tenant, 'MEMBER_OF',       'Person or Role belongs to a Committee or Organization'),
    (p_tenant, 'REPORTS_TO',      'Role or Person reports to another Role, Person or Committee'),
    (p_tenant, 'RESPONSIBLE_FOR', 'Role, Person or Committee is responsible for an Event, Policy or task area'),
    (p_tenant, 'ORGANIZES',       'Person, Role or Committee organizes an Event'),
    (p_tenant, 'HELD_AT',         'Event takes place at a Place'),
    (p_tenant, 'PART_OF',         'Committee is part of an Organization, or Event part of a larger Event'),
    (p_tenant, 'GOVERNS',         'Policy applies to a Role, Committee, Event or Organization')
  ON CONFLICT (tenant_id, name) DO NOTHING;
$$;
SELECT seed_default_ontology(id) FROM tenants;

-- 2. Wiki pages: which sources they were built from (to rebuild only when those change) and
--    their classification (the strictest of their sources: a page built from confidential
--    sources is confidential, and was written by the local model).
ALTER TABLE wiki_pages ADD COLUMN source_hash text;
ALTER TABLE wiki_pages ADD COLUMN classification text NOT NULL DEFAULT 'internal';

-- 3. Mentions remember which document they came from (fast re-extraction of one document)
ALTER TABLE entity_mentions ADD COLUMN document_id uuid REFERENCES documents(id) ON DELETE CASCADE;
CREATE INDEX ON entity_mentions (document_id);

-- 4. After extraction: entity and relation permissions follow their evidence, orphans go away.
--    An entity is visible to anyone who can see at least one chunk mentioning it (union of ACLs);
--    a relation to anyone who can see its evidence chunk.
CREATE FUNCTION refresh_graph(p_kb uuid) RETURNS jsonb LANGUAGE plpgsql AS $$
DECLARE v_rel int; v_ent int;
BEGIN
  DELETE FROM rag.relations r WHERE r.knowledge_base_id = p_kb
    AND (r.evidence_chunk_id IS NULL OR NOT EXISTS (SELECT 1 FROM rag.chunks c WHERE c.id = r.evidence_chunk_id AND c.is_active));
  GET DIAGNOSTICS v_rel = ROW_COUNT;
  DELETE FROM rag.entities e WHERE e.knowledge_base_id = p_kb
    AND NOT EXISTS (SELECT 1 FROM rag.entity_mentions m JOIN rag.chunks c ON c.id = m.chunk_id
                    WHERE m.entity_id = e.id AND c.is_active)
    AND NOT EXISTS (SELECT 1 FROM rag.relations r WHERE r.source_entity_id = e.id OR r.target_entity_id = e.id);
  GET DIAGNOSTICS v_ent = ROW_COUNT;
  UPDATE rag.entities e SET acl = coalesce((
      SELECT array_agg(DISTINCT k ORDER BY k) FROM rag.entity_mentions m JOIN rag.chunks c ON c.id = m.chunk_id
      CROSS JOIN LATERAL unnest(c.acl) k WHERE m.entity_id = e.id AND c.is_active), '{}')
  WHERE e.knowledge_base_id = p_kb;
  UPDATE rag.relations r SET acl = c.acl FROM rag.chunks c
  WHERE r.knowledge_base_id = p_kb AND c.id = r.evidence_chunk_id AND r.acl IS DISTINCT FROM c.acl;
  RETURN jsonb_build_object('relations_removed', v_rel, 'entities_removed', v_ent);
END $$;

-- 5. Turn on graph + wiki per knowledge base: config {"graph": {"enabled": true}, "wiki": {"enabled": true}}
--    (off by default: extraction makes LLM calls for every chunk)
