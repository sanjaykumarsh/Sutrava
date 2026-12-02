-- 29: retention rules, legal holds and erasure (change 0011)
-- Applied automatically by the migrate service.
--
-- * retention_rules: how long each kind of data is kept, per tenant (defaults below when a tenant has no row).
-- * legal_holds: a tenant, knowledge base, document or user whose data must not be deleted until released.
--   Enforced here, for every caller: a held document can't be marked deleted (trigger), and the retention job
--   and user erasure check is_document_held() / is_user_held() before deleting anything.
-- * retention_runs: one row per tenant per day the nightly retention job ran, with what it removed.
-- * document_versions.files_removed_at: the stored files of a replaced or deleted version were removed.
-- * prune_audit_log(): the only way to delete audit entries, never newer than one year.

SET search_path = rag, public;

CREATE TABLE IF NOT EXISTS retention_rules (
  tenant_id  uuid NOT NULL REFERENCES tenants (id) ON DELETE CASCADE,
  kind       text NOT NULL CHECK (kind IN ('conversations', 'retrieval_traces', 'old_versions', 'deleted_files', 'audit_log')),
  days       integer NOT NULL CHECK (days >= 1),
  updated_by text,
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, kind),
  CHECK (kind <> 'audit_log' OR days >= 365)
);

CREATE TABLE IF NOT EXISTS legal_holds (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id   uuid NOT NULL REFERENCES tenants (id) ON DELETE CASCADE,
  scope       text NOT NULL CHECK (scope IN ('tenant', 'knowledge_base', 'document', 'user')),
  target      text NOT NULL,                     -- tenant / knowledge base / document id, or a user's principal key
  reason      text NOT NULL,
  created_by  text,
  created_at  timestamptz NOT NULL DEFAULT now(),
  released_by text,
  released_at timestamptz
);
CREATE INDEX IF NOT EXISTS legal_holds_active_idx ON legal_holds (tenant_id, scope, target) WHERE released_at IS NULL;

CREATE TABLE IF NOT EXISTS retention_runs (
  tenant_id uuid NOT NULL REFERENCES tenants (id) ON DELETE CASCADE,
  ran_on    date NOT NULL,
  ran_at    timestamptz NOT NULL DEFAULT now(),
  removed   jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (tenant_id, ran_on)
);

ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS files_removed_at timestamptz;

DO $$ DECLARE t text; BEGIN
  FOREACH t IN ARRAY ARRAY['retention_rules', 'legal_holds', 'retention_runs'] LOOP
    EXECUTE format('ALTER TABLE rag.%I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON rag.%I', t);
    EXECUTE format('CREATE POLICY tenant_isolation ON rag.%I TO rag_app, rag_ingest
                    USING (tenant_id = (SELECT current_tenant())) WITH CHECK (tenant_id = (SELECT current_tenant()))', t);
  END LOOP;
END $$;
GRANT SELECT, INSERT, UPDATE, DELETE ON retention_rules, legal_holds, retention_runs TO rag_console;
GRANT SELECT, INSERT, UPDATE ON retention_runs TO rag_ingest;
GRANT SELECT ON retention_rules, legal_holds TO rag_ingest;

CREATE OR REPLACE FUNCTION is_document_held(p_document_id uuid) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT EXISTS (
    SELECT 1 FROM rag.documents d JOIN rag.legal_holds h ON h.tenant_id = d.tenant_id AND h.released_at IS NULL
    WHERE d.id = p_document_id
      AND ((h.scope = 'tenant' AND h.target = d.tenant_id::text)
        OR (h.scope = 'knowledge_base' AND h.target = d.knowledge_base_id::text)
        OR (h.scope = 'document' AND h.target = d.id::text)))
$$;

CREATE OR REPLACE FUNCTION is_user_held(p_tenant_id uuid, p_principal_key text) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT EXISTS (SELECT 1 FROM rag.legal_holds h WHERE h.tenant_id = p_tenant_id AND h.released_at IS NULL
                   AND ((h.scope = 'tenant' AND h.target = p_tenant_id::text)
                     OR (h.scope = 'user' AND h.target = p_principal_key)))
$$;

CREATE OR REPLACE FUNCTION is_knowledge_base_held(p_knowledge_base_id uuid) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT EXISTS (SELECT 1 FROM rag.knowledge_bases kb JOIN rag.legal_holds h ON h.tenant_id = kb.tenant_id
                   AND h.released_at IS NULL
                 WHERE kb.id = p_knowledge_base_id
                   AND ((h.scope = 'tenant' AND h.target = kb.tenant_id::text)
                     OR (h.scope = 'knowledge_base' AND h.target = kb.id::text)))
$$;
GRANT EXECUTE ON FUNCTION is_document_held(uuid), is_user_held(uuid, text), is_knowledge_base_held(uuid)
  TO rag_app, rag_ingest, rag_console;

-- a held document can't be deleted, whoever tries (console, API, folder sync)
CREATE OR REPLACE FUNCTION block_held_document_delete() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.status = 'deleted' AND OLD.status <> 'deleted' AND rag.is_document_held(NEW.id) THEN
    RAISE EXCEPTION 'document % is on legal hold and can''t be deleted', NEW.id USING ERRCODE = 'P0001',
      HINT = 'Release the legal hold on the Data retention page first.';
  END IF;
  RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS trg_block_held_document_delete ON documents;
CREATE TRIGGER trg_block_held_document_delete BEFORE UPDATE OF status ON documents
  FOR EACH ROW EXECUTE FUNCTION block_held_document_delete();

-- audit entries are append-only; only this removes old ones, and never anything under a year old
CREATE OR REPLACE FUNCTION prune_audit_log(p_tenant_id uuid, p_days integer) RETURNS integer
LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE n integer;
BEGIN
  IF p_days < 365 THEN
    RAISE EXCEPTION 'audit entries are kept for at least 365 days';
  END IF;
  IF rag.is_user_held(p_tenant_id, '') THEN      -- a tenant-wide hold keeps the whole audit trail
    RETURN 0;
  END IF;
  DELETE FROM rag.audit_log WHERE tenant_id = p_tenant_id AND at < now() - make_interval(days => p_days);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;
REVOKE ALL ON FUNCTION prune_audit_log(uuid, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION prune_audit_log(uuid, integer) TO rag_ingest, rag_console;

CREATE TRIGGER trg_audit_legal_holds AFTER INSERT OR UPDATE OR DELETE ON legal_holds
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();

-- tenants whose retention job hasn't run on p_day yet. SECURITY DEFINER: the worker's maintenance runs without
-- a tenant, and row-level security would otherwise show it none.
CREATE OR REPLACE FUNCTION tenants_due_for_retention(p_day date) RETURNS SETOF uuid
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT t.id FROM rag.tenants t
  WHERE NOT EXISTS (SELECT 1 FROM rag.retention_runs r WHERE r.tenant_id = t.id AND r.ran_on = p_day)
$$;
REVOKE ALL ON FUNCTION tenants_due_for_retention(date) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION tenants_due_for_retention(date) TO rag_ingest;
