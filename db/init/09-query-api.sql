-- 09: query API - API keys, authentication, answer metadata
-- Apply to an existing database once with:
--   Get-Content db/init/09-query-api.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

-- API keys: only a SHA-256 hash is stored. The key itself is shown once, when created.
CREATE TABLE api_keys (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id      uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
  principal_key  text NOT NULL,              -- who the key acts as, e.g. 'user:alex'
  name           text NOT NULL,              -- e.g. 'Chat page', 'Alex laptop'
  key_prefix     text NOT NULL,              -- first characters, to recognise the key in lists
  key_hash       text NOT NULL UNIQUE,
  created_at     timestamptz NOT NULL DEFAULT now(),
  last_used_at   timestamptz,
  expires_at     timestamptz,
  revoked_at     timestamptz
);
CREATE INDEX ON api_keys (tenant_id);

ALTER TABLE api_keys ENABLE ROW LEVEL SECURITY;   -- no app-role policies: only the function below reads it
GRANT SELECT, INSERT, UPDATE, DELETE ON api_keys TO rag_console;
-- audit creation, renaming, revocation and deletion (not every use, which updates last_used_at)
CREATE TRIGGER trg_audit_api_keys AFTER INSERT OR DELETE OR UPDATE OF name, revoked_at, expires_at ON api_keys
  FOR EACH ROW EXECUTE FUNCTION audit_row_change();

-- The API runs as rag_app, which can't see api_keys. It calls this function, which returns
-- who the key belongs to (or nothing) and records when it was last used.
CREATE FUNCTION authenticate_api_key(p_key_hash text)
RETURNS TABLE (key_id uuid, tenant_id uuid, principal_key text)
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  UPDATE rag.api_keys k SET last_used_at = now()
  WHERE k.key_hash = p_key_hash AND k.revoked_at IS NULL AND (k.expires_at IS NULL OR k.expires_at > now())
  RETURNING k.id, k.tenant_id, k.principal_key
$$;
REVOKE EXECUTE ON FUNCTION authenticate_api_key(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION authenticate_api_key(text) TO rag_app;

-- Answer metadata
ALTER TABLE messages ADD COLUMN fallback_reason text;     -- why a later model in the chain answered
ALTER TABLE messages ADD COLUMN privacy_mode text;        -- 'standard' or 'local_only'

-- The query API reads knowledge bases and prompt templates as rag_app (already granted SELECT),
-- and writes conversations, messages, citations, traces and feedback (already granted).
