-- 30: platform admins and tenant admins (change 0014)
-- Applied automatically by the migrate service.
--
-- * users.is_platform_admin: may manage every tenant and the platform itself (tenants, embedding models,
--   backups). Every other admin is a tenant admin: the console shows them only their own tenant.
--   Admins that exist when this runs become platform admins.
-- * rag_tenant_admin: the role a tenant admin's console requests run as. It has the console's table rights
--   but, unlike rag_console, row-level security applies to it: every row must belong to app.tenant_id.
--   So a tenant admin can't reach another tenant's data, even with another tenant's ids in the URL.

SET search_path = rag, public;

ALTER TABLE users ADD COLUMN IF NOT EXISTS is_platform_admin boolean NOT NULL DEFAULT false;
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM users WHERE is_platform_admin) THEN
    UPDATE users SET is_platform_admin = true WHERE role = 'admin';
  END IF;
END $$;
ALTER TABLE users DROP CONSTRAINT IF EXISTS users_platform_admin_is_admin;
ALTER TABLE users ADD CONSTRAINT users_platform_admin_is_admin CHECK (NOT is_platform_admin OR role = 'admin');

-- the session check also says whether the user is a platform admin, and which tenant they belong to
DROP FUNCTION IF EXISTS session_user_state(uuid);
CREATE FUNCTION session_user_state(p_user_id uuid)
RETURNS TABLE (is_active boolean, session_version int, role text, must_change_password boolean,
               is_platform_admin boolean, tenant_id uuid)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT is_active, session_version, role, must_change_password, is_platform_admin, tenant_id
  FROM rag.users WHERE id = p_user_id
$$;
REVOKE EXECUTE ON FUNCTION session_user_state(uuid) FROM PUBLIC;

-- ---------------------------------------------------------------------------
-- the tenant admin role
-- ---------------------------------------------------------------------------
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_tenant_admin') THEN
    CREATE ROLE rag_tenant_admin NOLOGIN NOBYPASSRLS;
  END IF;
END $$;
GRANT rag_tenant_admin TO rag_console;
GRANT USAGE ON SCHEMA rag TO rag_tenant_admin;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA rag TO rag_tenant_admin;
GRANT EXECUTE ON FUNCTION session_user_state(uuid) TO rag_app, rag_console, rag_tenant_admin;
GRANT EXECUTE ON FUNCTION login_lookup(text), login_record(uuid, boolean, int, interval), set_own_password(uuid, text),
                          audit_event(uuid, text, text, text, jsonb), prune_audit_log(uuid, int) TO rag_tenant_admin;

-- the console's table rights, table by table
DO $$
DECLARE r record; p text;
BEGIN
  FOR r IN SELECT c.oid, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = 'rag' AND c.relkind IN ('r', 'p') AND c.relname <> 'schema_migrations' LOOP
    FOREACH p IN ARRAY ARRAY['SELECT', 'INSERT', 'UPDATE', 'DELETE'] LOOP
      IF has_table_privilege('rag_console', r.oid, p) THEN
        EXECUTE format('GRANT %s ON rag.%I TO rag_tenant_admin', p, r.relname);
      END IF;
    END LOOP;
  END LOOP;
END $$;
-- platform-wide tables: read only
REVOKE INSERT, UPDATE, DELETE ON embedding_models, model_prices, tenants FROM rag_tenant_admin;

-- one policy per tenant table: only rows of the current tenant, read and written
DO $$
DECLARE r record;
BEGIN
  FOR r IN SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = 'rag' AND c.relkind IN ('r', 'p') AND c.relrowsecurity
             AND c.relname NOT IN ('chunking_strategies', 'prompt_templates', 'audit_log', 'tenants')
             AND EXISTS (SELECT 1 FROM pg_attribute a WHERE a.attrelid = c.oid AND a.attname = 'tenant_id'
                         AND NOT a.attisdropped) LOOP
    EXECUTE format('DROP POLICY IF EXISTS tenant_admin ON rag.%I', r.relname);
    EXECUTE format('CREATE POLICY tenant_admin ON rag.%I TO rag_tenant_admin '
                   'USING (tenant_id = rag.current_tenant()) WITH CHECK (tenant_id = rag.current_tenant())', r.relname);
  END LOOP;
END $$;

-- strategies and prompts: the platform's global ones (no tenant) can be read and used, not changed
DROP POLICY IF EXISTS tenant_admin_read ON chunking_strategies;
CREATE POLICY tenant_admin_read ON chunking_strategies FOR SELECT TO rag_tenant_admin
  USING (tenant_id IS NULL OR tenant_id = rag.current_tenant());
DROP POLICY IF EXISTS tenant_admin_write ON chunking_strategies;
CREATE POLICY tenant_admin_write ON chunking_strategies FOR ALL TO rag_tenant_admin
  USING (tenant_id = rag.current_tenant()) WITH CHECK (tenant_id = rag.current_tenant());
DROP POLICY IF EXISTS tenant_admin_read ON prompt_templates;
CREATE POLICY tenant_admin_read ON prompt_templates FOR SELECT TO rag_tenant_admin
  USING (tenant_id IS NULL OR tenant_id = rag.current_tenant());
DROP POLICY IF EXISTS tenant_admin_write ON prompt_templates;
CREATE POLICY tenant_admin_write ON prompt_templates FOR ALL TO rag_tenant_admin
  USING (tenant_id = rag.current_tenant()) WITH CHECK (tenant_id = rag.current_tenant());

-- the audit log: their tenant's entries (written by the SECURITY DEFINER trigger and audit_event)
DROP POLICY IF EXISTS tenant_admin ON audit_log;
CREATE POLICY tenant_admin ON audit_log FOR SELECT TO rag_tenant_admin USING (tenant_id = rag.current_tenant());

-- their own tenant's row only
DROP POLICY IF EXISTS tenant_admin ON tenants;
CREATE POLICY tenant_admin ON tenants FOR SELECT TO rag_tenant_admin USING (id = rag.current_tenant());
