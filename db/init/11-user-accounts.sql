-- 11: local user accounts (username + password) for the console and the chat page
-- Apply to an existing database once with:
--   Get-Content db/init/11-user-accounts.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1

SET search_path = rag, public;

CREATE TABLE users (
  id                    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id             uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
  username              text NOT NULL,                 -- stored lower-case
  display_name          text,
  email                 text,
  password_hash         text NOT NULL,                 -- Argon2id
  role                  text NOT NULL DEFAULT 'member' CHECK (role IN ('admin', 'member')),
                        -- admin: console (all tenants) + chat; member: chat only
  principal_key         text NOT NULL,                 -- 'user:<username>' (document permissions)
  is_active             boolean NOT NULL DEFAULT true,
  must_change_password  boolean NOT NULL DEFAULT false,
  session_version       int NOT NULL DEFAULT 1,        -- bumped to sign the user out everywhere
  failed_attempts       int NOT NULL DEFAULT 0,
  locked_until          timestamptz,
  last_login_at         timestamptz,
  password_changed_at   timestamptz NOT NULL DEFAULT now(),
  created_at            timestamptz NOT NULL DEFAULT now(),
  updated_at            timestamptz NOT NULL DEFAULT now(),
  CHECK (username = lower(username) AND username ~ '^[a-z0-9._-]{2,40}$')
);
CREATE UNIQUE INDEX users_username_key ON users (username);   -- usernames are unique across tenants
CREATE TRIGGER trg_users_updated_at BEFORE UPDATE ON users FOR EACH ROW EXECUTE FUNCTION set_updated_at();
-- audit account changes (not every login, which updates last_login_at / failed_attempts)
CREATE TRIGGER trg_audit_users AFTER INSERT OR DELETE OR UPDATE OF role, is_active, password_hash, tenant_id, username
  ON users FOR EACH ROW EXECUTE FUNCTION audit_row_change();

ALTER TABLE users ENABLE ROW LEVEL SECURITY;          -- app roles have no policies: only the functions below
GRANT SELECT, INSERT, UPDATE, DELETE ON users TO rag_console;

-- The audit trigger records changed columns; never write password hashes into the audit log.
CREATE OR REPLACE FUNCTION audit_row_change() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = rag, public AS $$
DECLARE
  r record := coalesce(NEW, OLD);
  v_details jsonb := '{}';
BEGIN
  IF TG_OP = 'UPDATE' THEN
    SELECT coalesce(jsonb_object_agg(n.key,
             CASE WHEN n.key IN ('password_hash', 'key_hash') THEN '"(changed)"'::jsonb
                  ELSE jsonb_build_object('old', o.value, 'new', n.value) END), '{}')
    INTO v_details
    FROM jsonb_each(to_jsonb(NEW)) n JOIN jsonb_each(to_jsonb(OLD)) o USING (key)
    WHERE n.value IS DISTINCT FROM o.value
      AND n.key NOT IN ('updated_at', 'content_md', 'tsv', 'session_version');
  END IF;
  INSERT INTO rag.audit_log (tenant_id, db_role, actor, action, object_type, object_id, details)
  VALUES (r.tenant_id, session_user, rag.current_actor(), TG_OP, TG_TABLE_NAME, r.id::text, v_details);
  RETURN NULL;
END $$;

-- ---------------------------------------------------------------------------
-- The query API (rag_app) can't read users. It signs people in through these functions.
-- Password checking happens in the application (Argon2id); these only fetch and record.
-- ---------------------------------------------------------------------------
CREATE FUNCTION login_lookup(p_username text)
RETURNS TABLE (user_id uuid, tenant_id uuid, password_hash text, role text, principal_key text, is_active boolean,
               must_change_password boolean, session_version int, locked_until timestamptz, display_name text)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT id, tenant_id, password_hash, role, principal_key, is_active, must_change_password, session_version,
         locked_until, display_name
  FROM rag.users WHERE username = lower(p_username)
$$;

-- ok -> reset counters; failure -> count it and lock for p_lock after p_max failures
CREATE FUNCTION login_record(p_user_id uuid, p_ok boolean, p_max int DEFAULT 5,
                             p_lock interval DEFAULT '15 minutes') RETURNS void
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  UPDATE rag.users SET
    failed_attempts = CASE WHEN p_ok THEN 0 ELSE failed_attempts + 1 END,
    locked_until    = CASE WHEN p_ok THEN NULL
                           WHEN failed_attempts + 1 >= p_max THEN now() + p_lock ELSE locked_until END,
    last_login_at   = CASE WHEN p_ok THEN now() ELSE last_login_at END
  WHERE id = p_user_id
$$;

-- current state of a session's user (is it still active, same session version, which role?)
CREATE FUNCTION session_user_state(p_user_id uuid)
RETURNS TABLE (is_active boolean, session_version int, role text, must_change_password boolean)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT is_active, session_version, role, must_change_password FROM rag.users WHERE id = p_user_id
$$;

-- self-service password change (the application verified the old password first)
CREATE FUNCTION set_own_password(p_user_id uuid, p_hash text) RETURNS int
LANGUAGE sql SECURITY DEFINER SET search_path = rag, public AS $$
  UPDATE rag.users SET password_hash = p_hash, must_change_password = false, password_changed_at = now(),
                       session_version = session_version + 1, failed_attempts = 0, locked_until = NULL
  WHERE id = p_user_id RETURNING session_version
$$;

REVOKE EXECUTE ON FUNCTION login_lookup(text), login_record(uuid, boolean, int, interval),
                           session_user_state(uuid), set_own_password(uuid, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION login_lookup(text), login_record(uuid, boolean, int, interval),
                          session_user_state(uuid), set_own_password(uuid, text) TO rag_app, rag_console;
