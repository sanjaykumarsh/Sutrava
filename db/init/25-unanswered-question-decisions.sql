-- 25: decisions on the console's Unanswered questions page (change 0005)
-- Applied automatically by the migrate service.
--
-- The page groups chat questions that weren't answered well by their normalised wording. An admin can
-- resolve a group (it comes back if someone asks it again afterwards) or ignore it (it stays hidden).
-- Only the decision is stored here, keyed by a hash of the normalised wording; the questions themselves
-- stay in rag.messages. The console writes an audit entry per decision (metadata only, no question text).

SET search_path = rag, public;

CREATE TABLE IF NOT EXISTS question_decisions (
  id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id         uuid NOT NULL REFERENCES tenants (id) ON DELETE CASCADE,
  knowledge_base_id uuid NOT NULL REFERENCES knowledge_bases (id) ON DELETE CASCADE,
  question_key      text NOT NULL,                       -- sha256 of the normalised question
  status            text NOT NULL CHECK (status IN ('resolved', 'ignored')),
  decided_by        text,
  decided_at        timestamptz NOT NULL DEFAULT now(),
  UNIQUE (knowledge_base_id, question_key)
);

ALTER TABLE question_decisions ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON question_decisions;
CREATE POLICY tenant_isolation ON question_decisions
  USING (tenant_id = (SELECT current_tenant())) WITH CHECK (tenant_id = (SELECT current_tenant()));

GRANT SELECT, INSERT, UPDATE, DELETE ON question_decisions TO rag_console;
