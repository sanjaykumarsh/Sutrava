-- 26: usage analytics (change 0010)
-- Applied automatically by the migrate service.
--
-- * messages.first_token_ms: time from the start of a request to the first streamed word. The answer
--   pipeline already measured it for Langfuse; the console's Usage page now reports it too.
-- * model_prices: what each cloud model costs, entered by an admin on the Usage page, so token counts can
--   be turned into an estimated cost. Local (Ollama) models cost nothing and need no row. Platform-wide,
--   not per tenant: a provider charges the same whoever asks.

SET search_path = rag, public;

ALTER TABLE messages ADD COLUMN IF NOT EXISTS first_token_ms integer;

CREATE TABLE IF NOT EXISTS model_prices (
  model             text PRIMARY KEY,                     -- as stored in messages.model, e.g. 'gemini:gemini-3.5-flash'
  input_per_million  numeric(12,4) NOT NULL CHECK (input_per_million >= 0),
  output_per_million numeric(12,4) NOT NULL CHECK (output_per_million >= 0),
  currency          text NOT NULL DEFAULT 'USD',
  updated_by        text,
  updated_at        timestamptz NOT NULL DEFAULT now()
);

GRANT SELECT, INSERT, UPDATE, DELETE ON model_prices TO rag_console;

-- Speeds up the Usage page's per-period queries
CREATE INDEX IF NOT EXISTS messages_tenant_created_idx ON messages (tenant_id, created_at);
