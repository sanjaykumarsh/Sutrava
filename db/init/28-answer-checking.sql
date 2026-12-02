-- 28: answer checking (change 0009)
-- Applied automatically by the migrate service.
--
-- After an answer streams, each claim sentence is checked against the passages it cites by a local
-- natural-language-inference model (guard service). The share of supported sentences is stored per answer
-- (partly supported counts half); the sentences not found in the sources are kept in messages.flags.check.

SET search_path = rag, public;

ALTER TABLE messages ADD COLUMN IF NOT EXISTS support_score real;
