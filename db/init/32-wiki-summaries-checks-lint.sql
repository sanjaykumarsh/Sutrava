-- 32: wiki summaries, checked wiki pages and wiki lint (change 0022)
-- Applied automatically by the migrate service.
--
-- * wiki_pages.summary_of: a summary page of one document (page_type 'summary'). It goes when the document goes.
-- * wiki_pages.support_score: share of the page's sentences its sources support (the answer checker's NLI model).
--   A page below the knowledge base's threshold is held back as a draft: not searchable, not in the chat's Wiki
--   view, until an admin publishes it or it is rebuilt with better support.
-- * wiki_lint_findings: new kinds 'unsupported' (a sentence its sources don't support) and 'held' (the page is
--   held back); 'signature' identifies a finding across runs, so an ignored finding isn't raised again;
--   who resolved it and when.

SET search_path = rag, public;

ALTER TABLE wiki_pages ADD COLUMN IF NOT EXISTS summary_of uuid REFERENCES documents (id) ON DELETE CASCADE;
ALTER TABLE wiki_pages ADD COLUMN IF NOT EXISTS support_score real;
CREATE UNIQUE INDEX IF NOT EXISTS wiki_pages_summary_of_key ON wiki_pages (summary_of) WHERE summary_of IS NOT NULL;

ALTER TABLE wiki_lint_findings DROP CONSTRAINT IF EXISTS wiki_lint_findings_kind_check;
ALTER TABLE wiki_lint_findings ADD CONSTRAINT wiki_lint_findings_kind_check CHECK (kind IN
  ('contradiction', 'stale_source', 'orphan', 'missing_citation', 'broken_link', 'unsupported', 'held'));
ALTER TABLE wiki_lint_findings ADD COLUMN IF NOT EXISTS signature text;
ALTER TABLE wiki_lint_findings ADD COLUMN IF NOT EXISTS resolved_by text;
ALTER TABLE wiki_lint_findings ADD COLUMN IF NOT EXISTS resolved_at timestamptz;
CREATE INDEX IF NOT EXISTS wiki_lint_findings_page_idx ON wiki_lint_findings (page_id, status);
