-- 15: wiki page permissions treat 'public' as everyone
-- Apply to an existing database once with:
--   Get-Content db/init/15-wiki-acl.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -v ON_ERROR_STOP=1
--
-- A wiki page may be read by whoever can read EVERY source passage it was built from. A passage's acl
-- is a list of keys, any one of which grants access. The old version intersected the literal key lists,
-- so a page built from a public passage and an HR-only passage got {} (nobody, not even HR).
-- Now public passages restrict no one and drop out; the page gets the keys common to the remaining
-- passages ({public} if all are public). Restricted passages with no key in common still give {}:
-- one key list can't express "in both groups", so hiding the page is the safe answer.

SET search_path = rag, public;

CREATE OR REPLACE FUNCTION refresh_wiki_page_acl(p_page_id uuid) RETURNS text[] LANGUAGE plpgsql AS $$
DECLARE v_acl text[];
BEGIN
  WITH src AS (
    SELECT DISTINCT s.chunk_id, c.acl FROM rag.wiki_page_sources s JOIN rag.chunks c ON c.id = s.chunk_id
    WHERE s.page_id = p_page_id
  ), restricted AS (
    SELECT chunk_id, acl FROM src WHERE NOT ('public' = ANY (acl))
  )
  SELECT CASE
           WHEN NOT EXISTS (SELECT 1 FROM src) THEN '{}'::text[]
           WHEN NOT EXISTS (SELECT 1 FROM restricted) THEN ARRAY['public']
           ELSE (SELECT coalesce(array_agg(k ORDER BY k), '{}') FROM (
                   SELECT k FROM restricted CROSS JOIN LATERAL unnest(acl) AS k
                   GROUP BY k HAVING count(DISTINCT chunk_id) = (SELECT count(*) FROM restricted)) x)
         END INTO v_acl;
  UPDATE rag.wiki_pages SET acl = v_acl WHERE id = p_page_id AND acl IS DISTINCT FROM v_acl;
  UPDATE rag.documents SET acl = v_acl
  WHERE id = (SELECT document_id FROM rag.wiki_pages WHERE id = p_page_id) AND acl IS DISTINCT FROM v_acl;
  RETURN v_acl;
END $$;

-- Recompute existing pages with the new rule
SELECT count(*) AS pages_rechecked FROM (SELECT refresh_wiki_page_acl(id) FROM wiki_pages) x;
