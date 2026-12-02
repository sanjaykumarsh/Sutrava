-- 21: conversations created by evaluation runs are marked, so they stay out of people's chat history
-- Applied automatically by the migrate service. Runs mark their own conversations from now on
-- (evals._ask); this marks the ones made before, which all used the eval principal or are linked to a
-- result through their trace.

UPDATE rag.conversations c SET metadata = c.metadata || '{"eval": true}'
WHERE NOT coalesce((c.metadata ->> 'eval')::boolean, false)
  AND (c.principal_key LIKE 'user:eval-%'
       OR EXISTS (SELECT 1 FROM rag.messages m JOIN rag.eval_results r ON r.trace_id = m.trace_id
                  WHERE m.conversation_id = c.id));