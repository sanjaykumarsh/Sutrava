-- 31: a monthly cloud-model budget per tenant (change 0018, OWASP LLM10 unbounded consumption)
-- Applied automatically by the migrate service.
--
-- tenants.settings->>'monthly_cloud_budget_usd' (set by a platform admin on the Tenants page) caps the estimated
-- cost of cloud answers this calendar month. Once reached, the tenant's answers use local models only, until the
-- month ends or the budget is raised. The estimate is the Usage page's: answer tokens x rag.model_prices
-- (Ollama costs nothing; a cloud model without a price counts as 0, and the Usage page says "price not set").
--
-- The query API runs as rag_app and sees only the asker's own messages, so the total comes from this
-- SECURITY DEFINER function, which returns two numbers for the caller's own tenant and nothing else.

SET search_path = rag, public;

CREATE OR REPLACE FUNCTION tenant_cloud_budget(p_tenant uuid)
RETURNS TABLE (budget_usd numeric, spent_usd numeric)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = rag, public AS $$
  SELECT nullif(t.settings ->> 'monthly_cloud_budget_usd', '')::numeric,
         coalesce((SELECT sum(coalesce(m.tokens_in, 0) / 1e6 * p.input_per_million
                              + coalesce(m.tokens_out, 0) / 1e6 * p.output_per_million)
                   FROM rag.messages m JOIN rag.model_prices p ON p.model = m.model
                   WHERE m.tenant_id = t.id AND m.role = 'assistant' AND m.model NOT LIKE 'ollama:%'
                     AND m.created_at >= date_trunc('month', now())), 0)
  FROM rag.tenants t
  WHERE t.id = p_tenant
    AND (rag.current_tenant() IS NULL OR rag.current_tenant() = p_tenant)   -- the caller's own tenant only
$$;
REVOKE EXECUTE ON FUNCTION tenant_cloud_budget(uuid) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION tenant_cloud_budget(uuid) TO rag_app, rag_console, rag_tenant_admin;
