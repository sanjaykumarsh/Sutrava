-- 00: roles, schema and extensions
-- Runs once, as the admin superuser, when the data volume is empty.

\getenv app_pw RAG_APP_PASSWORD
\getenv ingest_pw RAG_INGEST_PASSWORD

-- Query API: subject to tenant isolation AND per-document permission checks
CREATE ROLE rag_app LOGIN PASSWORD :'app_pw';
-- Ingestion workers: subject to tenant isolation only (they write content of any ACL)
CREATE ROLE rag_ingest LOGIN PASSWORD :'ingest_pw';

ALTER ROLE rag_app SET statement_timeout = '15s';
ALTER ROLE rag_ingest SET statement_timeout = '10min';

CREATE EXTENSION IF NOT EXISTS vector;              -- pgvector: vector/halfvec types, HNSW
CREATE EXTENSION IF NOT EXISTS pg_trgm;             -- fuzzy matching for entity linking and glossary
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;  -- query performance stats

CREATE SCHEMA rag;
GRANT USAGE ON SCHEMA rag TO rag_app, rag_ingest;

ALTER DATABASE :"DBNAME" SET search_path = rag, public;
