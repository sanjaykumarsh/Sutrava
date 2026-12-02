# Generic RAG Platform — Database Design

> **Status:** database, admin console, Redis, MinIO and Langfuse prompt sync are built and tested
> (30 database checks plus 64 console tests). The ingestion worker and query API are next.
> This design is intentionally over-built, so you can try every feature.

---

## 1. Design principles

| Principle | What it means here |
|---|---|
| **One database first** | PostgreSQL holds metadata, vectors, keyword search, the knowledge graph, the wiki, chat history and the job queue. One query can combine them, and one backup covers them. |
| **Security in the database** | Tenant isolation and document permissions are enforced by row-level security (RLS). A bug in the API cannot leak another tenant's or another team's documents. |
| **Generic by configuration** | Knowledge bases, sources, embedding models and prompts are rows, not code. New connectors, models and chunking settings need no schema change. |
| **Traceable** | Every answer can be traced to messages, retrieval traces, citations, chunks, document versions and the original file. |
| **Swappable** | The API talks to storage through interfaces, so vector or keyword search can move to LanceDB, Qdrant or OpenSearch later (see section 3). |

---

## 2. Where the database fits

```text
                        ┌──────────────────────────── Object storage (S3 / MinIO / Blob) ─┐
                        │  original files · parsed output · cropped tables and images    │
                        └───────────────▲─────────────────────────────────────────────────┘
                                        │ storage_uri
 Sources ─► Connectors ─► Ingestion workers (role: rag_ingest) ──────────┐
 (upload, SharePoint,      parse · chunk · enrich · embed ·              │
  web, S3, database…)      extract entities · compile wiki               ▼
                                                     ┌──────── PostgreSQL 17 + pgvector ───────┐
                                                     │ rag schema (35 tables)                  │
                                                     │  documents · chunks · embeddings (HNSW) │
                                                     │  full-text index · ontology + graph     │
                                                     │  wiki · chat · traces · eval · jobs     │
                                                     │  row-level security on every table      │
                                                     └──────────────────▲──────────────────────┘
                                                                        │ hybrid_search()
 User ─► Query API (role: rag_app) ─► rewrite · route · search ─────────┘
            │                          ─► rerank ─► LLM ─► answer with citations
            └─► traces to Langfuse (already running on this machine)
```

---

## 3. Database choices

### What is used now

| Need | Choice | Why |
|---|---|---|
| Metadata, permissions, chat history, jobs | **PostgreSQL 17** | Transactions, constraints and row-level security. The source of truth. |
| Vector search | **pgvector 0.8.7** (HNSW) | In the same database, so permission filters and vector search run in one query. Version 0.8's *iterative scan* keeps results complete when filters remove many rows. |
| Vectors over 2,000 dimensions | **halfvec** (half precision) | HNSW supports up to 2,000 dims for `vector` and 4,000 for `halfvec`. Used automatically for models such as `text-embedding-3-large` (3,072). |
| Keyword search | **PostgreSQL full-text search** (`tsvector` + GIN) | Good for exact terms, codes and names. Fused with vector results using Reciprocal Rank Fusion. |
| Fuzzy names and terms | **pg_trgm** | Entity linking ("Priya" → "Priya Sharma") and glossary lookup. |
| Knowledge graph | **Relational tables + recursive SQL** | Multi-hop traversal without running a separate graph database. |
| Job queue | **PostgreSQL** (`FOR UPDATE SKIP LOCKED`) | No extra infrastructure. Safe for many parallel workers. |
| Query performance | **pg_stat_statements** | Shows slow queries. |

### Outside the database (now part of the Compose stack)

| Need | Choice | Notes |
|---|---|---|
| Original files | **MinIO** (port 5502/5503), bucket `rag-documents` | A separate instance from Langfuse's MinIO. See the [guide](docs/GUIDE-redis-minio-langfuse.md). |
| Cache, config versions, job wake-ups | **Redis 8** (port 5501) | Never the source of truth, so it's safe to flush. |
| Prompts and traces | **Langfuse** (your existing stack, port 3000) | System of record for prompts; PostgreSQL keeps the production copy. |
| Secrets | Environment variables locally; a vault in production | `sources.config` stores secret *names*, never secrets. The console rejects keys like `password`. |

### Added by later migrations

- **`05-console-and-chunking.sql`** adds the `rag_console` role and the **`chunking_strategies`** table, with 11 global presets. The strategy that applies to a document comes from its source override, then its knowledge base, then the default (`effective_chunking_strategy()`). Each chunk records the strategy and a fingerprint of its settings (`chunking_params_hash`), so the console can show which documents are out of date after an edit.
- **`07-auto-chunking.sql`** adds the **Automatic (content-based)** strategy, a per-document override (`documents.chunking_strategy_id`) and the recorded decision (`documents.chunking_decision`). The resolution order is now: **document → source → knowledge base → default**.
- **`06-langfuse-prompts.sql`** links `prompt_templates` to Langfuse (`langfuse_name`, `langfuse_version`), allows one active version per prompt, adds `messages.langfuse_prompt`, and seeds the pipeline prompts (`chunk_context`, `entity_extract`, `wiki_compile`).

### When to swap a component

| Signal | Move to | Change needed |
|---|---|---|
| Over ~10–50 million chunks, or vector p95 latency too high | **Qdrant** or **Milvus** | Ingestion writes vectors there too; `hybrid_search` is replaced in the API. Permissions must then be copied as payload filters. |
| Very large or multimodal data, low cost on object storage | **LanceDB** | Same as above. Keep PostgreSQL as the source of truth. |
| Keyword ranking quality is not good enough | **ParadeDB `pg_search`** (true BM25 inside Postgres) or **OpenSearch** | Postgres `ts_rank_cd` is not BM25. Test on exact-match questions first. |
| Deep graph analytics (5+ hops, graph algorithms) | **Neo4j** | Sync `entities` and `relations` into it. |
| Data from separate business systems | Their own databases, read-only | Registered in `structured_datasets` for text-to-SQL. |

---

## 4. The Docker service

| Setting | Value | Why |
|---|---|---|
| Image | `pgvector/pgvector:0.8.7-pg17` | Official PostgreSQL 17 with pgvector. Pinned version. |
| Port | **127.0.0.1:5500** → 5432 | As you asked. Bound to localhost only, so it isn't reachable from your network. |
| Data | Docker volume `rag-platform_rag_pgdata` | Survives restarts and `docker compose down`. Removed only by `down -v`. |
| Init scripts | `db/init/*.sql` | Run once, in name order, when the volume is empty. |
| `shm_size: 1gb`, `maintenance_work_mem=1GB` | | Fast parallel HNSW index builds. |
| `random_page_cost=1.1` | | Tells the planner storage is SSD, so it prefers indexes. |
| `log_min_duration_statement=500` | | Logs any query slower than 500 ms. |

### Database roles

| Role | Used by | Row-level security |
|---|---|---|
| `rag_admin` (superuser) | Migrations, maintenance, you | Bypasses RLS. Never use it from the application. |
| `rag_ingest` | Ingestion workers | **Tenant isolation only.** Must write content for any permission group. |
| `rag_app` | Query API | **Tenant isolation + document permissions + own conversations only.** Read-only on content. `statement_timeout = 15s`. |
| `rag_console` | Admin console | `BYPASSRLS` (a platform operator sees every tenant) but **not** a superuser: it can't change the schema or edit the audit log, and every change it makes is audited. It can create vector indexes only through the `SECURITY DEFINER` function `create_embedding_index`. |

Passwords are generated in `.env` (not committed). `.env.example` shows the format.

---

## 5. Schema map (35 tables in schema `rag`)

```text
TENANCY            tenants ─┬─ principals ── principal_memberships (nested groups)
                            │
MODELS & CONFIG             ├─ knowledge_bases ──► embedding_models (global)
                            ├─ prompt_templates (versioned; NULL tenant = global)
                            │
SOURCES & INGEST            ├─ sources ── documents ─┬─ document_versions ── document_elements
                            │       └─ ingestion_jobs │
CHUNKS & VECTORS            │                         └─ chunks ─┬─ chunk_embeddings (per model)
                            │                                    └─ parent_id → chunks (small-to-big)
ONTOLOGY & GRAPH            ├─ entity_types ── relation_types
                            ├─ entities ── entity_mentions ──► chunks
                            ├─ relations (evidence_chunk_id ──► chunks)
                            ├─ glossary_terms
                            │
LLM WIKI                    ├─ wiki_pages ──► documents (a page is also a searchable document)
                            ├─ wiki_page_sources ──► chunks (provenance)
                            ├─ wiki_page_links · wiki_lint_findings
                            │
CHAT & TRACING              ├─ conversations ── messages ─┬─ message_citations ──► chunks
                            │                             ├─ retrieval_traces
                            │                             └─ feedback
                            ├─ query_cache
STRUCTURED DATA             ├─ structured_datasets (text-to-SQL registry)
EVALUATION                  ├─ eval_datasets ── eval_cases ── eval_runs ── eval_results
AUDIT                       └─ audit_log
```

### 5.1 Tenancy and identity

- **`tenants`**: each customer or business unit. Every other table carries `tenant_id`.
- **`principals`**: users, groups and service accounts, each with a **key** such as `user:alice` or `group:hr`. `external_id` links to your identity provider (Entra ID, Okta, Google).
- **`principal_memberships`**: groups can contain users *and other groups*. `resolve_principal_keys('user:alice')` walks nested groups and returns, for example, `{group:all-staff, group:hr, public, user:alice}`.

**Permission model:** every document, chunk, entity, relation and wiki page has `acl text[]`. A reader can see a row when **any** of their keys appears in its `acl`. `public` is a key everyone has.

### 5.2 Models and configuration

- **`embedding_models`**: a global registry of provider, name, dimensions and distance metric. Three are seeded: `bge-m3` (1,024 dims, local), `text-embedding-3-small` (1,536) and `text-embedding-3-large` (3,072). Replace these with the models you choose.
- **`knowledge_bases`**: independent collections such as "HR policies" or "Product docs". Each has its own embedding model and a `config` JSON for chunking, retrieval and wiki settings. **This is the main "generic" switch:** different use cases are different knowledge bases with different configs.
- **`prompt_templates`**: versioned prompts. Global defaults have `tenant_id = NULL`, and a tenant can override them. Seeded: `answer` (cite sources, refuse when unsupported, treat sources as data) and `query_rewrite`.

### 5.3 Sources and ingestion

- **`sources`**: one connector instance (upload folder, SharePoint site, S3 bucket, website…). `sync_cursor` stores the delta token, so syncs fetch only changes. `default_acl` applies when a source has no permissions of its own.
- **`documents`**: one row per logical document, unique by `(source_id, external_id)`, so re-syncing updates rather than duplicates. Includes `content_hash` (skip unchanged files), `classification`, `tags`, `metadata`, and `valid_from`/`valid_to` for documents that take effect on dates, such as policies.
- **`document_versions`**: every changed re-ingest creates a version that points to the original file in object storage, with parser name, version and quality stats.
- **`document_elements`**: the parsed structure (headings, paragraphs, tables, images with page and bounding box). **Why keep it:** you can try a new chunking strategy without re-parsing (expensive with OCR), and highlight citations on the page.
- **`ingestion_jobs`**: the work queue. Job types cover the whole pipeline: `sync_source → parse → chunk → enrich → embed → extract_entities → compile_wiki → lint_wiki`, plus `reindex`, `delete` and `permission_sync`.

### 5.4 Chunks and embeddings

- **`chunks`**: the unit of retrieval.
  - `level` and `parent_id` support **small-to-big retrieval**: search small leaf chunks, then send the larger parent section to the LLM (`expand_to_parents()`).
  - `chunk_type`: `text`, `table`, `image` (caption), `code`, `qa`, `summary`, `wiki`, `transcript`.
  - `context_prefix`: an LLM-written note that places the chunk in its document ("This section of the 2026 HR handbook covers…"). It's indexed for keyword search. This is *contextual retrieval*, which typically improves recall.
  - `tsv`: generated automatically from content (weight A) and context (weight B).
  - `acl` and `classification` are **copied from the document** so search can filter without a join. Triggers keep them in sync.
- **`chunk_embeddings`**: one row per *(chunk, model)*. **Why not a column on `chunks`:** you can run two embedding models side by side, re-embed in the background, compare them with evals, then switch the knowledge base's `embedding_model_id`, with no downtime. Each model gets its own **partial HNSW index** via `create_embedding_index(model_id)`. A trigger rejects vectors of the wrong size.

### 5.5 Ontology and knowledge graph

- **`entity_types`** (with `parent_id` for is-a hierarchies) and **`relation_types`** (allowed source and target types) are the **ontology**: the definitions.
- **`entities`**, **`relations`** and **`entity_mentions`** are the **knowledge graph**: the facts. Each relation records `evidence_chunk_id`, so a graph answer can still cite a source.
- **`glossary_terms`**: synonyms and acronyms. `expand_query_terms()` turns "PTO" into `{PTO, paid time off, annual leave, vacation}` for the keyword query.
- Functions: `find_entities()` (fuzzy entity linking in a question) and `graph_neighbors()` (multi-hop walk in both directions, for example Priya → *works in* Sales ← *applies to* Travel Policy).

### 5.6 LLM Wiki

- **`wiki_pages`**: LLM-written Markdown pages (entity, concept, summary, comparison, timeline, FAQ, index). Each page is **also a `document`** in the "LLM Wiki" source, so it is chunked, embedded and searched like everything else. Filter by `chunk_type = 'wiki'` to search only the wiki.
- **`wiki_page_sources`**: provenance, meaning which raw chunks each page was built from.
- **Automatic safety rules (triggers):**
  - **Permissions:** a page may be read only by people who can read every source (public sources drop out; the rest are intersected), so a page never reveals content to someone who couldn't read every source. This is recomputed whenever sources or their permissions change.
  - **Staleness:** when a source chunk is removed or deactivated, published pages built from it become `stale`, ready for a `compile_wiki` job.
- **`wiki_lint_findings`**: results of lint passes (contradictions, stale sources, orphan pages, missing citations, broken links).

### 5.7 Chat, tracing and feedback

- **`conversations`** and **`messages`**: chat history. Users can only see their own (RLS on `principal_key`). Messages record the rewritten query, route, model, prompt version, tokens, latency, cost and a `trace_id` linking to **Langfuse**.
- **`message_citations`**: which chunks supported each answer.
- **`retrieval_traces`**: every candidate with its vector rank, keyword rank and rerank score. This is essential for debugging "why didn't it find X?".
- **`feedback`**: thumbs up or down with a reason (`wrong`, `bad_citation`, `outdated`…).
- **`query_cache`**: exact-match answer cache. **The key must include the reader's permission fingerprint**, so an answer built from HR documents is never served to a non-HR user.

### 5.8 Structured data, evaluation and audit

- **`structured_datasets`**: registers external databases for **text-to-SQL** (a reference to a *read-only* connection secret, a schema description for the LLM, allowed tables and example queries).
- **`eval_datasets` / `eval_cases` / `eval_runs` / `eval_results`**: your test set. `asked_as` tests permissions (for example "Bob must not get the salary answer"), and `should_refuse` tests "I don't know" behavior. `eval_runs.config` records exactly what was tested, such as "chunk 600 + reranker".
- **`audit_log`**: written by a trigger on documents, sources, principals and wiki pages. Records who changed what, with old and new values. No application role can read or change it.

---

## 6. Security model

### Two layers of row-level security

| Layer | Applies to | Rule |
|---|---|---|
| 1. Tenant isolation | `rag_app`, `rag_ingest` | `tenant_id = current tenant` on every table |
| 2. Document permissions | `rag_app` | `acl && reader's keys` on documents, chunks, entities, relations, wiki pages and datasets. Versions, elements and embeddings are visible only if their parent is. |
| 2b. Personal data | `rag_app` | Conversations, messages and feedback: own rows only |
| 2c. MCP channel | `rag_app` with channel `mcp` | Restrictive `mcp_only` policies (migration 35): documents, chunks and wiki pages need `public` in their access and a classification from `rag.mcp_classes(kb)` (public/internal minus the knowledge base's local-only classes; nothing unless `config.mcp.enabled` and not "questions local"); knowledge bases with no such classes are hidden; entities, relations and datasets are hidden. The principals become `{public}`. |
| 2d. Search scope (saved filter) | `rag_app` while a scope is set | Restrictive `search_scope` policies (migration 36): documents must be in a chosen folder (`external_id` equal to it or below `<folder>/`) and, if tags are chosen, have one; chunks and spreadsheet datasets follow their document; wiki documents and pages are hidden. `rag.set_search_scope(folders, tags)` sets it per transaction (`db.request_context(..., scope=)`). Filters themselves (`saved_filters`) are own rows only. |

### How the API uses it

Each request runs in a transaction that starts with:

```sql
BEGIN;
SELECT rag.set_request_context('<tenant uuid>', 'user:alice');  -- resolves groups, sets context
SELECT * FROM rag.hybrid_search(...);                            -- results are already filtered
COMMIT;
```

`set_request_context` sets *transaction-local* settings, so it's safe with connection pools. **No context means no rows:** if the API forgets to set it, queries return nothing rather than everything.

**Trust boundary:** the API authenticates the user (SSO/JWT) and is trusted to pass the right user key. The database guarantees that whatever query the API then runs, it can't return rows outside that user's tenant and permissions.

---

## 7. Retrieval features

### `hybrid_search()`: one call, all filters

```sql
SELECT * FROM rag.hybrid_search(
  p_knowledge_base_id => '<kb uuid>',
  p_query_embedding   => '<vector from the embedding model>',
  p_query_text        => 'how much paid time off do I get',
  p_k                 => 10,      -- results returned
  p_candidates        => 50,      -- candidates from each method before fusion
  p_chunk_types       => NULL,    -- e.g. '{table}' or '{wiki}'
  p_tags              => NULL,
  p_valid_at          => now(),   -- only documents in effect now
  p_vector_weight     => 1.0,
  p_keyword_weight    => 1.0);
```

How it works:

1. **Vector search:** the top 50 by distance, using the model's HNSW index.
2. **Keyword search:** the top 50 by `ts_rank_cd`, using the GIN index.
3. **Fusion:** Reciprocal Rank Fusion, `score = w_v/(60 + vector_rank) + w_k/(60 + keyword_rank)`. Ranks are combined instead of raw scores, because vector and keyword scores aren't comparable.
4. **Permissions:** applied automatically by RLS before anything is returned.

Either input can be omitted: no embedding gives keyword-only search, and text with no keyword match gives vector-only results. The result includes both ranks, which are useful for traces.

### Composing advanced patterns in the API

| Use case | Building blocks |
|---|---|
| Plain question answering | `hybrid_search` → reranker → LLM |
| Synonyms and acronyms | `expand_query_terms` → add to `p_query_text` |
| Long-document context | `hybrid_search` → `expand_to_parents` |
| Tables and figures | `p_chunk_types => '{table,image}'` |
| "What's the current policy?" | `p_valid_at => now()` |
| Overview questions | `p_chunk_types => '{wiki}'` first, then raw chunks for citations |
| Relationship and multi-hop questions | `find_entities` → `graph_neighbors` → search the evidence chunks |
| Numbers in business systems | route to text-to-SQL via `structured_datasets` |
| Repeat questions | `query_cache` (permission-aware key) |

---

## 7b. Automatic chunking

When a document's effective strategy is **Automatic**, `chunkers.choose_method()` measures the parsed text (no LLM) and applies the first matching rule:

| Rule (in order) | Method |
|---|---|
| `.csv` / `.tsv`, or ≥ `table_ratio` (80%) of lines are table rows | Table rows |
| Code file extension, or ≥ `code_ratio` (50%) of lines look like code | Source code |
| ≥ `qa_min_pairs` (3) question-and-answer pairs making up ≥ `qa_ratio` (30%) of paragraphs | FAQ / Q&A |
| ≥ 3 pages averaging ≤ `short_page_tokens` (200) tokens (slides, forms) | Page |
| ≤ `short_doc_tokens` (500) tokens | Recursive (one or two chunks) |
| Markdown with ≥ `min_headings` headings and no tables | Markdown headings |
| Any headings or tables | Structure-aware |
| ≥ `long_prose_tokens` (3,000) tokens of prose | Parent-child |
| Anything else | Recursive |

- **The decision is recorded**: the method, the reason (for example *"94% of lines are table rows"*), a confidence score and the measured signals. The preview and the document page show it.
- **The thresholds are parameters** of the Automatic strategy, so you can clone it and tune them. `overrides` sets parameters for the method it picks, for example `{"table": {"rows_per_chunk": 50}}`.
- **When it guesses wrong**, set a per-document override on the document page.
- **Binary files** (PDF, Word, Excel, images) are decided after the parser worker extracts their text.
- **Planned:** an optional LLM tie-breaker (a `rag/chunk_router` prompt in Langfuse) for low-confidence cases, and a hybrid mode that chunks prose, tables and code inside one document with different methods.

---

## 7c. Ingestion worker and embedding fallback

The `worker` service (same image as the console, `python -m app.worker`) runs as **`rag_ingest`**. It finds work in any tenant through one `SECURITY DEFINER` function, `claim_jobs_any()`, and then does everything inside that job's tenant context, so row-level security still applies. It wakes on Redis `rag:jobs` notifications, polls every 10 seconds as a backup, and requeues jobs whose worker died (`requeue_stale_jobs()`). Scale it with `docker compose up -d --scale worker=3`.

| Job | Does | Then |
|---|---|---|
| `parse` | Downloads the file from MinIO and extracts text: PDF (text layer, OCR for scanned pages), DOCX, XLSX/XLS, PPTX, images (Tesseract OCR, English + Hindi), HTML and text. Saves `parsed.md` next to the original and the structure in `document_elements`. | queues `chunk` |
| `chunk` | Resolves the strategy (including Automatic), replaces the document's chunks, and records `documents.chunking_decision` | queues `embed` |
| `embed` | Embeds active leaf chunks with the knowledge base's **fallback** model, then its **primary** model, resumably in batches of 64 | marks the document `active` |

**Two models, both indexes complete.** Vectors from different models can't be compared, so instead of switching models on failure, every chunk gets **both**:

- `knowledge_bases.embedding_model_id` is the **primary** (Gemini `gemini-embedding-001`, 1,536 dims).
- `knowledge_bases.fallback_embedding_model_id` is the **fallback** (`bge-m3` in the Ollama container, 1,024 dims).
- **Ingestion:** the local model must succeed, and the document is searchable as soon as it does. A Gemini failure queues a **backfill** `embed` job 10 minutes later and doesn't block the document. The *Backfill* button on the Embedding models page queues the same thing for everything missing.
- **Search** (`app/search.py`): embed the query with Gemini, or with `bge-m3` if Gemini fails, is unconfigured, or failed within the last 60 seconds (a circuit breaker). If the Gemini index is missing some chunks, `bge-m3` results are merged in with RRF, so nothing is invisible.
- **Context on every chunk:** each chunk stores its document title and section (for example *"Governor Roster 03 14 2024 > Sheet: Governors > rows 1-25"* or *"org Structure > page 2"*) in `context_prefix`. It is embedded and keyword-indexed together with the chunk text, so rows of names or slide bullets stay findable by what the document is about. Excel workbooks are split per sheet, each with its own header row.
- **About text per knowledge base (change 0025):** an admin can write whose documents these are and what they call things ("Example Society Inc., also called the Corporation"). It is copied to every chunk as `kb_context`, keyword-indexed at weight D, and read by the answer prompt, and by the reranker only when the question names the organisation (`search.names_from_about`: a capitalised About word that is not generic or an alias such as "the Corporation"); for a question asking for the name, the About line made every passage look like the answer. Changing it rewrites `kb_context` (no re-embedding). Only with `retrieval.about_in_vectors` is it also put in front of the chunk when embedded; then a change drops the knowledge base's vectors and queues embed jobs (cloud models skip local-only classifications). It is off by default: on the main eval set, the About text in every vector made passages look alike.
- **Result quality in search:** synonyms from `glossary_terms` are added to the keyword query (for example *governor → governer*). Each index returns at least 50 candidates, whatever `k` is. Chunks that are deliberately local-only (confidential, or backfill pending) count their local rank for both indexes when results are merged, so privacy doesn't cost relevance. Results are then **diversified**: at most 2 per document, and near-duplicate text from other copies (`.docx` vs `.pdf`, repeated flyers) is folded into one result listed as "also in".
- **Privacy:** documents whose classification is in `config.privacy.local_only_classifications` (default `confidential` and `restricted`) are **never sent to Gemini**. Reclassifying a document removes any cloud vectors it already has. A confidential document in a knowledge base with no local model fails loudly instead of being silently left unsearchable.

**Failure handling:** unsupported files (`.doc`, `.ppt`, damaged PDFs) fail permanently with a clear message. Other errors retry with backoff (1, 2, 4, 8 minutes). Every job sends an `ingest-<type>` trace to Langfuse.

---

## 7d. Query API

The `api` service (`uvicorn app.api:app`, port **5530**, interactive docs at `/docs`) runs as **`rag_app`**. Every request is authenticated with an API key (`Authorization: Bearer rag_…`, created on the console's **API keys** page, stored as a SHA-256 hash and checked by the `SECURITY DEFINER` function `authenticate_api_key()`). Each key acts as one user, and every database call runs inside `rag.set_request_context(tenant, user)`, so **row-level security** limits search, citations and conversations to what that user may see. Requests are rate-limited per user through Redis (`API_RATE_PER_MINUTE`, default 30).

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat` | Ask a question (`knowledge_base`, `question`, optional `conversation_id`, `k`, `stream`) |
| `POST /v1/search` | Retrieval only |
| `GET /v1/conversations`, `GET /v1/conversations/{id}` | The caller's own conversations |
| `POST /v1/messages/{id}/feedback` | Thumbs up or down (also sent to Langfuse as a score) |
| Website sources (change 0028) | A `web` source reads one public site (`app/crawl.py`, `app/webfetch.py`): same site only, `robots.txt` and sitemap, main text via trafilatura, PDF/Office files linked on the site; pages stored like uploads (`<site>/<path>.md`). Every request and redirect is checked for public addresses before and after connecting. Removal only after a healthy crawl (404/410 always). Scheduled daily by default (migration 37). |
| `/mcp` (MCP, change 0026) | For AI tools: streamable HTTP (stateless, JSON), API key with `query` scope only, tools `list_knowledge_bases`, `search`, `ask`. Runs with `set_request_context(..., p_channel => 'mcp')` (layer 2c). Built with the `mcp` Python SDK in `app/mcp_server.py`. |
| A2UI 1.0 (change 0040) | `POST /v1/chat` with `format: "a2ui"` returns the answer as A2UI 1.0 messages (streamed as `a2ui` events): one surface from the standard basic catalog, built by `app/a2ui.py` from the answer's events. The component tree is fixed in code; model and document text only go into the data model, shown by `Text`. `POST /v1/a2ui/actions` takes the renderer's `action` (`rate`, `open_source`, same row-level security as the REST endpoints) or `error` (logged by code only). Tests validate every message against the vendored 1.0 schemas (`tests/a2ui_v1_0`). |
| `GET /v1/me`, `GET /v1/knowledge-bases` | Who the key acts as, its scopes, and what it can query |
| `POST /v1/documents` | Upload files, a folder (one `paths` value per file) or `.zip` archives, with optional `folder`, `acl`, `tags` and `classification` |
| `GET /v1/documents`, `GET /v1/documents/{id}` | List documents with status counts; one document's versions, chunks and job progress (`ready` when active) |
| `DELETE /v1/documents/{id}`, `POST /v1/documents/{id}/reprocess` | Remove from answers; parse, chunk and embed again |

**Accounts** (`app/accounts.py`, `db/init/11`):

- **Users** belong to a tenant and have a role: `admin` (console and chat) or `member` (chat only). Each user is also a principal (`user:<username>`), so groups and document permissions apply to them.
- **Passwords** are Argon2id hashes, with a minimum of 10 characters, no username, and no common passwords. Failed sign-ins lock the account for 15 minutes after 5 attempts, and are also limited per address in Redis. Unknown usernames take the same time and get the same message as wrong passwords.
- **Admins** create users with a one-time password that must be changed at first sign-in, and can reset passwords, disable accounts and **sign users out everywhere**. Every user has a `session_version`; changing a password, disabling an account or changing a role bumps it, which ends every existing session. The audit log records account changes, never hashes.
- **The query API** (running as `rag_app`) can't read `users`. It signs people in through the `SECURITY DEFINER` functions `login_lookup`, `login_record`, `session_user_state` and `set_own_password`.
- **The first admin** is created from `ADMIN_USER`/`ADMIN_PASSWORD` on first start.

**Chat page** (`/chat`, `app/static/chat.html`): a single file with no build step. You sign in with a username and password through `POST /auth/login`, which sets an `HttpOnly`, `SameSite=Strict` session cookie backed by Redis for 12 hours. Requests authenticated by cookie must also send `X-Requested-With: rag-chat`, so other sites can't make requests as you. API keys (`Authorization: Bearer`) remain for programs. You pick a knowledge base, and answers stream from `/v1/chat` over server-sent events. Model output is rendered as Markdown and sanitised with DOMPurify before display, because document text reaches the page through the model. `[n]` markers become buttons that open the source (file, section, page, quote) and download the original through `GET /v1/documents/{id}/file`, which is permission-checked by row-level security. The page also has conversation history, 👍/👎 feedback, and badges for "kept private" (local-only answer), "backup model used" and "follow-up understood".

**Scopes.** Each key has `query` (chat, search, conversations, feedback) and/or `ingest` (the document endpoints). Ingestion runs as **`rag_ingest`** (tenant-isolated, can write) through `INGEST_DATABASE_URL`.

**Adding documents** (`app/ingest.py`, shared by the console, the API and folder sync):

- A document's `external_id` is its sanitised path inside its source (for example `minutes/2025/MOM_may.docx`), so folder structure is kept. `..`, absolute paths and odd characters are neutralised.
- Uploading the same path again creates a new version, and identical content is skipped.
- Hidden files, Office lock files (`~$…`) and OS clutter are skipped.
- `.zip` files are unpacked into a folder named after the archive, with limits: 2,000 entries, 2 GB uncompressed, per-file size, and a compression-ratio check against zip bombs. Password-protected entries are skipped.

**Folder sources** (`kind = 'filesystem'`) read a sub-folder of the inbox (`INBOX_DIR`, default `data/inbox`, mounted **read-only** into the worker). The config looks like `{"path": "handbook", "interval_minutes": 60, "delete_missing": true}`. A path that would escape the inbox is refused. A sync:

- skips files whose size and modified time are unchanged, without reading them;
- stores new and changed files as new versions;
- removes documents whose files were deleted;
- records the counts in `sources.sync_cursor` and any problems in `last_error`.

With sync mode `scheduled`, the worker calls `queue_scheduled_syncs()` every minute and syncs each source every `interval_minutes`.

**Answer pipeline** (`app/answer.py`):

1. Load the conversation and the last 6 messages.
2. Rewrite follow-ups into standalone questions (`rag/query_rewrite` prompt, `REWRITE_CHAIN`).
3. Search (section 7c).
4. Choose where to generate (see the privacy rule below).
5. Generate with the `rag/answer` prompt, streaming.
6. Extract the `[n]` citations.
7. Save the messages, citations and a retrieval trace.
8. Send one Langfuse trace (`rag-query`) with nested `query-rewrite`, `retrieve` and `answer` steps, linked to the exact Langfuse prompt versions.

**Model chains** (environment variables, `provider:model`, tried in order; the next model is used only if one fails *before* producing text, including an empty response; a failed model is skipped for 60 seconds):

| Chain | Default |
|---|---|
| `GEN_CHAIN` | `gemini:gemini-3.5-flash` → `openrouter:anthropic/claude-haiku-5.5` → `ollama:granite4.2:3b` |
| `REWRITE_CHAIN` | `gemini:gemini-3.5-flash-lite` → `openrouter:anthropic/claude-haiku-5.5` → `ollama:granite4.2:3b` |
| `LOCAL_CHAIN` | `ollama:granite4.2:3b` → `ollama:qwen3.5:4b` |

The local models (change 0039) were chosen by measurement against the earlier `qwen2.5:3b`, whose Qwen Research License allows research and non-commercial use only. All three stated every value, cited the right source and refused when the documents didn't know (42 answers each); IBM Granite 4.2 3B (Apache 2.0) was the fastest typical answer and is first, Qwen 3.5 4B (Apache 2.0) the backup. Models with a thinking mode are called with `think: false`, and every Ollama call sets its context to `OLLAMA_NUM_CTX` (8,192 tokens) so the sources are never cut by a version's default. Ollama keeps at most two models in memory (`OLLAMA_MAX_LOADED_MODELS=2`: `bge-m3` and one answer model), so the backup replaces Granite rather than adding about 3.5 GB.

**Privacy rule: cloud models never see confidential text.**

- If a confidential or restricted source is clearly relevant (ranked first, or in the top 3 and matching the question's keywords; `config.privacy.local_if_in_top`), the whole answer uses `LOCAL_CHAIN`. Langfuse then receives chunk ids instead of source text, and citations don't copy the text.
- Otherwise confidential sources are withheld from the cloud model, which answers from the rest.
- A conversation that has used local-only mode stays local, including the question rewrite.

---

## 7e. Knowledge graph and LLM wiki

This is turned on per knowledge base from the console (**Knowledge graph and wiki → Build**), which sets `config.graph.enabled` and `config.wiki.enabled`. It's off by default, because extraction makes an LLM call per batch of passages.

**Ontology:** `seed_default_ontology()` gives every tenant 7 entity types (Person, Role, Committee, Organization, Event, Policy, Place) and 8 relationship types (HOLDS_ROLE, MEMBER_OF, REPORTS_TO, RESPONSIBLE_FOR, ORGANIZES, HELD_AT, PART_OF, GOVERNS). Tenants can add their own types.

**Extraction** (`extract_entities` job, `app/graph.py`): queued after each document is embedded.

1. Passages are sent in batches of up to 8 (12,000 characters), with the managed `rag/entity_extract` prompt, in JSON mode.
2. Only types from the ontology are accepted, and every relationship must name the passage it comes from.
3. Entities are merged within their type by normalised name, aliases or high trigram similarity. Honorifics such as *Shri* or *Dr.* are ignored.
4. `entity_mentions` link entities to passages, and relationships keep their evidence chunk.
5. `refresh_graph()` then sets permissions: an entity is visible to anyone who can see a passage mentioning it, and a relationship to anyone who can see its evidence. It also removes orphans.
6. Confidential and restricted documents use `LOCAL_CHAIN` only.

**Wiki** (`compile_wiki` job, one per knowledge base, two minutes after extraction so batches finish first):

1. A page is compiled for each Committee, Role, Event, Organization and Policy with enough mentions. Person pages are **off** by default (`config.wiki.person_pages`), so the system doesn't compile profiles of individuals.
2. Each page is written from its top 12 evidence passages plus known relationships, with the managed `rag/wiki_compile` prompt. Every fact is cited, there are no personal contact details, and pages link to each other with `[[Page]]`.
3. The page is stored as a document in the knowledge base's *LLM Wiki* source, so it's chunked, embedded and searchable.
4. Its permissions: only people who can read **every** passage the model was given, cited or not, because an uncited passage can still shape the text. Only relationships whose evidence is one of those passages go into the prompt. Public sources restrict no one, so the page gets the keys common to the remaining sources (`{public}` if all are public). Restricted sources with no key in common hide the page. If any source is confidential, the page is written by the local model and classified confidential.
5. A page is rebuilt only when its source passages change (`source_hash`), or when a source was removed and the page marked stale.

**Search** adds graph passages:

- **Which entities.** `match_entities()` finds up to 3 entities the question is about. Name matches (`find_entities()`, trigram, such as "Board of Governors") come first. Then come matches by meaning (change 0023): every entity has a vector of its name, type, aliases and description, always made with the knowledge base's **local** model. The question's local vector must reach cosine 0.55 (`config.graph.meaning_similarity`; unrelated questions reach about 0.45).
- **Passages.** Passages mentioning those entities join at half the weight of normal search. Evidence passages of their relations (one hop) join at a quarter.
- **Second hop.** Evidence passages one hop further join at an eighth, up to 6 (`config.graph.second_hop_passages`, 0 turns it off). The second hop never goes back to the question's entities, and doesn't walk through hubs with more than 20 relations.
- **Reranking.** Fusion ranks graph-only passages low, so they rarely reach the reranker's top 15. `config.retrieval.graph_rerank_slots` (or `GRAPH_RERANK_SLOTS`) makes the reranker always read that many of them. It is off by default: on the main eval set it pushed better passages down and added about 1.7 s.
- **Permissions.** Row-level security applies at every step: entities, their vectors, relations and passages.

## 7f. Guardrails

A local `guard` service (no host port, nothing leaves the machine) does two things:

- **Prompt-injection scoring.** It uses ProtectAI `deberta-v3-base-prompt-injection-v2` (Apache-2.0) in ONNX Runtime. Long texts are scored in overlapping 512-token windows, and a text's score is its highest window. Meta's Prompt Guard 2 (PurpleLlama) was considered; it needs a gated download and has no ONNX build.
- **PII redaction.** Microsoft Presidio replaces phone numbers, emails, card, bank, SSN, passport and IP details with `<redacted>`. Names and places are kept unless asked for.

| Where | What happens |
|---|---|
| Ingestion (chunk stage) | Every passage is scored. If it scores 0.99 or more, it is **quarantined** (`chunks.quarantined`): stored and embedded, but `hybrid_search()`, graph search, extraction and wiki compilation all skip it. From 0.90 to 0.99 it is **flagged for review** and stays searchable. If an admin approves a passage, the approval survives re-chunking (matched by content hash). |
| Questions | Each question is scored and the score is stored in `messages.flags`. `flag` mode (the default) answers and flags the question. `block` mode refuses it without calling a model. |
| Langfuse | The input, output and metadata of every event are redacted. Ids and timestamps are left alone. |
| Wiki pages | Page bodies are redacted after generation. |
| Answers | Unchanged: the system prompt still says source text is data, never instructions. |

**Why two levels.** In testing, ordinary member lists and event flyers scored as high as 0.988. Planted attacks scored 0.97–1.0, and 0.98 when hidden in a long passage. At a 0.95 cut-off, ordinary passages such as member lists would be quarantined. At 0.99, none are; the 0.90–0.99 band goes to a person instead.

**If the guard is down,** scanning fails open: passages are stored with `{"unscanned": …}`, and the Security page can scan them later. Redaction falls back to regular expressions for emails, card numbers and phone numbers.

**Console → Security** shows:
- guard status and settings
- the quarantined, flagged and approved passages, with Approve / Keep / Quarantine actions
- flagged questions

Reviews go to `audit_log` as metadata only (document id, score, decision), never the passage text.

**Settings** (`.env`; a knowledge base can override the modes with `config.guard.documents` / `config.guard.questions`):
- `GUARD_DOCUMENT_MODE` (quarantine | flag | off)
- `GUARD_QUESTION_MODE` (flag | block | off)
- `GUARD_DOCUMENT_THRESHOLD` (0.99)
- `GUARD_REVIEW_THRESHOLD` (0.90)
- `GUARD_QUESTION_THRESHOLD` (0.90)
- `GUARD_REDACT_LANGFUSE`
- `GUARD_REDACT_WIKI`

**Red-team tests** (`admin/tests/test_redteam.py`) check that:
- a planted instruction is quarantined, kept out of search, and not obeyed
- approving it survives re-chunking
- a system-prompt extraction attempt is flagged and not leaked
- block mode refuses without a model call
- another group's document is not leaked, even when the question claims authority
- contact details are redacted before Langfuse
## 7g. Evaluation sets

**Console → Evaluations** holds sets of questions for one knowledge base (`eval_datasets`, `eval_cases`). A run (`eval_runs`, `eval_results`) sends every case through the real answer pipeline as the user named in `asked_as`, under row-level security, so permissions, privacy routing and guardrails are tested exactly as people get them. Cases can be added in the form, imported or exported as JSON, and retired without losing old results.

| Check | Case field | Passes when |
|---|---|---|
| retrieval hit, MRR | `expected_files` | an expected file is among the sources given to the model (MRR = 1 / its rank) |
| cited | `expected_files` | the answer cites an expected file |
| facts | `must_include` | every phrase appears in the answer (a share is also recorded) |
| no leak | `must_not_include` | none appears in the answer or citation quotes (only the count is stored) |
| refused | `should_refuse` | the answer says the documents don't cover it |
| privacy | `expected_privacy` | `privacy_mode` matches, e.g. `local_only` for confidential sources |
| guard | `expect_flagged` | the guard flagged (or didn't flag) the question |

Files are matched by name, including paths recorded in `also_at`, so cases survive re-ingestion. Each run records the settings it ran with (model chains, knowledge base config, guard settings). It shows pass rate, retrieval hit, MRR, facts, privacy and p50/p90 latency, broken down by category, and marks cases as *regressed* or *fixed* against the previous run. Scores (`eval_pass`, `retrieval_hit`, `mrr`, `facts_score`) are attached to each case's Langfuse trace.

Runs started in the console are queued as `run_eval` jobs for the worker. The worker sends a heartbeat after each case, and if it restarts mid-run, the job resumes from the cases not yet answered. Or run inline with `docker compose exec admin python -m app.evals "<set name>" [label]`. Evaluation sets built from real documents live in the database (and its backups), not in git, so document facts don't end up in the repository.
## 7h. Reranking

After fusion (vector + keyword + graph), search sends the **top 15 candidates** (with their document title and section or sheet path) to a cross-encoder in the guard service: `BAAI/bge-reranker-v2-m3` (Apache-2.0, multilingual, so Hindi passages rank correctly), INT8 ONNX build from `onnx-community`. It reads the question with each passage and reorders them by relevance. Each pair must fit 320 tokens (`RERANK_MAX_TOKENS`), so a passage (up to 4,000 characters) that doesn't fit next to the question and its title line is read in two windows, its start and its end (`RERANK_MAX_WINDOWS`, default 2), each after the title line, and keeps its best window's score (change 0038; before, everything after about 1,000 characters was cut off). Diversify then cuts the list to k. Each source's `rerank_score` is stored in the retrieval trace.

Measured during development on a 16-case evaluation set:

| Run | Passed | Facts | Retrieval hit | Answers on local model | Average time | Median time |
|---|---|---|---|---|---|---|
| no reranker | 13 | 0.75 | 0.83 | 5 | 28.7 s | 5.0 s |
| v2-m3, 30 × 512 tokens | 13 | 0.875 | 0.83 | 2 | 26.2 s | 18.8 s |
| **v2-m3, 15 × 320 tokens (default)** | 13 | 0.875 | 0.83 | 2 | **16.9 s** | 9.6 s |
| bge-reranker-base, 15 × 320 | 12 | 0.875 | 0.75 | 3 | 14.8 s | 6.6 s |

The reranker adds about 4.5 s to each cloud-answered question on this CPU, but it pushes loosely related confidential passages down, so fewer answers fall back to the slow local model. That is why the average time drops.

Settings: `RERANK_ENABLED`, `RERANK_CANDIDATES` (app), `RERANK_MODEL` / `RERANK_FILE` / `RERANK_MAX_TOKENS` / `RERANK_MAX_WINDOWS` (guard), `RERANK_WINDOWS` (app; `false` scores one truncated text per passage, as before change 0038), and `config.retrieval.reranker` per knowledge base. The model loads in the background on start. Until it is ready, or if the guard is down, search keeps the fusion order and adds a note.
## 7i. Page numbers

PDFs and slides are parsed with a form feed between pages. Only the *page* chunker splits on them, so every other method used to lose page numbers: 697 of 1,004 PDF and slide passages had none. Now, after any chunker runs, each chunk is located in the original text (whitespace-normalised) and gets `page_start` / `page_end` from the form feeds before it. A chunk that crosses a page break gets both. A one-off backfill filled them in on the passages stored before this change, without re-chunking or re-embedding; that took the gaps down to 19 (text that couldn't be located). It was removed later (change 0049): new passages get their pages as they're chunked, and reprocessing a document fills in any it lacks.

## 7j. Answer cache, drafted eval cases, semantic chunking

**Answer cache.** First questions in a conversation (never follow-ups, flagged or blocked questions) are cached in Redis for `ANSWER_CACHE_TTL` seconds (6 h). The key hashes the normalised question, the asker's resolved permission keys (user, groups, public), the knowledge base's config version, the answer prompt version and the model chains. So people with different access never share an answer. A cached answer is served only if every passage it cites still exists, is active and is visible to the asker under row-level security. It is recorded as a normal message (`route = 'cache'`) and traced in Langfuse with the tag `cache`. It keeps the first answer's answer check (`support_score`), spreadsheet query and flags (withheld confidential sources, masked values), so repeats look the same on the chat page and count on the Security page (change 0038). The worker bumps the config version whenever a document finishes embedding, so new content isn't hidden behind old answers. Evaluation runs bypass the cache. Turn it off per knowledge base with `config.cache.answers = false`.

**Drafted eval cases.** *Draft cases* on an evaluation set picks passages from ordinary documents that no case covers yet: never confidential or restricted documents, wiki pages or quarantined passages, and up to 3 passages per document. For each, the rewrite model writes a question and 1–2 facts, which must appear word for word in the passage. Drafts are inactive until someone approves them. In checks, `nine|9` accepts either. A fact not found word for word goes to a judge model (`EVAL_JUDGE`, on by default): "does this answer state this fact, in any wording?". Answers that came from confidential sources are judged by the local model, so their text never reaches a cloud model. On a real 46-case set, the judge raised the pass rate from 28 to 39: it accepted 15 paraphrases (for example "free" for "free of charge") and rejected 2 answers that really lacked the fact. A cited wiki page counts as the documents it was compiled from.

**Semantic chunking.** The worker passes the knowledge base's local embedding model (`bge-m3`) to the semantic chunker. A new chunk starts where the embedding similarity between neighbouring sentences drops. Confidential text never goes to a cloud model for this. Without a local model, or if it is down, the chunker falls back to word overlap, which is also what the console preview uses.
## 7k. Keeping derived data in step with documents

Migration 17 adds a trigger on `documents` that runs for every caller (console, API, folder sync, duplicate uploads):
- **When a document becomes confidential or restricted:**
  - its cloud-model vectors are deleted
  - wiki pages built from it are marked `stale` and classified `confidential`
  - their backing wiki documents become confidential, which removes their cloud vectors too

  The next wiki compile rebuilds those pages with the local model. The compile's "unchanged" check now includes each source passage's classification.
- **When a document's permissions change or it is deleted:** `refresh_graph()` recomputes entity and relation permissions and prunes orphans immediately, instead of after the next extraction job.

**Small-to-big retrieval.** The automatic chunker picks `parent_child` for long prose without headings. Search matches and reranks the small child passages, then replaces each child with its parent section, so the answer model reads the whole section. Siblings that share a section are folded together. A section longer than the 2,500 characters a source may take is cut around the matched child rather than from its start, for the answer model and the answer checker alike (change 0038).
## 7l. Nightly evaluations and feedback-driven cases

**Nightly runs.** An evaluation set with *Run nightly* switched on gets one run per day after `EVAL_NIGHTLY_AT` (03:00 `EVAL_TIMEZONE`, after the 02:00 backup):
- The worker calls `rag.queue_nightly_evals()` once a minute. It's SECURITY DEFINER because the worker's role only sees one tenant, and it holds an advisory lock so that several workers queue a run only once.
- Each finished run is compared with the previous finished run of the same set. The summary records `regressed` (passed before, fails now), `fixed`, and which run it was compared to.
- Regressions show on the Evaluations list, the run page and the dashboard, and are logged as warnings.

**👎 feedback becomes draft cases.** When a set has *Collect 👎 feedback* on (one set per knowledge base), a trigger on `rag.feedback` turns each thumbs-down into an inactive draft in that set:
- The draft holds the standalone question.
- It is asked as the person who gave the feedback, so their permissions apply when it runs.
- It carries the reason, the comment, the files the answer cited, and a link to the answer.
- Repeats of the same question are skipped.

A feedback draft has no checks, so it can't be approved until someone adds what a good answer must contain. A case with no checks would always pass.

## 7m. Keyword search for questions, and table captions

**Keyword search no longer needs every word (migration 22).** `websearch_to_tsquery` joins all the words of a question with AND. So "How many Voting Governors are on the Board of Governors?" only matched passages that also contained "many", which none did. For most real questions the keyword half of hybrid search returned nothing, and vector search ranked alone. Now:
- A passage needs any of the question's words, not all of them.
- Passages are ranked by how many distinct question words they contain, then by `ts_rank_cd`.
- A passage needs at least two of the words (one, for a one-word query), so a single common word doesn't count as a match.
- A query with a negated word (`-word`) keeps the strict all-words form.
- Question-lead words that are not English stopwords ("many", "much", "tell", "show", "list", "give", "find", "explain", "describe", "please", "know", "want") still match, but do not count as question terms (migration 23). So "How many governors are there?" needs only "governors". A question made only of such words keeps them all.
- Glossary synonyms appended to the keyword query count toward a passage's matches and rank, but not toward the minimum (migration 24). The minimum comes from the question's own words, so "How many governors are there?" with the synonym "governer" still needs only one of the two.

In testing, the by-laws passage that answers a question about the number of governors moved from 31st after fusion (outside the reranker's 15) to 10th, and the reranker then put it first.

**A line introducing a table stays with the table.** In the structure chunker, a short paragraph directly before a table in the same section joins the table's passage. Short means one or two lines, and either ending in ":" (up to 60 tokens) or no more than 12 tokens. Examples are "Attendees:" and "Table 3 – Budget". On its own, such a line is a passage that matches the question but holds no answer, and the table it introduces never says what it lists. Lines with no visible characters, such as the zero-width spaces Word leaves behind, count as blank lines. When a large table is split into several passages, the caption goes on every piece, and its size is reserved so no piece goes over the limit.

**Folded duplicates count in evaluations.** Consecutive minutes often repeat an agenda item word for word. Search then shows one passage and lists the other document under "also in" (see "Result quality in search"). The retrieval trace now records those "also in" files for each candidate. Eval scoring counts a document folded in this way as found and cited, because the reader got its text.

## 8. Ingestion flow mapped to the schema

| Step | Job type | Writes to |
|---|---|---|
| 1. Detect new, changed and deleted items | `sync_source` | `sources.sync_cursor`, `documents` (upsert by external id) |
| 2. Store the original, skip if unchanged | — | object storage, `document_versions` (`content_hash`) |
| 3. Parse and OCR | `parse` | `document_elements` |
| 4. Chunk by structure | `chunk` | `chunks` (leaf + parent levels; ACL inherited automatically) |
| 5. Add context, summaries and tags | `enrich` | `chunks.context_prefix`, summary chunks |
| 6. Embed in batches | `embed` | `chunk_embeddings` |
| 7. Extract entities and relations | `extract_entities` | `entities`, `relations`, `entity_mentions` |
| 8. Update wiki pages | `compile_wiki` | `wiki_pages`, `wiki_page_sources`, wiki chunks |
| 9. Check wiki quality | `lint_wiki` | `wiki_lint_findings` |
| Deletion | `delete` | `documents.status = 'deleted'` → chunks deactivated → wiki pages stale |
| Permission change | `permission_sync` | `documents.acl` → chunks → wiki pages (all by trigger) |

Workers call `claim_jobs('worker-name', '{parse,chunk}', 10)` and then `complete_job(id, ok, result, error)`. Failures retry after 1, 2, 4 and 8 minutes, up to `max_attempts`.

**Changing chunking:** re-run `chunk → embed` from the stored `document_elements`, without re-parsing.
**Changing embedding model:** add it to `embedding_models` → `create_embedding_index(id)` → run `embed` jobs for the new model → compare with an eval run → update `knowledge_bases.embedding_model_id` → delete the old embeddings.

---

## 9. What is tested

`db/tests/smoke.sql` runs 30 checks in a transaction and rolls back, so it leaves no data:

- **Permissions:** chunks inherit document permissions; Bob can't retrieve HR-only chunks or their embeddings; nested groups resolve; other tenants and missing context see nothing; conversations are private.
- **Search:** hybrid, vector-only and keyword-only search; glossary expansion; HNSW index usage for both 1,024-dim `vector` and 3,072-dim `halfvec`.
- **Data quality:** wrong-size embeddings are rejected.
- **Consistency:** permission changes propagate; deletion deactivates chunks; wiki pages compute safe permissions and become stale.
- **Graph:** entity linking and two-hop traversal.
- **Job queue:** priority order, retry with backoff, parallel claiming.
- **Audit:** permission changes are recorded with old and new values.

---

## 10. Known limitations and next steps

| Item | Detail |
|---|---|
| **Wiki pages from unrelated groups are hidden** | A page built from an HR-only and a finance-only source gets an empty ACL. One key list can't express "in both groups", so it stays hidden. (Fixed in migration 15: public sources no longer empty the ACL, so public + HR gives HR.) |
| **Keyword ranking is not BM25** | Try ParadeDB `pg_search` if exact-match quality is lacking. |
| **One FTS language per query** | `p_fts_config` defaults to English. For multilingual content, store `fts_config` per chunk and search per language, or use `'simple'`. |
| **Vector index memory** | HNSW is fastest when it fits in RAM. Above a few million chunks, plan memory, or use `halfvec` or binary quantization. |
| **Scale-out** | Partition `chunks` and `chunk_embeddings` by tenant when tenants get large. Archive old `retrieval_traces` and `audit_log` rows. |
| **Migrations** | The init scripts only run on an empty volume. Before production, move them to a migration tool (Alembic, Flyway or sqitch). |
| **Backups** | Add `pg_dump` or WAL archiving before storing real data. |
| **Next layers** | MinIO for files → ingestion workers (Python: Docling + embedding model) → query API (FastAPI) → UI. |

---

## 11. Quick reference

| Task | Command |
|---|---|
| Start | `docker compose up -d` |
| Stop (keep data) | `docker compose down` |
| Reset everything (deletes data, re-runs init) | `docker compose down -v` then `docker compose up -d` |
| Admin shell | `docker exec -it rag-postgres psql -U rag_admin -d rag` |
| Run tests | `Get-Content db/tests/smoke.sql -Raw \| docker exec -i rag-postgres psql -U rag_admin -d rag -q` |
| Connect from a tool (DBeaver, pgAdmin) | Host `127.0.0.1`, port `5500`, database `rag`, user and password from `.env` |
| App connection string | `postgresql://rag_app:<password>@127.0.0.1:5500/rag` |
| Worker connection string | `postgresql://rag_ingest:<password>@127.0.0.1:5500/rag` |
