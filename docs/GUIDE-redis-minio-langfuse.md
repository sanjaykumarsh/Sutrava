# Guide: Redis, MinIO and Langfuse in the RAG platform

**Rule of thumb:** PostgreSQL is the source of truth. MinIO holds the files. Redis makes things fast and can be emptied at any time. Langfuse records what the LLM saw and said, and owns the prompts.

| Service | Holds | If it's lost | Port |
|---|---|---|---|
| PostgreSQL | Everything structured: documents, chunks, vectors, permissions, jobs, audit | **Data loss.** Back it up. | 5500 |
| MinIO | Original files, parser output, cropped tables and images | **Data loss** for originals (you can't re-parse). Back it up. | 5502 (API), 5503 (web console) |
| Redis | Caches, counters, notifications | Nothing important. Everything rebuilds. | 5501 |
| Langfuse | Prompt versions, traces, scores, costs | Prompt history and traces. The platform keeps working from its local prompt copies. | 3000 (your existing stack) |

---

## 1. MinIO: object storage

### What it's for
- **Original files**, exactly as uploaded or synced. You need them to re-parse when you change parser or OCR settings.
- **Parser output** (JSON or Markdown), so re-chunking doesn't have to re-parse, which is expensive with OCR.
- **Assets**: cropped tables and images, used for multimodal retrieval and for highlighting citations.

### How it's used here
- Bucket `rag-documents`, created by the admin console when it starts.
- Key layout: `{tenant_id}/{knowledge_base_id}/{document_id}/v{version}/{filename}`
  - The tenant comes first, so per-tenant deletion, quotas and backups are simple prefix operations.
  - Every changed upload creates a new version. Old versions are kept, so you can download any version.
- PostgreSQL stores the pointer `s3://rag-documents/<key>` in `document_versions.storage_uri`, plus a SHA-256 hash, so identical re-uploads are skipped.
- Browsers never reach MinIO directly: downloads go through the console, which checks the tenant first.

### Try it
1. Upload a `.md` file on a knowledge base page in the console (http://localhost:5510).
2. Open the MinIO web console at http://localhost:5503 and sign in with `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` from `.env`.
3. Browse `rag-documents` → your tenant id → … → `v1/`.

### Important: MinIO's licence and image changes
In late 2025 MinIO stopped publishing free community Docker images (`minio/minio` is gone from Docker Hub). This stack uses **Chainguard's MinIO build** (the same image your Langfuse stack uses), **pinned by digest** so it can't change underneath you. Because the code uses the plain S3 API, you can swap in any S3-compatible store later:

| Option | When |
|---|---|
| **AWS S3 / Azure Blob / GCS** | Production in the cloud. Change `MINIO_ENDPOINT` and the keys. Azure and GCS need their S3-compatible endpoints or a small adapter. |
| **SeaweedFS, Garage, Ceph RGW** | Self-hosted alternatives with S3 APIs. |

### Production checklist
- **Use a dedicated access key** for the app instead of the root user. Create a policy that allows only `rag-documents/*`.
- **Turn on bucket versioning and object locking** if you need tamper-proof originals.
- **Set lifecycle rules**, for example "delete versions older than N days except the current one".
- **Use TLS** (`secure=True`) and server-side encryption.
- **Back up** with `mc mirror` or bucket replication.

---

## 2. Redis: speed and coordination

### What it's for here

| Key / channel | Purpose | Who uses it |
|---|---|---|
| `rag:cfgver:{kb_id}` | Config version counter. Bumped every time a knowledge base, source override or chunking strategy changes. | Console writes; query API reads |
| `rag:qc:{tenant}:{kb}:{hash}` | **Answer cache.** The hash covers the normalised question, the reader's permission keys **and** `cfgver`. | Query API |
| `rag:ratelimit:{tenant}:{user}` | Request counters for rate limiting | Query API |
| channel `rag:jobs` | Pub/sub "new jobs queued" message, so idle workers start immediately instead of waiting for their next poll | Console publishes; workers subscribe |

### Two design points worth understanding

1. **Invalidation by version, not by deleting keys.** When you change a chunking strategy, the console only increments `rag:cfgver:{kb}`. Old cached answers aren't deleted: their keys contain the old version number, so nothing looks them up any more, and the LRU policy evicts them. This is atomic and works across many API instances.
2. **Permissions are part of the cache key.** An answer built from HR-only documents must never be served to someone outside HR. The key includes a hash of the reader's resolved principal keys, so people with different access never share cache entries.

### Configuration in `docker-compose.yml`
- `requirepass`: password from `.env`.
- `maxmemory 512mb` with `maxmemory-policy allkeys-lru`: when full, Redis evicts the least recently used keys. That's right for a cache.
- `appendonly yes`: keeps counters across restarts. That's nice to have, but not required.

### Why the job queue stays in PostgreSQL
Jobs must never be lost, and they're created in the same transaction as the document rows they refer to. A PostgreSQL queue (`FOR UPDATE SKIP LOCKED`) gives you that for free. Redis is only the doorbell: if a notification is missed, workers still find the job on their next poll. If you outgrow this (thousands of jobs per second), move to Redis Streams, SQS or Temporal.

### Try it
- The console's **Cache** page shows memory, hit rate and all `rag:*` keys.
- Watch job notifications live:

```bash
docker exec -it rag-redis sh -c 'redis-cli -a "$REDIS_PASSWORD" --no-auth-warning SUBSCRIBE rag:jobs'
```

  Then upload a file or click **Re-chunk** in the console.

---

## 3. Langfuse: prompts and tracing

### What it's for
- **Prompt management (built now):** every prompt the platform uses (`answer`, `query_rewrite`, `chunk_context`, `entity_extract`, `wiki_compile`) lives in Langfuse with full version history, labels (`production`, `staging`), diffs and a playground.
- **Tracing (partly built):** the console already sends a `chunking-preview` trace for every preview. The query API and ingestion worker will send one trace per question or job, with nested spans for rewrite → retrieve → rerank → generate, each linked to the exact prompt version used.
- **Evaluation (later):** scores from user feedback and from offline eval runs attached to traces, so you can compare prompt versions.

### How the sync works

```text
           edit in console ─┐            ┌─ edit in Langfuse playground
                            ▼            ▼
                 Langfuse: rag/answer  v1 · v2 · v3 [production] · v4 [staging]
                            │
              "Pull production" (or saving with the production box ticked)
                            ▼
      PostgreSQL rag.prompt_templates: answer v3 (is_active, langfuse_version = 3)
                            │
                 query API reads the active row at request time
                            ▼
   messages.langfuse_prompt = 'rag/answer@3' · messages.trace_id = <Langfuse trace>
```

- **Langfuse is the system of record.** PostgreSQL keeps a copy of the production version, so the platform still answers if Langfuse is down, and every answer records exactly which version it used.
- **Naming:** global prompts are `rag/<name>`, and tenant overrides are `rag/tenants/<slug>/<name>`. Langfuse shows the slashes as folders. A tenant override wins over the global prompt for that tenant.
- **Staging vs production:** saving with "Label as production" unticked creates a `staging` version in Langfuse and leaves the platform unchanged. Test it in the Langfuse playground, promote it to production in Langfuse, then press **Pull production** in the console.

### One-time setup (needs you)
Creating API keys requires signing in to your Langfuse, so it's a step for you:

1. Open http://localhost:3000 and sign in.
2. Create or choose a project (for example "RAG platform").
3. Go to **Settings → API Keys → Create new API keys**.
4. Put the keys in `.env`:

   ```
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   ```

5. Restart the console:

   ```bash
   docker compose up -d admin
   ```

6. In the console, open **Prompts** and click **Import all local prompts into Langfuse as production**.
7. Run the remaining integration test:

   ```bash
   docker compose exec admin python -m pytest -q -k langfuse
   ```

### Networking
Your Langfuse runs in its own Compose project. The console reaches it through the host at `http://host.docker.internal:3000` (`LANGFUSE_HOST`). Links in the UI use `http://localhost:3000` (`LANGFUSE_PUBLIC_URL`). If you later move Langfuse into this Compose file or a shared Docker network, change `LANGFUSE_HOST` to `http://langfuse-web:3000`.

### What to trace (for the query API and worker, coming next)

| Trace | Spans inside it | Useful metadata |
|---|---|---|
| `rag-query` (one per question) | `query-rewrite` (LLM), `retrieve` (hybrid search with candidates and ranks), `rerank`, `generate` (LLM, linked to the prompt version) | tenant, knowledge base, user key (hashed), cfgver, chunk ids cited |
| `ingest-<job_type>` (one per job) | `parse`, `chunk` (strategy and fingerprint), `enrich` (LLM per chunk), `embed` (batch size and model) | document id, version, strategy id |
| `chunking-preview` (built) | — | strategies compared, stats |

**Privacy:** traces contain document text and questions. Your Langfuse is self-hosted, so the data stays on your machine. Hash user ids before sending them, and don't send content from `restricted` documents to traces if your policy forbids it.

---

## 4. Day-to-day commands

```bash
docker compose up -d --build
```

```bash
docker compose ps
```

```bash
docker compose logs -f admin
```

```bash
docker compose exec admin python -m pytest -q
```

```bash
docker compose down
```

`docker compose down -v` deletes **all** data (database, files, Redis) and re-runs the init scripts on the next start.
