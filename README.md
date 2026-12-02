# Sutrava

**Ask your documents anything. Check every answer. Keep confidential files on your own hardware.**

Sutrava is a self-hosted knowledge and RAG platform for teams whose documents can't be sent just anywhere. The database enforces who can read what, confidential files stay on your hardware, and answers are checked claim by claim against their sources.

[![Introducing Sutrava, a 36-second video. Click to watch.](admin/css/sutrava-intro-readme.jpg)](admin/css/sutrava-intro.webm)

*Introducing Sutrava (36 s, no sound). Also on the console's Help → Overview page.*

### Why it exists

Most RAG systems bolt vector search onto a cloud LLM. That leaves four gaps:

- Permissions are checked in application code, so one bug can expose everything.
- Sensitive files get sent to third-party APIs.
- Spreadsheet math is left to the model to guess.
- Nothing checks whether the model made up its answer.

Sutrava closes each one:

- **The database says no, not the app.** PostgreSQL Row-Level Security keeps tenants apart and enforces access on each document (user, group, public). A user, or an AI tool acting for them, cannot read a passage, graph entity or spreadsheet row they aren't allowed to see.
- **Confidential stays local.** Public and internal documents use fast cloud models with zero data retention. Confidential and restricted documents are embedded, searched, answered and evaluated entirely on your hardware through Ollama. When a document is reclassified, database triggers immediately purge its cloud vectors and, unless the knowledge base opts in, its knowledge-graph mentions; wiki pages built from it turn confidential and are rebuilt locally.
- **Answers you can audit.** Every claim has a numbered citation. Numbers from spreadsheets come from checked, read-only SQL, not from the model doing arithmetic. A local NLI model scores each claim against the passages it cites and flags the ones it can't find support for.
- **It gets better every night.** A nightly evaluation run flags regressions. A contradiction linter finds documents that disagree with each other. Every 👎 becomes a test case that is replayed with that user's exact permissions.

**All in one Docker stack:** hybrid retrieval (cloud + local embeddings), a knowledge graph with auto-compiled wiki pages, SQL over spreadsheets, and an on-device ONNX verification engine.

### What runs

| Service | URL | What it is |
|---|---|---|
| Admin console | http://localhost:5510 | Knowledge bases, sources, chunking strategies with live preview, prompts (Langfuse), embedding models, uploads, jobs, cache, audit |
| PostgreSQL 17 + pgvector | `127.0.0.1:5500` | Source of truth: documents, chunks, vectors, permissions (row-level security), knowledge graph, wiki, job queue |
| Redis 8 | `127.0.0.1:5501` | Answer cache, config versions, job notifications |
| MinIO | http://localhost:5503 (console), `:5502` (S3 API) | Original files and parser output |
| **Chat page** | http://localhost:5530/chat | Ask questions in the browser: streaming answers, clickable sources, history, 👍/👎 |
| Query API | http://localhost:5530/docs | Ask questions: answers with citations, Gemini → OpenRouter → local, permissions enforced |
| Backups | (no port) | Nightly database dump and file copy into `backups/`; see [docs/RESTORE.md](docs/RESTORE.md) |
| Ingestion worker | (no port) | Parse (with OCR) → chunk → embed with Gemini + local `bge-m3` |
| Ollama | `127.0.0.1:5520` | Local models, pulled on first start: `bge-m3` (embeddings), `granite4.2:3b` (answers for confidential content, and the fallback) and `qwen3.5:4b` (its backup); all Apache 2.0 |
| Docling | (no port) | Reads PDFs with their layout (headings, tables with captions); models inside the pinned image, internal network with no internet access; MIT |
| Guard | (no port) | Local guardrails and reranking: prompt-injection scoring (ProtectAI DeBERTa), PII redaction (Presidio), cross-encoder reranker (bge-reranker-v2-m3); all ONNX/CPU |
| Langfuse (your existing stack) | http://localhost:3000 | Prompt management and tracing |

## Requirements

Everything runs in Docker. These figures were measured on a running installation with about 2,000 documents
(16 GB laptop, Windows 11, Docker Desktop with WSL 2).

| | Minimum | Recommended | Why |
|---|---|---|---|
| **Memory (RAM)** for Docker | 8 GB | 16 GB | The core stack uses about 5 GB at rest (guard models about 2.6 GB, Ollama with `bge-m3` about 1.5 GB, Docling about 2 GB idle and up to 6 GB (its limit) while it reads a large PDF, everything else under 1 GB). A local answer with `granite4.2:3b` adds about 2.5 GB while the model is loaded (kept for 30 minutes after use); its backup `qwen3.5:4b` about 3.5 GB, only if Granite fails. |
| **With Langfuse** (optional tracing) | 16 GB | 24–32 GB | Langfuse's own stack adds about 5.5 GB, most of it ClickHouse. |
| **CPU** | 4 cores | 8 or more cores | Local models and the guard run on the CPU. More cores mean faster local answers, embeddings and OCR. |
| **Disk** | 20 GB free | 40 GB or more | Images about 11 GB (the Docling image is 5 GB), local models about 8.5 GB (Ollama 6.3 GB, guard 2 GB), building the images needs a few GB of cache, plus your documents, database and nightly `backups/`. |
| **GPU** | Not needed | NVIDIA, 6 GB or more | Ollama runs on the CPU unless you switch on `docker-compose.gpu.yml` (two lines in `.env`, see `.env.example`; needs Docker Desktop with WSL 2, or the NVIDIA Container Toolkit on Linux). On a 6 GB RTX 4050 laptop GPU, Granite 4.2 reads a 3,000-token prompt in under 2 s instead of about 50 s, writes about 3 times faster, and bge-m3 embeds about 20 times faster. The same file puts the guard's reranker on the GPU (a 3 GB guard image instead of 0.7 GB): it then reads 50 candidate passages in about 2 s instead of 20 in about 9 s. Without the GPU (a laptop on battery), both fall back to the CPU. |
| **Network** | For the first start | Steady internet if you use cloud models | The first start downloads about 14 GB (images and models). Gemini and OpenRouter answers need internet. Confidential content is answered locally either way. |

**Software:** Docker Engine with Compose v2 on Linux, or Docker Desktop on Windows or macOS. On Windows, give
WSL 2 enough memory (for example `memory=12GB` in `%UserProfile%\.wslconfig`). Tested on x86-64.

**Ports** (all bound to `127.0.0.1`): 5500–5503 (PostgreSQL, Redis, MinIO), 5510 (admin console), 5520 (Ollama),
5530 (chat page and API), and 3000 if Langfuse runs on the same machine.

## Before you start

Go through this list once before the first start. The install script checks the items marked *(checked)* and
stops with a message if one is missing; the rest are up to you.

**Must do**

- [ ] **Install Docker** with Compose v2 *(checked)*: Docker Desktop on Windows or macOS, Docker Engine with the
  compose plugin on Linux.
- [ ] **Windows: Docker Desktop uses WSL 2**, and WSL 2 has enough memory: put `memory=12GB` (or more) under
  `[wsl2]` in `%UserProfile%\.wslconfig`, then run `wsl --shutdown` and restart Docker Desktop.
- [ ] **Linux: you can run `docker` without sudo** (your user is in the `docker` group), and `curl` is
  installed *(both checked)*.
- [ ] **Enough memory, disk and CPU**: at least 8 GB RAM for Docker (16 GB recommended), 20 GB free disk
  (40 GB recommended), 4 CPU cores. See [Requirements](#requirements).
- [ ] **Free ports** on this machine: 5500–5503, 5510, 5520 and 5530 (and 3000 for Langfuse). If one is taken,
  change it in `.env` (`POSTGRES_PORT`, `REDIS_PORT`, `MINIO_API_PORT`, `MINIO_CONSOLE_PORT`, `ADMIN_PORT`,
  `OLLAMA_PORT`, `API_PORT`).
- [ ] **Internet for the first start**: it downloads about 14 GB of images and models. Avoid a metered
  connection.
- [ ] **Get the code** and open a terminal in the repository folder. On Windows, keep the folder's line endings as
  checked out (the repository's `.gitattributes` handles this; don't convert files to CRLF).

**Decide before the first start** (these are hard to change afterwards)

The script makes `.env` for you. To set any of these first, make `.env` on its own (step 1 under
[Try it in five minutes](#try-it-in-five-minutes)), edit it, then run the install script; it keeps your `.env`.

- [ ] **Database and service passwords** (`*_PASSWORD`, `*_SECRET`): generated at random. They are written into
  the database and storage on the first start; changing them in `.env` later locks the services out. Keep `.env`
  safe and never commit it (it's in `.gitignore`).
- [ ] **Admin sign-in** (`ADMIN_USER`, `ADMIN_PASSWORD`): used only to create the first account on the first start.
  Afterwards, change accounts and passwords on the **Users** page.
- [ ] **Where backups go** (`BACKUP_DIR`, default `./backups`): a folder inside OneDrive or another synced folder
  also gets an off-site copy, including confidential documents. Choose a folder whose sharing you're comfortable
  with. Also set `BACKUP_TIME`, `BACKUP_KEEP` and your time zone `TZ` (default `America/New_York`).
- [ ] **Folder for folder sources** (`INBOX_DIR`, default `./data/inbox`): the folder the worker can read
  documents from, for example a OneDrive folder.

**Optional** (can be added any time later; then run `docker compose up -d`)

- [ ] **NVIDIA GPU**: an up-to-date NVIDIA driver, plus Docker Desktop with WSL 2 on Windows or the NVIDIA
  Container Toolkit on Linux. Then start with `-Gpu` / `--gpu`. Without it everything runs on the CPU, more
  slowly.
- [ ] **Cloud model keys** for faster, stronger answers on public and internal content: `GEMINI_API_KEY` and/or
  `OPENROUTER_API_KEY`. Without them everything runs locally. Confidential content is always answered locally.
- [ ] **Langfuse** for prompt management and tracing: a running Langfuse and its keys (`LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY`); see [the guide](docs/GUIDE-redis-minio-langfuse.md), section 3. Needs about 5.5 GB
  more memory.
- [ ] **OCR languages** (`OCR_LANGS`, default English and Hindi) for scanned documents.

## Install and start with one command

From the repository folder, on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

On Linux or macOS:

```bash
./install.sh
```

It checks Docker (on Windows it starts Docker Desktop if needed), makes `.env` with random passwords if there is
none (an existing `.env` is never overwritten, passwords are never printed), builds and starts every service,
waits until the console, the chat page and the local models are ready, and opens the console. Add `-Gpu`
(`--gpu`) to use an NVIDIA GPU; it writes `COMPOSE_FILE` into `.env`, so later `docker compose` commands use the
GPU too. `-NoBrowser` (`--no-browser`) skips opening the browser. Run it again any time to apply an update.
Then continue at step 3 below.

## Try it in five minutes

You need only Docker (see [Requirements](#requirements)). No cloud keys: without them everything runs locally.
The first start also downloads about 14 GB of images and models, which takes longer than five minutes on most
connections. Steps 1 and 2 are what the install script above does for you.

1. **Make your `.env`** with random passwords. From the repository folder (the same line works in bash and
   PowerShell):

   ```bash
   docker run --rm -v "${PWD}:/work" -w /work python:3.12-alpine python scripts/make_env.py
   ```

   It never overwrites an existing `.env` and never prints passwords. Your console password is `ADMIN_PASSWORD`
   in `.env`.

2. **Start everything:**

   ```bash
   docker compose up -d --build
   ```

   On the first start the worker downloads the local models (`bge-m3` for search, `granite4.2:3b` and its backup
   `qwen3.5:4b` for answers).
   Follow it with `docker compose logs -f worker` until it says the models are ready.

3. **Sign in** at http://localhost:5510 as `admin` with the password from `.env`.

4. **Add the sample knowledge base**: click **Add the sample knowledge base** on the dashboard (or on
   **Knowledge bases**). It holds made-up documents of a fictional bicycle maker at three privacy levels.
   Processing takes a minute or two.

5. **Ask questions** at http://localhost:5530/chat (same sign-in), in the *Sample: Fernhill Cycles handbook*
   knowledge base:
   - How many days of annual leave do I get?
   - What is the hotel limit per night?
   - What should I do if my laptop is stolen?
   - What is the salary range for band B2? *(confidential: answered by the local model only)*

   Every answer cites its sources; click one to see the passage.

**Optional:**
- **Cloud models** for faster, stronger answers on public and internal content: set `GEMINI_API_KEY` and/or
  `OPENROUTER_API_KEY` in `.env`, then run `docker compose up -d`. Confidential content stays local either way.
- **Langfuse** for prompt management and tracing: see the guide, section 3.
- **Your own documents:** create a knowledge base, then upload files or add a folder or website source.

On first start the console creates the admin account from `ADMIN_USER` / `ADMIN_PASSWORD` in `.env`; after that,
accounts are managed on the **Users** page.

## Offering it to other computers

Out of the box every port listens on `127.0.0.1`, so only the computer running Sutrava can open the console, the
chat page or the API. That is the safe default. To let other people on a network use the chat page and API, set these
in `.env` and run `docker compose up -d`:

| Setting | Default | Set it to |
|---|---|---|
| `API_BIND_ADDRESS` | `127.0.0.1` | `0.0.0.0` (every network) or one address of this computer: where the chat page and API listen |
| `PUBLIC_API_URL` | `http://localhost:5530` | the address people type, e.g. `https://rag.example.org`: used for the console's links and accepted by the MCP endpoint |
| `CONSOLE_BIND_ADDRESS` | `127.0.0.1` | leave it, unless admins must use the console from elsewhere (prefer a VPN) |
| `TRUSTED_PROXY` | `127.0.0.1` (trusts nobody) | your reverse proxy's address or range, so rate limits see each real client rather than the proxy |
| `COOKIE_SECURE` | `false` | `true` once the chat page is served over https |

Put HTTPS in front before publishing on any network you don't fully trust (Caddy, nginx or Traefik as a reverse proxy
to port 5530): sign-in passwords and answers otherwise travel unencrypted. PostgreSQL, Redis, MinIO, Ollama and the
API container are never published by these settings. The console's Help → Admin guide → Other computers says the same.

## Database migrations

`docker compose up` runs a one-shot `migrate` service first. It applies any new `db/init/*.sql` file to an existing database, once each and in order, and records it in `rag.schema_migrations`. The console, API, worker and backup start only if it succeeds. A failing file is rolled back and the services stay down; read why with `docker compose logs migrate`. New migration files must be plain SQL (no psql `\` commands).

## Tests

The worker tests run the pipeline themselves, so stop the live worker while they run:

```bash
docker compose stop worker
```

```bash
docker compose exec admin python -m pytest -q
```

```bash
docker compose start worker
```

The backup tests need database superuser access, so they run in the backup container:

```bash
docker compose exec backup python -m pytest -q tests/test_backup.py tests/test_migrate.py
```

The guard service has its own tests:

```bash
docker compose exec guard python -m pytest -q
```

```bash
Get-Content db/tests/smoke.sql -Raw | docker exec -i rag-postgres psql -U rag_admin -d rag -q
```

## Documentation

- [DESIGN.md](DESIGN.md): database design, security model and retrieval features
- [docs/GUIDE-redis-minio-langfuse.md](docs/GUIDE-redis-minio-langfuse.md): how and why each supporting service is used, plus setup

## Layout

```text
docker-compose.yml        all services
db/init/                  schema, functions, security, seed data (run on first start, in order)
db/tests/smoke.sql        database feature tests (rolled back)
admin/                    admin console (FastAPI + Jinja2 + htmx), query API and worker: one image
  app/main.py             the console app: sign-in, security checks, and the sections' pages in order
  app/console/            one file per console section (knowledge_bases.py, documents.py, users.py, ...)
  app/console/common.py   code two or more console sections share
  app/utility.py          code two or more modules anywhere in the app share (standard library only)
  app/chunkers.py         11 chunking methods, shared with the ingestion worker
  app/langfuse.py         Langfuse prompt management and tracing client
  tests/                  unit tests (chunkers) and integration tests (real services)
docs/                     guides
```

## Status

Built: database, admin console, Redis, MinIO, Langfuse prompt sync, automatic chunking, the ingestion
worker (parse with OCR, chunk, embed with Gemini primary and local `bge-m3` fallback), a search test page,
and the query API (question rewriting, permission-aware hybrid search, answers with citations from
Gemini → OpenRouter → local `granite4.2:3b`, confidential sources answered locally, streaming, feedback,
Langfuse traces).
Also built: chat page, document and folder ingestion APIs, backups, local user accounts, and a knowledge graph
with LLM wiki pages (turn on per knowledge base under **Knowledge graph and wiki**).
Also built: guardrails. Passages that look like prompt injection are quarantined, questions are scored, and contact details are redacted from Langfuse and the wiki (DESIGN.md section 7f).
Also built: evaluation sets (console → **Evaluations**). Questions with expected files, facts, refusals, privacy and guard checks; runs compared with the previous one (DESIGN.md section 7g).
Also built: a local cross-encoder reranker (bge-reranker-v2-m3, in the guard service). Measured with the evaluation sets in DESIGN.md section 7h.

## Accounts

People sign in with their own **username and password**:

- **Admins** use the console and the chat page; **members** use the chat page only.
- Create people on the console's **Users** page. They get a one-time password and choose their own at first sign-in.
- **Groups** (for example `group:governors`) decide which documents each person can see.
- Passwords are stored as Argon2id hashes. Five wrong passwords lock an account for 15 minutes.
- Admins can reset passwords, disable accounts and sign people out everywhere.

**API keys** are for programs (scripts, folder uploads, integrations), not people.

## Asking a question

Sign in at http://localhost:5530/chat. Programs can call the API with a key from the **API keys** page:

```bash
curl -s http://localhost:5530/v1/chat -H "Authorization: Bearer <your key>" -H "Content-Type: application/json" -d "{\"knowledge_base\": \"default\", \"question\": \"What is this about?\"}"
```

## Adding documents

- **Console:** on a knowledge base page, choose files, a whole folder, or `.zip` archives.
- **API:** create a key with the *add documents* permission, then upload files or a zipped folder:

  ```bash
  curl -s http://localhost:5530/v1/documents -H "Authorization: Bearer <your key>" -F knowledge_base=default -F files=@MyFolder.zip
  ```

  Then check progress with `GET /v1/documents?knowledge_base=default`.
- **Folder on this PC, kept in sync:** put folders in `data/inbox` (or set `INBOX_DIR` in `.env`, for example to a OneDrive folder, then run `docker compose up -d`). Then add a source of kind **filesystem** with `{"path": "<sub-folder>", "interval_minutes": 60}`, and click **Sync now** or choose sync mode *scheduled*.

## Licence

Sutrava is open source under the [Apache License 2.0](LICENSE). Third-party software and models keep their own
licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). To report a security problem, see
[SECURITY.md](SECURITY.md); to contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).
