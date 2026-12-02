# Ingest API guide

How a program adds documents to a knowledge base, checks that they were processed, and updates or
removes them. Every endpoint here is also in the interactive docs, where you can try it with your own key:

- **Swagger UI:** <http://localhost:5530/docs> (also linked from the admin console sidebar: *Tenant administration → API docs*)
- **OpenAPI schema:** <http://localhost:5530/openapi.json> (feed it to a client generator)

The API listens on `127.0.0.1:5530` (`API_PORT` in `.env`), behind an Apache APISIX gateway that limits each address to 20 requests a second (bursts of 40) and 10 sign-in attempts a minute, answering **429** above that. Uploads up to 110 MB pass the gateway; the API allows 100 MB per file. All examples below use made-up data.

| What | Endpoint |
|---|---|
| Upload files, a folder or a .zip | `POST /v1/documents` |
| List documents and their status | `GET /v1/documents?knowledge_base=…` |
| One document: versions, passages, jobs | `GET /v1/documents/{doc_id}` |
| Process a document again | `POST /v1/documents/{doc_id}/reprocess` |
| Delete a document | `DELETE /v1/documents/{doc_id}` |

## 1. Authentication

Every request carries an API key:

```
Authorization: Bearer rag_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Keys start with `rag_`. Only a hash is stored, so a key is shown once, when it is created.

### Create a key with the `ingest` scope

1. Open the admin console, **Tenant administration → API keys → Create a key**. A tenant admin creates keys for their own tenant; a platform admin first picks the tenant with the switcher at the top right. The key works only inside that tenant.
2. Give it a name (for example `HR document sync`) and the user it acts as. For a program use a
   service principal such as `service:hr-sync`.
3. Tick **add & delete documents** (the `ingest` scope). Tick **ask questions** (`query`) as well if the
   same program also searches or chats.
4. Copy the key. Store it in your program's secret store, never in source code.

A key without the `ingest` scope gets **403** from every endpoint in this guide. Revoke a key on the same
page; requests using it get **401** at once.

Check what a key can do:

```bash
curl -s http://localhost:5530/v1/me -H "Authorization: Bearer $RAG_KEY"
```

```json
{"tenant_id": "…", "user": "service:hr-sync", "access": ["service:hr-sync", "public"],
 "scopes": ["ingest", "query"], "display_name": null, "signed_in_with": "api_key"}
```

## 2. Upload

`POST /v1/documents` takes `multipart/form-data`:

| Field | Required | Meaning |
|---|---|---|
| `files` | yes | One or more files. Repeat the field for several. A `.zip` is unpacked, keeping its folders. |
| `knowledge_base` | yes | Knowledge base slug (e.g. `handbook`) or id. |
| `paths` | no | One relative path per file, in the same order (e.g. `minutes/2026/march.docx`). Keeps a folder structure when you upload loose files. Send one per file, or none. |
| `folder` | no | Folder to put everything under, e.g. `policies/2026`. |
| `acl` | no | Comma-separated principal keys allowed to read the documents, e.g. `group:staff,user:dana`. Blank: a new document gets the upload source's default; a new version keeps the existing permissions. |
| `classification` | no | `public`, `internal`, `confidential` or `restricted`. Blank: `internal` for a new document, unchanged for a new version. |
| `tags` | no | Comma-separated tags. |
| `unzip` | no | `true` (default) unpacks `.zip` files; `false` stores the archive as one file. |

### curl

One file:

```bash
curl -s http://localhost:5530/v1/documents \
  -H "Authorization: Bearer $RAG_KEY" \
  -F knowledge_base=handbook \
  -F folder=policies/2026 \
  -F acl=group:staff \
  -F classification=internal \
  -F tags=policy,hr \
  -F files=@leave-policy.pdf
```

Several files, keeping their folders:

```bash
curl -s http://localhost:5530/v1/documents \
  -H "Authorization: Bearer $RAG_KEY" \
  -F knowledge_base=handbook \
  -F files=@minutes/2026/march.docx -F paths=minutes/2026/march.docx \
  -F files=@minutes/2026/april.docx -F paths=minutes/2026/april.docx
```

A whole folder as a zip:

```bash
curl -s http://localhost:5530/v1/documents \
  -H "Authorization: Bearer $RAG_KEY" \
  -F knowledge_base=handbook -F files=@Policies.zip
```

### Python

```python
import os
import requests

API = "http://localhost:5530"
HEADERS = {"Authorization": f"Bearer {os.environ['RAG_KEY']}"}

with open("leave-policy.pdf", "rb") as f:
    response = requests.post(f"{API}/v1/documents", headers=HEADERS,
                             data={"knowledge_base": "handbook", "folder": "policies/2026",
                                   "acl": "group:staff", "classification": "internal", "tags": "policy,hr"},
                             files=[("files", ("leave-policy.pdf", f, "application/pdf"))])
response.raise_for_status()
upload = response.json()
print(upload["summary"])                      # {'stored': 1}
```

For several files, pass several `("files", …)` tuples, and add `"paths": [...]` to `data` (one per file).

### The response

```json
{
  "knowledge_base": "handbook",
  "summary": {"stored": 2, "skipped": 1},
  "results": [
    {"path": "policies/2026/leave-policy.pdf", "status": "stored",
     "message": "version 1, parse queued", "document_id": "6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10", "version": 1},
    {"path": "policies/2026/travel-policy.docx", "status": "stored",
     "message": "version 1, parse queued", "document_id": "0b9e7c3d-52aa-4f0e-8d61-7a2c4e5f9b31", "version": 1},
    {"path": "policies/2026/scan.tiff", "status": "skipped", "message": "larger than 100 MB"}
  ]
}
```

Each file gets its own result, so one bad file doesn't fail the others:

| `status` | Meaning |
|---|---|
| `stored` | New document, or a new version of the document at that path. Processing is queued. |
| `unchanged` | Same content as the current version at that path. Nothing to do. |
| `duplicate` | The same content already exists in this knowledge base under another path. It is not added again; the extra path is recorded on the existing document (`document_id`). If you asked for a stricter classification, the existing document gets it. |
| `skipped` | Not ingested: empty, too large, an ignored file (e.g. Office lock files `~$…`), a password-protected or suspicious zip entry. `message` says why. |
| `failed` | An error while storing it. `message` says why. |

## 3. Wait for processing

Upload only stores the file. A background worker then parses, chunks and embeds it. Poll the document
until `ready` is true:

```bash
curl -s http://localhost:5530/v1/documents/6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10 -H "Authorization: Bearer $RAG_KEY"
```

```json
{
  "id": "6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10", "path": "policies/2026/leave-policy.pdf",
  "title": "Leave policy", "status": "active", "classification": "internal",
  "acl": ["group:staff"], "tags": ["policy", "hr"], "knowledge_base": "handbook",
  "versions": [{"version_no": 1, "parser": "pdf", "page_count": 6, "parse_error": null, "…": "…"}],
  "chunks": 14,
  "jobs": [{"job_type": "embed", "status": "succeeded", "attempts": 1, "error": null, "…": "…"},
           {"job_type": "parse", "status": "succeeded", "attempts": 1, "error": null, "…": "…"}],
  "chunking": {"strategy_name": "Default", "method": "structure", "reason": "headings found", "chunks": 14},
  "ready": true
}
```

Document `status` moves `pending` → `processing` → `active` (ready, used in answers), or `failed`.
When it fails, `versions[0].parse_error` or `jobs[].error` says why (for example an unsupported format).

```python
import time

def wait_until_ready(doc_id: str, timeout: float = 600) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = requests.get(f"{API}/v1/documents/{doc_id}", headers=HEADERS).json()
        if doc["ready"]:
            return doc
        if doc["status"] == "failed":
            raise RuntimeError(doc["versions"][0]["parse_error"] or doc["jobs"][0]["error"])
        time.sleep(5)          # stay well under the per-minute rate limit
    raise TimeoutError(doc_id)

for result in upload["results"]:
    if result["status"] == "stored":
        wait_until_ready(result["document_id"])
```

### List documents

```bash
curl -s "http://localhost:5530/v1/documents?knowledge_base=handbook&path_prefix=policies/&status=failed" \
  -H "Authorization: Bearer $RAG_KEY"
```

`counts` gives the whole knowledge base by status (a quick progress check after a large upload);
`documents` is one page ordered by path. Filter with `status` and `path_prefix`; page with `limit`
(1–1000, default 100) and `offset`.

## 4. Permissions and classification

- **`acl`** decides who can find a document in search and answers. Values are principal keys: `public`
  (everyone in the tenant), `group:<name>` or `user:<name>`. Row-level security in the database applies
  them to every query, so a user never sees passages from a document they can't read.
- **`classification`** decides where the content may go. `confidential` and `restricted` documents are only
  embedded and answered with models running on this machine, never cloud models. Raising a document's
  classification removes its cloud-model vectors and expires cached answers.
- The API key itself runs as its user inside its tenant. A key can only upload into, list and delete from
  knowledge bases of its own tenant.

## 5. Update, re-ingest, delete

**Update a document:** upload the new file to the same path (same `folder` and file name, or the same
`paths` value). It becomes a new version; the old version's passages are replaced once processing finishes.

**Re-ingest without changing the file** (for example after changing the knowledge base's chunking strategy):

```bash
curl -s -X POST http://localhost:5530/v1/documents/6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10/reprocess \
  -H "Authorization: Bearer $RAG_KEY"
# {"status": "queued"}
```

**Delete:**

```bash
curl -s -X DELETE http://localhost:5530/v1/documents/6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10 \
  -H "Authorization: Bearer $RAG_KEY"
# {"status": "deleted"}     (or "already deleted" when repeated)
```

The document stops appearing in search and answers at once, and cached answers that cited it expire.
A document on **legal hold** (set by an administrator under *Operations → Data retention*) can't be
deleted: the API answers **409**. To bring a deleted document back, upload it again.

## 6. Limits

| Limit | Value |
|---|---|
| Requests | `API_RATE_PER_MINUTE` per user per minute (30 by default), shared with query calls. Over it: **429**. |
| File size | `MAX_UPLOAD_MB` per file and per zip entry (100 MB by default). |
| Zip archives | At most 2,000 files and 2 GB uncompressed. Password-protected entries and entries with a suspicious compression ratio are skipped. |
| Formats | PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx/.xls), CSV/TSV, HTML, text and Markdown, JSON/YAML/XML, and images (OCR). Older formats (.doc, .ppt, .rtf, OpenDocument) are refused with a message: save them as .docx/.pptx/.xlsx or PDF first. |

With `unzip=false`, a file over the size limit is refused with **413**. Otherwise oversized files show up
as `skipped` in the results.

## 7. Errors

Errors are JSON with a `detail` message:

```json
{"detail": "This API key can't add or remove documents (it lacks the 'ingest' scope)"}
```

| Status | When |
|---|---|
| 401 | No key, or the key is invalid, expired or revoked. |
| 403 | The key lacks the `ingest` scope. |
| 404 | Unknown knowledge base, or no such document in the key's tenant. |
| 409 | Deleting a document on legal hold; re-processing a deleted document; a knowledge base without an upload source. |
| 413 | A file is larger than the upload limit (`unzip=false`). |
| 422 | A missing field, an unknown `classification`, or a `paths` count that doesn't match `files`. |
| 429 | Rate limit reached. Wait a minute and retry. |
| 503 | Ingestion isn't configured on this server (`INGEST_DATABASE_URL`). |
