"""OpenAPI documentation for the query and ingest API (change 0013).

Everything here only describes the API: tags, the API-key security scheme, error responses and
response models with examples. The endpoints in api.py keep returning plain dicts, so these models
document the shape without filtering or validating what is sent. All examples are made up.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DESCRIPTION = """
Ask questions about your knowledge bases, and add, check and remove their documents.

## Authentication

Send an API key on every request:

    Authorization: Bearer rag_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

Create keys in the admin console under **Tenant administration → API keys** (a tenant admin for their own tenant, or a platform admin for the tenant selected in the console). A key acts as one user
(for example `service:hr-sync`), so searches and answers only use documents that user may see.
Each key has one or both **scopes**:

| Scope | Allows |
|---|---|
| `query` | Search, chat, conversations, wiki, cited-document downloads, feedback |
| `ingest` | Upload, list, inspect, re-ingest and delete documents (the **Ingest** endpoints) |

Click **Authorize** above and paste a key to try the endpoints from this page.

## Limits

Requests go through an API gateway (Apache APISIX) that allows 20 requests a second from one address (short
bursts of 40 more) and 10 sign-in attempts a minute; over either it answers **429**.
Each user (API key principal or signed-in person) may also make a limited number of requests per minute;
over the limit the API answers **429**. Uploads are limited per file (see `POST /v1/documents`).

A platform admin can give each tenant a **monthly cloud budget**. Once the estimated cost of cloud answers reaches
it, answers are still given, but by local models only: the `model` event names a local (`ollama:`) model, and the
message in `GET /v1/conversations/{id}` carries `budget` with the reason.

## Privacy

Confidential and restricted documents are only ever processed by local models. A knowledge base can be set to
send only public content, or nothing at all, to cloud models (then the question itself stays local too).
OpenRouter is asked to route only to providers that don't store or train on prompts. Answer text is Markdown;
render it with images and links to other sites disabled, as the chat page does, because a document could try to
make an answer carry data to another site.

## Saved filters

Each user can save named filters per knowledge base (`/v1/filters`): folders and/or tags. A document matches when
it is in any of the folders (subfolders included) and, if the filter has tags, has any of them. Send `filter` (a
filter's name or id) on `POST /v1/chat` or `POST /v1/search` to search only those documents, or send `folders` and
`tags` directly. The answer's `search_scope` says which filter was used. A filter only narrows: it never shows a
document the user couldn't already read. Wiki pages are left out while a filter is on. Filters are private to
their owner; `GET /v1/knowledge-bases/{kb}/folders` lists the folders and tags to choose from.

## AI tools (MCP)

AI tools such as Claude Code, Cursor and Claude Desktop can use the knowledge bases through the Model Context
Protocol at **`/mcp`** (streamable HTTP, on this PC only), signing in with the same API key and its **`query`**
scope. The chat page's sign-in cookie isn't accepted there. It offers three read-only tools:

| Tool | Does |
|---|---|
| `list_knowledge_bases` | The knowledge bases open to MCP, with document counts |
| `search` | The passages that best match a query (`k` at most 10) |
| `ask` | An answer with citations (not streamed) |

The AI tool's own model, usually a cloud model, reads what these tools return. So MCP sees only documents shared
with everyone (`public` access) whose classification the knowledge base lets cloud models read: never
confidential or restricted, and nothing from a knowledge base that keeps everything on this machine. The key's
groups are ignored. An admin turns MCP on per knowledge base. MCP isn't an OpenAPI endpoint, so it isn't listed
below; the help pages show how to connect each tool.

## Answers as A2UI (screens)

Apps that draw agent screens with [A2UI](https://a2ui.org) **1.0** can ask for an answer as A2UI messages: send
`format: "a2ui"` on `POST /v1/chat`. Streamed (`stream: true`), each message arrives as one server-sent
`a2ui` event (a request that fails before the answer starts, such as an unknown knowledge base, still ends with
one `error` event); otherwise the reply is `{conversation_id, message_id, messages}`. The answer is one surface:
`createSurface`, then `updateDataModel` as the text grows, then `updateComponents` with the sources and
the Helpful / Not helpful buttons. It uses only the standard **basic catalog**
(`https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json`), so stock A2UI renderers draw it as it is.
To continue the conversation, read `/answer/conversation_id` from the surface's data model. Send what the
renderer reports back (`action` or `error`) to `POST /v1/a2ui/actions`. All answer and document text is in
the data model and shown by `Text` components (simple Markdown without HTML, images or links).

## Errors

Errors are JSON: `{"detail": "<what went wrong>"}`. Request validation errors (**422**) list each
problem field in `detail`.
"""

TAGS = [
    {"name": "Ingest", "description": "Add, inspect, re-process and delete documents. Needs a key with the "
                                      "**`ingest`** scope. Uploads are processed in the background "
                                      "(parse → chunk → embed); poll `GET /v1/documents/{doc_id}` until `ready` is true."},
    {"name": "Query", "description": "Search and ask questions. Needs the **`query`** scope."},
    {"name": "Conversations", "description": "Past conversations and answer feedback. Needs the **`query`** scope."},
    {"name": "Citations", "description": "Open the documents an answer cited. Needs the **`query`** scope; "
                                         "row-level security decides what each user may open."},
    {"name": "Wiki", "description": "Wiki pages compiled from the documents. Needs the **`query`** scope."},
    {"name": "Saved filters", "description": "Your own named filters (folders and tags) per knowledge base, and the "
                                             "folders and tags to choose from. Needs the **`query`** scope."},
    {"name": "Account", "description": "Who the key acts as, and the knowledge bases it can see."},
    {"name": "Chat sign-in", "description": "Username and password sign-in for the chat page (session cookie). "
                                            "Programs use API keys instead."},
    {"name": "A2UI", "description": "Answers drawn as A2UI 1.0 screens: what their buttons send back. "
                                   "Needs the **`query`** scope."},
    {"name": "System", "description": "Health check, no authentication."},
]

FILTER_FIELD = "One of your saved filters (name or id) in this knowledge base: search only its documents"
FOLDERS_FIELD = "Search only documents in these folders (subfolders included); not together with `filter`"
TAGS_FIELD = "Search only documents with any of these tags; not together with `filter`"

FORMAT_FIELD = ("`json` (default) or `a2ui`: the answer as A2UI 1.0 messages for an app that draws agent screens "
                "(streamed as `a2ui` events, or returned as `messages`)")
A2UI_ACTIONS = ("Takes one A2UI 1.0 renderer-to-agent message. `action` with name `rate` (context `message_id`, "
                "`rating` 1 or -1) saves feedback like `POST /v1/messages/{id}/feedback` and returns an "
                "`updateDataModel` thanking the user; `open_source` (context `document_id`, `chunk_id`) returns a "
                "new surface with the cited passage, if the key's user may read it. An `error` from the renderer is "
                "logged and answered with no messages. Replies are `{messages: [...]}`.")

SECURITY_SCHEME = "ApiKey"
SECURITY_DESCRIPTION = ("An API key from the admin console (Tenant administration → API keys), sent as "
                        "`Authorization: Bearer rag_…`. Keys start with `rag_`.")


# --------------------------------------------------------------------------- errors

class ErrorBody(BaseModel):
    detail: str = Field(description="What went wrong")


def error(description: str, example: str) -> dict:
    return {"model": ErrorBody, "description": description,
            "content": {"application/json": {"example": {"detail": example}}}}


E401 = {401: error("No API key, or the key is invalid, expired or revoked",
                   "Invalid, expired or revoked API key")}
E429 = {429: error("Too many requests from this user in the last minute", "Rate limit: 30 requests per minute")}
E403_QUERY = {403: error("The key lacks the `query` scope",
                         "This API key can't ask questions (it lacks the 'query' scope)")}
E403_INGEST = {403: error("The key lacks the `ingest` scope",
                          "This API key can't add or remove documents (it lacks the 'ingest' scope)")}
E503_INGEST = {503: error("Ingestion isn't configured on this server",
                          "Ingestion isn't configured on this server (INGEST_DATABASE_URL)")}
E404_KB = {404: error("The knowledge base doesn't exist in the key's tenant", "Knowledge base 'handbook' not found")}
E404_DOC = {404: error("No such document in the key's tenant (or the user may not see it)", "Document not found")}

AUTHED = {**E401, **E429}
QUERY = {**AUTHED, **E403_QUERY}
INGEST = {**AUTHED, **E403_INGEST, **E503_INGEST}


def scope(name: str) -> dict:
    """OpenAPI extension listing the API-key scope an endpoint needs."""
    return {"x-required-scopes": [name]}


# --------------------------------------------------------------------------- ingest models

Classification = Literal["public", "internal", "confidential", "restricted"]
DocumentStatus = Literal["pending", "processing", "active", "failed", "deleted"]


class UploadResult(BaseModel):
    path: str = Field(description="The document's path in the knowledge base (its external id)")
    status: Literal["stored", "unchanged", "duplicate", "skipped", "failed"] = Field(
        description="`stored`: new document or new version, queued for processing. `unchanged`: same content as "
                    "the current version. `duplicate`: the same content already exists under another path. "
                    "`skipped`: not ingested (too large, unsupported, unsafe zip entry). `failed`: an error.")
    message: str | None = Field(default=None, description="Why it was skipped or failed, or extra detail")
    document_id: str | None = None
    version: int | None = Field(default=None, description="Version number stored")


class UploadResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "knowledge_base": "handbook",
        "summary": {"stored": 2, "skipped": 1},
        "results": [
            {"path": "policies/2026/leave-policy.pdf", "status": "stored",
             "document_id": "6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10", "version": 1},
            {"path": "policies/2026/travel-policy.docx", "status": "stored",
             "document_id": "0b9e7c3d-52aa-4f0e-8d61-7a2c4e5f9b31", "version": 1},
            {"path": "policies/2026/scan.tiff", "status": "skipped", "message": "larger than 100 MB"}]}})

    knowledge_base: str = Field(description="Slug of the knowledge base the files went into")
    summary: dict[str, int] = Field(description="How many files ended in each status")
    results: list[UploadResult]


class DocumentSummary(BaseModel):
    id: str
    path: str
    title: str | None = None
    status: DocumentStatus
    classification: Classification
    acl: list[str] = Field(description="Principal keys that may read the document, e.g. `public`, `group:hr`")
    tags: list[str]
    mime_type: str | None = None
    updated_at: datetime
    source: str = Field(description="Name of the source it came from (uploads use the knowledge base's upload source)")
    version: int | None = None
    byte_size: int | None = None
    chunks: int = Field(description="Active passages")


class DocumentList(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "knowledge_base": "handbook",
        "counts": {"active": 41, "processing": 1, "failed": 1},
        "documents": [{
            "id": "6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10", "path": "policies/2026/leave-policy.pdf",
            "title": "Leave policy", "status": "active", "classification": "internal", "acl": ["group:staff"],
            "tags": ["policy", "hr"], "mime_type": "application/pdf", "updated_at": "2026-03-02T09:15:00Z",
            "source": "Uploads", "version": 1, "byte_size": 182344, "chunks": 14}]}})

    knowledge_base: str
    counts: dict[str, int] = Field(description="Documents in the whole knowledge base by status")
    documents: list[DocumentSummary]


class DocumentVersion(BaseModel):
    version_no: int
    byte_size: int | None = None
    content_hash: str
    parser: str | None = None
    page_count: int | None = None
    parse_error: str | None = None
    created_at: datetime
    parsed_at: datetime | None = None


class DocumentJob(BaseModel):
    job_type: str = Field(description="parse, chunk, embed, extract_entities, …")
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    attempts: int
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None


class DocumentDetail(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "id": "6f1c2a4e-1b7d-4c55-9a51-0d3e8b9f2a10", "path": "policies/2026/leave-policy.pdf",
        "title": "Leave policy", "status": "active", "classification": "internal", "acl": ["group:staff"],
        "tags": ["policy", "hr"], "metadata": {"uploaded_by": "service:hr-sync", "via": "api"},
        "created_at": "2026-03-02T09:14:51Z", "updated_at": "2026-03-02T09:15:00Z", "knowledge_base": "handbook",
        "versions": [{"version_no": 1, "byte_size": 182344, "content_hash": "9f86d081884c7d65…", "parser": "pdf",
                      "page_count": 6, "parse_error": None, "created_at": "2026-03-02T09:14:51Z",
                      "parsed_at": "2026-03-02T09:14:56Z"}],
        "chunks": 14,
        "jobs": [{"job_type": "embed", "status": "succeeded", "attempts": 1, "error": None,
                  "created_at": "2026-03-02T09:14:58Z", "finished_at": "2026-03-02T09:15:00Z"},
                 {"job_type": "parse", "status": "succeeded", "attempts": 1, "error": None,
                  "created_at": "2026-03-02T09:14:51Z", "finished_at": "2026-03-02T09:14:56Z"}],
        "chunking": {"strategy_name": "Default", "method": "structure", "reason": "headings found", "chunks": 14},
        "ready": True}})

    id: str
    path: str
    title: str | None = None
    status: DocumentStatus
    classification: Classification
    acl: list[str]
    tags: list[str]
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    knowledge_base: str
    versions: list[DocumentVersion] = Field(description="Newest first")
    chunks: int = Field(description="Active passages")
    jobs: list[DocumentJob] = Field(description="The 20 most recent processing jobs, newest first")
    chunking: dict[str, Any] | None = Field(default=None, description="How the document was split into passages")
    ready: bool = Field(description="True once the document is processed and used in answers (status `active`)")


class StatusResponse(BaseModel):
    status: str


DELETE_EXAMPLES = {"application/json": {"examples": {
    "deleted": {"value": {"status": "deleted"}},
    "already": {"summary": "Deleted before", "value": {"status": "already deleted"}}}}}
