"""Langfuse integration: prompt management and tracing, over Langfuse's public REST API.

Uses plain HTTP (httpx) rather than the SDK, so it doesn't depend on SDK versions.
Endpoints used (Langfuse v3):
  GET   /api/public/health
  GET   /api/public/projects                          -> project id, for UI links
  GET   /api/public/v2/prompts                        -> list prompts
  GET   /api/public/v2/prompts/{name}?label=|version= -> one prompt version
  POST  /api/public/v2/prompts                        -> create a new version
  PATCH /api/public/v2/prompts/{name}/versions/{v}    -> set labels (e.g. promote to production)
  POST  /api/public/ingestion                         -> traces and events

Prompt naming: global prompts are "rag/<name>"; tenant overrides are "rag/tenants/<slug>/<name>".
Langfuse shows the slashes as folders.
"""
import logging
import os
import uuid
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

HOST = os.environ.get("LANGFUSE_HOST", "").rstrip("/")             # reachable from this container
PUBLIC_URL = os.environ.get("LANGFUSE_PUBLIC_URL", HOST).rstrip("/")  # reachable from your browser
PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "")
PRODUCTION = "production"


class LangfuseError(Exception):
    pass


def configured() -> bool:
    return bool(HOST and PUBLIC_KEY and SECRET_KEY)


def prompt_name(name: str, tenant_slug: str | None = None) -> str:
    return f"rag/tenants/{tenant_slug}/{name}" if tenant_slug else f"rag/{name}"


def _client() -> httpx.Client:
    if not configured():
        raise LangfuseError("Langfuse is not configured. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env.")
    return httpx.Client(base_url=HOST, auth=(PUBLIC_KEY, SECRET_KEY), timeout=10)


def _check(resp: httpx.Response) -> dict | list:
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("message") or resp.text
        except Exception:
            detail = resp.text
        raise LangfuseError(f"Langfuse returned {resp.status_code}: {str(detail)[:300]}")
    return resp.json() if resp.content else {}


def status() -> dict:
    """Connection status for the UI. Never raises."""
    out = {"configured": configured(), "host": HOST, "public_url": PUBLIC_URL, "ok": False,
           "version": None, "project": None, "error": None}
    if not HOST:
        out["error"] = "LANGFUSE_HOST is not set."
        return out
    try:
        health = httpx.get(f"{HOST}/api/public/health", timeout=5).json()
        out["version"] = health.get("version")
        if not configured():
            out["error"] = "Langfuse is reachable, but API keys are not set."
            return out
        with _client() as c:
            projects = _check(c.get("/api/public/projects")).get("data", [])
        if projects:
            out["project"] = {"id": projects[0]["id"], "name": projects[0].get("name")}
        out["ok"] = True
    except (httpx.HTTPError, LangfuseError, ValueError) as exc:
        out["error"] = str(exc)
    return out


def ui_url(project_id: str | None, prompt: str | None = None) -> str | None:
    if not (PUBLIC_URL and project_id):
        return None
    base = f"{PUBLIC_URL}/project/{project_id}"
    return f"{base}/prompts/{quote(prompt, safe='')}" if prompt else f"{base}/prompts"


def list_prompts(prefix: str = "rag/") -> dict[str, dict]:
    """All prompts whose name starts with prefix, keyed by name."""
    out: dict[str, dict] = {}
    with _client() as c:
        page = 1
        while True:
            data = _check(c.get("/api/public/v2/prompts", params={"page": page, "limit": 100}))
            for p in data.get("data", []):
                if p["name"].startswith(prefix):
                    out[p["name"]] = p
            meta = data.get("meta", {})
            if page >= meta.get("totalPages", 1):
                break
            page += 1
    return out


def get_prompt(name: str, label: str | None = PRODUCTION, version: int | None = None) -> dict | None:
    params = {"version": version} if version else {"label": label}
    with _client() as c:
        resp = c.get(f"/api/public/v2/prompts/{quote(name, safe='')}", params=params)
    if resp.status_code == 404:
        return None
    return _check(resp)


def create_prompt(name: str, text: str, labels: list[str], config: dict | None = None,
                  commit_message: str | None = None, tags: list[str] | None = None) -> dict:
    body = {"type": "text", "name": name, "prompt": text, "labels": labels,
            "config": config or {}, "tags": tags or ["rag-platform"]}
    if commit_message:
        body["commitMessage"] = commit_message
    with _client() as c:
        return _check(c.post("/api/public/v2/prompts", json=body))


def delete_prompt(name: str) -> bool:
    """Delete every version of a prompt. Returns False if it didn't exist."""
    with _client() as c:
        resp = c.delete(f"/api/public/v2/prompts/{quote(name, safe='')}")
    if resp.status_code == 404:
        return False
    _check(resp)
    return True


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def event(kind: str, body: dict) -> dict:
    """One ingestion event, e.g. event('generation-create', {...}). Kinds: trace-create, span-create,
    generation-create, score-create. Empty fields are dropped (Langfuse rejects some nulls)."""
    return {"id": str(uuid.uuid4()), "type": kind, "timestamp": now_iso(),
            "body": {k: v for k, v in body.items() if v is not None}}


CONTENT_FIELDS = ("input", "output", "metadata", "statusMessage")


def redact_events(events: list[dict]) -> list[dict]:
    """Contact and financial details are replaced with <redacted> in what Langfuse stores (input,
    output, metadata), never in ids or timestamps. Off with GUARD_REDACT_LANGFUSE=false."""
    from . import guard
    if not guard.REDACT_LANGFUSE:
        return events
    parts = [{k: e["body"][k] for k in CONTENT_FIELDS if k in e.get("body", {})} for e in events]
    cleaned = guard.redact_tree(parts)
    return [{**e, "body": {**e["body"], **c}} for e, c in zip(events, cleaned)]


def ingest(events: list[dict]) -> bool:
    """Send several events in one request. Best effort: returns False if Langfuse is unavailable."""
    if not configured() or not events:
        return False
    events = redact_events(events)
    try:
        with _client() as c:
            result = _check(c.post("/api/public/ingestion", json={"batch": events}))
        if result.get("errors"):
            log.warning("Langfuse rejected events: %s", str(result["errors"])[:500])
            return False
        return True
    except (httpx.HTTPError, LangfuseError) as exc:
        log.warning("Langfuse events not sent: %s", exc)
        return False


def delete_traces(trace_ids: list[str]) -> int:
    """Delete traces (retention and erasure, change 0011). Best effort: returns how many were asked to be
    deleted, 0 if Langfuse is unavailable or not configured."""
    ids = [t for t in dict.fromkeys(trace_ids) if t]
    if not configured() or not ids:
        return 0
    done = 0
    try:
        with _client() as c:
            for i in range(0, len(ids), 500):
                _check(c.request("DELETE", "/api/public/traces", json={"traceIds": ids[i:i + 500]}))
                done += len(ids[i:i + 500])
    except (httpx.HTTPError, LangfuseError) as exc:
        log.warning("Langfuse traces not deleted: %s", exc)
    return done


def score(trace_id: str, name: str, value: float, comment: str | None = None) -> bool:
    return ingest([event("score-create", {"id": str(uuid.uuid4()), "traceId": trace_id, "name": name,
                                          "value": value, "comment": comment})])


def trace(name: str, input=None, output=None, metadata: dict | None = None, tags: list[str] | None = None,
          user_id: str | None = None, session_id: str | None = None) -> str | None:
    """Send a trace. Best effort: returns the trace id, or None if Langfuse is unavailable."""
    if not configured():
        return None
    trace_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    body = {"id": trace_id, "name": name, "timestamp": now, "input": input, "output": output,
            "metadata": metadata or {}, "tags": tags or [], "userId": user_id, "sessionId": session_id}
    event = redact_events([{"id": str(uuid.uuid4()), "type": "trace-create", "timestamp": now, "body": body}])[0]
    try:
        with _client() as c:
            result = _check(c.post("/api/public/ingestion", json={"batch": [event]}))
        if result.get("errors"):
            log.warning("Langfuse rejected trace: %s", result["errors"])
            return None
        return trace_id
    except (httpx.HTTPError, LangfuseError) as exc:
        log.warning("trace not sent: %s", exc)
        return None
