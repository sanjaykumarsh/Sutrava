"""Embedding providers: Gemini (primary, Google API) and Ollama (fallback, local).

Vectors from different models live in different spaces and can't be compared, so the platform
never mixes them: every chunk is embedded with BOTH the primary and the fallback model
(each has its own index), and a query uses one model's index at a time.

Model rows come from rag.embedding_models: provider 'google' -> Gemini, provider 'baai'/'ollama'
-> Ollama (the model name is the Ollama model tag, e.g. 'bge-m3').
"""
from __future__ import annotations

import logging
import math
import os
import time

import httpx

from .utility import ollama_tag

log = logging.getLogger(__name__)

# GEMINI_API_KEY, or GOOGLE_API_KEY (the name Google's own SDKs use)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
GEMINI_URL = os.environ.get("GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama:11434").rstrip("/")
MAX_CHARS = 8000          # Gemini accepts ~2,048 tokens per text; longer input is truncated
GEMINI_BATCH = 100
OLLAMA_BATCH = 16


class EmbeddingError(Exception):
    """The provider failed (network, quota, server error). Safe to retry later."""


class NotConfigured(EmbeddingError):
    """The provider has no credentials. Retrying won't help until it's configured."""


ABOUT_MAX = 500


def kb_about(kb_config: dict | None) -> str | None:
    """A knowledge base's About text (change 0025): whose documents these are, in an admin's words, for example
    the organisation's name and what the documents call it ("the Corporation")."""
    about = ((kb_config or {}).get("about") or "").strip()
    return about[:ABOUT_MAX] or None


def about_in_vectors(kb_config: dict | None) -> bool:
    """Whether the About text goes into passage vectors (retrieval.about_in_vectors). Off by default: on the main
    eval set, About text in every vector made passages look alike, while the keyword index and the reranker gave
    organisation-name questions the same help (change 0025)."""
    return bool(((kb_config or {}).get("retrieval") or {}).get("about_in_vectors", False))


def passage_text(c: dict, with_about: bool = True) -> str:
    """What a passage's vector is made from: the knowledge base's About text (unless the knowledge base turns that
    off with retrieval.about_in_vectors), the passage's title and section path, then the passage itself."""
    head = "\n".join(x for x in (c.get("kb_context") if with_about else None, c.get("context_prefix")) if x)
    return f"{head}\n\n{c['content']}" if head else c["content"]


def provider_of(model: dict) -> str:
    return "gemini" if model["provider"] == "google" else "ollama" if model["provider"] in ("baai", "ollama") \
        else model["provider"]


def is_local(model: dict) -> bool:
    return provider_of(model) == "ollama"


def available(model: dict) -> bool:
    return provider_of(model) != "gemini" or bool(GEMINI_API_KEY)


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed(model: dict, texts: list[str], task: str = "document", timeout: float = 60) -> list[list[float]]:
    """Embed texts with a registered model. task is 'document' (indexing) or 'query' (searching)."""
    if not texts:
        return []
    texts = [t[:MAX_CHARS] if t.strip() else "(empty)" for t in texts]
    provider = provider_of(model)
    if provider == "gemini":
        vectors = _gemini(model, texts, task, timeout)
    elif provider == "ollama":
        vectors = _ollama(model, texts, timeout)
    else:
        raise NotConfigured(f"No client for provider '{model['provider']}' ({model['name']}).")
    for v in vectors:
        if len(v) != model["dimensions"]:
            raise EmbeddingError(f"{model['name']} returned {len(v)} dimensions, expected {model['dimensions']}")
    return [_normalise(v) for v in vectors]


def _gemini(model: dict, texts: list[str], task: str, timeout: float) -> list[list[float]]:
    if not GEMINI_API_KEY:
        raise NotConfigured("GEMINI_API_KEY is not set.")
    task_type = "RETRIEVAL_QUERY" if task == "query" else "RETRIEVAL_DOCUMENT"
    name = f"models/{model['name']}"
    out: list[list[float]] = []
    with httpx.Client(timeout=timeout, headers={"x-goog-api-key": GEMINI_API_KEY}) as client:
        for start in range(0, len(texts), GEMINI_BATCH):
            batch = texts[start:start + GEMINI_BATCH]
            body = {"requests": [{"model": name, "content": {"parts": [{"text": t}]}, "taskType": task_type,
                                  "outputDimensionality": model["dimensions"]} for t in batch]}
            # a search query fails over immediately; indexing retries a few times first
            resp = _post_with_retry(client, f"{GEMINI_URL}/{name}:batchEmbedContents", body,
                                    attempts=1 if task == "query" else 3)
            out.extend(e["values"] for e in resp["embeddings"])
    return out


def _ollama(model: dict, texts: list[str], timeout: float) -> list[list[float]]:
    out: list[list[float]] = []
    with httpx.Client(timeout=max(timeout, 300)) as client:
        for start in range(0, len(texts), OLLAMA_BATCH):
            resp = _post_with_retry(client, f"{OLLAMA_URL}/api/embed",
                                    {"model": model["name"], "input": texts[start:start + OLLAMA_BATCH]})
            out.extend(resp["embeddings"])
    return out


def _post_with_retry(client: httpx.Client, url: str, body: dict, attempts: int = 3) -> dict:
    """Retry rate limits and server errors briefly; give up quickly so the caller can fall back."""
    for attempt in range(attempts):
        try:
            resp = client.post(url, json=body)
        except httpx.HTTPError as exc:
            if attempt == attempts - 1:
                raise EmbeddingError(f"{url.split('?')[0]}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code == 200:
            return resp.json()
        detail = resp.text[:300]
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
            time.sleep(1.5 * (attempt + 1) * (3 if resp.status_code == 429 else 1))
            continue
        if resp.status_code in (401, 403):
            raise NotConfigured(f"Access denied ({resp.status_code}). Check the API key. {detail}")
        raise EmbeddingError(f"HTTP {resp.status_code}: {detail}")
    raise EmbeddingError("unreachable")


def ensure_ollama_model(name: str, timeout: float = 1800) -> None:
    """Download the model into the Ollama container if it isn't there yet (first start only)."""
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])
    except httpx.HTTPError as exc:
        raise EmbeddingError(f"Ollama is not reachable at {OLLAMA_URL}: {exc}") from exc
    if ollama_tag(name) in {ollama_tag(t.get("name", "")) for t in tags}:
        return
    log.info("pulling Ollama model %s (first start only; a few GB, can take minutes)", name)
    resp = httpx.post(f"{OLLAMA_URL}/api/pull", json={"model": name, "stream": False}, timeout=timeout)
    if resp.status_code != 200:
        raise EmbeddingError(f"Ollama could not pull {name}: {resp.text[:300]}")
    from . import model_pins                     # change 0018: refuse a model that isn't the pinned one
    problem = model_pins.verify(name)
    if problem:
        httpx.request("DELETE", f"{OLLAMA_URL}/api/delete", json={"model": name}, timeout=60)
        raise EmbeddingError(f"Refused the pulled model: {problem}. It was removed again; update the pin "
                             "only after testing the new version.")
    log.info("Ollama model %s is ready", name)


BREAKER_SECONDS = float(os.environ.get("EMBED_BREAKER_SECONDS", "60"))
_breaker: dict[int, tuple[float, str]] = {}   # model id -> (open until, last error)


def embed_query_with_fallback(primary: dict, fallback: dict | None, text: str,
                              primary_timeout: float = 3.0) -> tuple[dict, list[float], str | None]:
    """Embed a search query with the primary model, switching to the fallback if it fails.

    After a primary failure, a circuit breaker skips the primary for BREAKER_SECONDS, so every
    query during an outage doesn't pay for a failed call first.
    Returns (model used, vector, reason for falling back or None).
    """
    open_until, last_error = _breaker.get(primary["id"], (0.0, ""))
    if not available(primary):
        reason = f"{primary['name']} is not configured"
    elif time.monotonic() < open_until and fallback:
        reason = f"{primary['name']} skipped for {round(open_until - time.monotonic())}s after a failure: {last_error}"
    else:
        try:
            vector = embed(primary, [text], task="query", timeout=primary_timeout)[0]
            _breaker.pop(primary["id"], None)
            return primary, vector, None
        except EmbeddingError as exc:
            reason = f"{primary['name']} failed: {exc}"
            _breaker[primary["id"]] = (time.monotonic() + BREAKER_SECONDS, str(exc)[:200])
    if not fallback:
        raise EmbeddingError(reason)
    log.warning("query embedding fell back to %s (%s)", fallback["name"], reason)
    return fallback, embed(fallback, [text], task="query")[0], reason
