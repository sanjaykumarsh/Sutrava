"""Chat models with a fallback chain: Gemini -> OpenRouter -> local (Ollama).

A chain is a comma-separated list of "provider:model" entries, tried in order:
    GEN_CHAIN="gemini:gemini-3.5-flash,openrouter:anthropic/claude-haiku-5.5,ollama:granite4.2:3b"

The next model is tried only if the current one fails BEFORE producing any text, so a reader
never sees two different models' answers glued together. After a failure, a circuit breaker skips
that model for BREAKER_SECONDS.

All providers stream. Events: {"type": "delta", "text": ...} and finally
{"type": "done", "usage": {"input": n, "output": n}}.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Iterator

import httpx

from .embeddings import GEMINI_API_KEY, GEMINI_URL, OLLAMA_URL

log = logging.getLogger(__name__)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_URL = os.environ.get("OPENROUTER_URL", "https://openrouter.ai/api/v1").rstrip("/")
# change 0018 (OWASP LLM02): only route to OpenRouter providers that don't store or train on prompts.
# "allow" lifts this; it can make some models unavailable when no such provider serves them.
OPENROUTER_DATA_COLLECTION = os.environ.get("OPENROUTER_DATA_COLLECTION", "deny")
BREAKER_SECONDS = float(os.environ.get("LLM_BREAKER_SECONDS", "60"))

DEFAULT_GEN_CHAIN = "gemini:gemini-3.5-flash,openrouter:anthropic/claude-haiku-5.5,ollama:granite4.2:3b"
DEFAULT_REWRITE_CHAIN = "gemini:gemini-3.5-flash-lite,openrouter:anthropic/claude-haiku-5.5,ollama:granite4.2:3b"
DEFAULT_LOCAL_CHAIN = "ollama:granite4.2:3b,ollama:qwen3.5:4b"


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class Model:
    provider: str      # gemini | openrouter | ollama
    name: str

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.name}"

    @property
    def local(self) -> bool:
        return self.provider == "ollama"


def parse_chain(spec: str) -> list[Model]:
    chain = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        provider, _, name = part.partition(":")
        if provider not in ("gemini", "openrouter", "ollama") or not name:
            raise ValueError(f"Bad model '{part}': use provider:model with provider gemini, openrouter or ollama")
        chain.append(Model(provider, name))
    return chain


def chain_from_env(var: str, default: str) -> list[Model]:
    return parse_chain(os.environ.get(var) or default)


def configured(model: Model) -> bool:
    return {"gemini": bool(GEMINI_API_KEY), "openrouter": bool(OPENROUTER_API_KEY), "ollama": True}[model.provider]


# --------------------------------------------------------------------------- providers

def _sse_lines(resp: httpx.Response) -> Iterator[dict]:
    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue                      # comments such as ": OPENROUTER PROCESSING", blank lines
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


def _raise_for_status(resp: httpx.Response, model: Model) -> None:
    if resp.status_code >= 400:
        resp.read()
        raise LLMError(f"{model.label} HTTP {resp.status_code}: {resp.text[:300]}")


def _gemini(model: Model, system: str, messages: list[dict], temperature: float, max_tokens: int,
            timeout: float, json_mode: bool = False) -> Iterator[dict]:
    if not GEMINI_API_KEY:
        raise LLMError("GEMINI_API_KEY / GOOGLE_API_KEY is not set")
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                         for m in messages],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens,
                                 **({"responseMimeType": "application/json"} if json_mode else {})}}
    usage = {"input": 0, "output": 0}
    with httpx.Client(timeout=httpx.Timeout(timeout, connect=5)) as client:
        with client.stream("POST", f"{GEMINI_URL}/models/{model.name}:streamGenerateContent",
                           params={"alt": "sse"}, headers={"x-goog-api-key": GEMINI_API_KEY}, json=body) as resp:
            _raise_for_status(resp, model)
            for event in _sse_lines(resp):
                for cand in event.get("candidates", [])[:1]:
                    for part in cand.get("content", {}).get("parts", []):
                        if part.get("text") and not part.get("thought"):
                            yield {"type": "delta", "text": part["text"]}
                meta = event.get("usageMetadata") or {}
                usage = {"input": meta.get("promptTokenCount", usage["input"]),
                         "output": meta.get("candidatesTokenCount", usage["output"])}
    yield {"type": "done", "usage": usage}


def _openrouter(model: Model, system: str, messages: list[dict], temperature: float, max_tokens: int,
                timeout: float, json_mode: bool = False) -> Iterator[dict]:
    if not OPENROUTER_API_KEY:
        raise LLMError("OPENROUTER_API_KEY is not set")
    body = {"model": model.name, "stream": True, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}] + messages, "usage": {"include": True},
            "provider": {"data_collection": OPENROUTER_DATA_COLLECTION},
            **({"response_format": {"type": "json_object"}} if json_mode else {})}
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "X-Title": "Sutrava"}
    usage = {"input": 0, "output": 0}
    with httpx.Client(timeout=httpx.Timeout(timeout, connect=5)) as client:
        with client.stream("POST", f"{OPENROUTER_URL}/chat/completions", headers=headers, json=body) as resp:
            _raise_for_status(resp, model)
            for event in _sse_lines(resp):
                if event.get("error"):
                    raise LLMError(f"{model.label}: {str(event['error'])[:300]}")
                for choice in event.get("choices", [])[:1]:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield {"type": "delta", "text": text}
                if event.get("usage"):
                    usage = {"input": event["usage"].get("prompt_tokens", 0),
                             "output": event["usage"].get("completion_tokens", 0)}
    yield {"type": "done", "usage": usage}


# The context Ollama gives a local model. Its default depends on the Ollama version and the machine; answers send
# up to 24,000 characters of sources (about 6,000 tokens), so it is set explicitly (change 0039).
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
_THINKS: dict[str, bool] = {}


def _thinks(name: str) -> bool:
    """Does this Ollama model have a thinking mode (Qwen 3.5, Granite 4.2...)? Asked once per model."""
    if name not in _THINKS:
        try:
            info = httpx.post(f"{OLLAMA_URL}/api/show", json={"model": name}, timeout=10).json()
            _THINKS[name] = "thinking" in (info.get("capabilities") or [])
        except (httpx.HTTPError, ValueError):
            return False                                  # unknown: ask again next time
    return _THINKS[name]


def _ollama(model: Model, system: str, messages: list[dict], temperature: float, max_tokens: int,
            timeout: float, json_mode: bool = False) -> Iterator[dict]:
    body = {"model": model.name, "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": OLLAMA_NUM_CTX},
            "messages": [{"role": "system", "content": system}] + messages, **({"format": "json"} if json_mode else {})}
    if _thinks(model.name):
        body["think"] = False          # answer directly: thinking would spend the token budget and minutes on a CPU
    usage = {"input": 0, "output": 0}
    with httpx.Client(timeout=httpx.Timeout(max(timeout, 180), connect=5)) as client:
        with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=body) as resp:
            _raise_for_status(resp, model)
            for line in resp.iter_lines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise LLMError(f"{model.label}: {event['error'][:300]}")
                text = (event.get("message") or {}).get("content")
                if text:
                    yield {"type": "delta", "text": text}
                if event.get("done"):
                    usage = {"input": event.get("prompt_eval_count", 0), "output": event.get("eval_count", 0)}
    yield {"type": "done", "usage": usage}


PROVIDERS = {"gemini": _gemini, "openrouter": _openrouter, "ollama": _ollama}


def stream(model: Model, system: str, messages: list[dict], temperature: float = 0.2, max_tokens: int = 2048,
           timeout: float = 60, json_mode: bool = False) -> Iterator[dict]:
    try:
        if json_mode:
            yield from PROVIDERS[model.provider](model, system, messages, temperature, max_tokens, timeout,
                                                 json_mode=True)
        else:
            yield from PROVIDERS[model.provider](model, system, messages, temperature, max_tokens, timeout)
    except httpx.HTTPError as exc:
        raise LLMError(f"{model.label}: {type(exc).__name__}: {exc}") from exc


# --------------------------------------------------------------------------- fallback chain

_breaker: dict[str, tuple[float, str]] = {}


def stream_with_fallback(chain: list[Model], system: str, messages: list[dict], local_adapt=None,
                         **kw) -> Iterator[dict]:
    """Yields {"type": "model", "model": label, "fallback_reason": str|None}, then the model's events.
    local_adapt(system, messages) -> (system, messages) rewrites the prompt for local (Ollama) models only
    (change 0037: small local models need extra instructions that cloud models don't)."""
    reasons: list[str] = []
    for model in chain:
        open_until, last = _breaker.get(model.label, (0.0, ""))
        if not configured(model):
            reasons.append(f"{model.label} is not configured")
            continue
        if time.monotonic() < open_until:
            reasons.append(f"{model.label} skipped after a recent failure ({last})")
            continue
        sys_m, msgs_m = local_adapt(system, messages) if local_adapt and model.local else (system, messages)
        events = stream(model, sys_m, msgs_m, **kw)
        try:
            first = next(events)          # wait for the first token (or failure) before committing
            if first["type"] != "delta":  # finished without any text, e.g. a thinking model used its whole budget
                raise LLMError(f"{model.label} returned an empty response")
        except (LLMError, StopIteration) as exc:
            msg = str(exc) or "empty response"
            reasons.append(msg)
            _breaker[model.label] = (time.monotonic() + BREAKER_SECONDS, msg[:200])
            log.warning("LLM %s failed, trying next: %s", model.label, msg)
            continue
        _breaker.pop(model.label, None)
        yield {"type": "model", "model": model.label, "local": model.local,
               "fallback_reason": "; ".join(reasons) or None}
        yield first
        try:
            yield from events
        except LLMError as exc:          # failed mid-answer: can't switch models now
            yield {"type": "error", "message": f"The answer was cut short: {exc}"}
            yield {"type": "done", "usage": {"input": 0, "output": 0}}
        return
    raise LLMError("No model could answer. " + " | ".join(reasons))


def complete(chain: list[Model], system: str, messages: list[dict], **kw) -> dict:
    """Non-streaming convenience: returns {"text", "model", "fallback_reason", "usage"}."""
    out = {"text": "", "model": None, "fallback_reason": None, "usage": {"input": 0, "output": 0}}
    for event in stream_with_fallback(chain, system, messages, **kw):
        if event["type"] == "model":
            out.update(model=event["model"], fallback_reason=event["fallback_reason"])
        elif event["type"] == "delta":
            out["text"] += event["text"]
        elif event["type"] == "done":
            out["usage"] = event["usage"]
    return out
