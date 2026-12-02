"""Client for the guard service: prompt-injection scores and PII redaction.

Where it is used
* Ingestion (worker, chunk stage): every passage is scored. A passage scoring at or above the
  document threshold is QUARANTINED - kept, but excluded from search, answers, the graph and the wiki
  until an admin approves it on the Security page.
* Questions (answer.py): the question is scored and the score stored on the message. In "block"
  mode a high-scoring question is refused; in "flag" mode (default) it is answered and flagged.
* Langfuse and wiki pages: contact and financial details (phone, email, card, bank, SSN ...) are
  replaced with <redacted> before text leaves for Langfuse or is written into a wiki page.

If the guard is down: scanning fails open (ingestion and questions go ahead, marked "unscanned"),
and redaction falls back to regular expressions for phone numbers, emails and card numbers.

Settings (environment; a knowledge base's config.guard overrides the modes):
  GUARD_URL                  http://guard:8000
  GUARD_DOCUMENT_MODE        quarantine | flag | off          (default quarantine)
  GUARD_QUESTION_MODE        flag | block | off               (default flag)
  GUARD_DOCUMENT_THRESHOLD   0.99   quarantine at or above (measured: real attacks 0.97-1.0, but ordinary
                                    member lists and flyers reach 0.988, so the cut-off is high)
  GUARD_REVIEW_THRESHOLD     0.90   flag for review at or above: listed on the Security page, still searchable
  GUARD_QUESTION_THRESHOLD   0.90
  GUARD_REDACT_LANGFUSE      true
"""
from __future__ import annotations

import logging
import os
import re

import httpx

from .utility import env_flag

log = logging.getLogger(__name__)

URL = os.environ.get("GUARD_URL", "http://guard:8000").rstrip("/")
BATCH = 32
REDACTED = "<redacted>"


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


DOCUMENT_THRESHOLD = _float("GUARD_DOCUMENT_THRESHOLD", 0.99)    # quarantine
REVIEW_THRESHOLD = _float("GUARD_REVIEW_THRESHOLD", 0.90)        # flag for review, still searchable
QUESTION_THRESHOLD = _float("GUARD_QUESTION_THRESHOLD", 0.90)
REDACT_LANGFUSE = env_flag("GUARD_REDACT_LANGFUSE")
DOCUMENT_MODES = ("quarantine", "flag", "off")
QUESTION_MODES = ("flag", "block", "off")
BLOCKED_ANSWER = ("This question looks like an attempt to change how the assistant works, so it wasn't answered. "
                  "If that's a mistake, rephrase it as a plain question about the documents.")


class GuardUnavailable(Exception):
    pass


def document_mode(kb_config: dict | None = None) -> str:
    mode = ((kb_config or {}).get("guard") or {}).get("documents") or os.environ.get("GUARD_DOCUMENT_MODE", "quarantine")
    return mode if mode in DOCUMENT_MODES else "quarantine"


def question_mode(kb_config: dict | None = None) -> str:
    mode = ((kb_config or {}).get("guard") or {}).get("questions") or os.environ.get("GUARD_QUESTION_MODE", "flag")
    return mode if mode in QUESTION_MODES else "flag"


def _post(path: str, payload: dict, timeout: float) -> dict:
    try:
        r = httpx.post(f"{URL}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise GuardUnavailable(f"guard service: {exc}") from exc


def status() -> dict:
    try:
        r = httpx.get(f"{URL}/health", timeout=3).json()
        return {"ok": r.get("status") == "ok", "status": r.get("status"), "model": r.get("model"), "url": URL,
                "revisions": r.get("revisions") or {}, "pinned": r.get("pinned") or {}}
    except (httpx.HTTPError, ValueError) as exc:
        return {"ok": False, "status": "unreachable", "error": str(exc)[:200], "url": URL}


_device = {"at": 0.0, "gpu": False}
DEVICE_CHECK_SECONDS = 60


def rerank_on_gpu() -> bool:
    """Whether the guard's reranker runs on the GPU (change 0046), checked at most once a minute. Search lets it read
    more candidates then; anything unclear (guard down, still loading, an older guard) counts as the CPU."""
    import time
    now = time.monotonic()
    if now - _device["at"] >= DEVICE_CHECK_SECONDS:
        try:
            _device["gpu"] = httpx.get(f"{URL}/health", timeout=2).json().get("rerank_device") == "gpu"
        except (httpx.HTTPError, ValueError):
            _device["gpu"] = False
        _device["at"] = now
    return _device["gpu"]


def injection_scores(texts: list[str], timeout: float = 60) -> list[float]:
    """Scores 0..1 (1 = looks like an injected instruction). Raises GuardUnavailable."""
    scores: list[float] = []
    for i in range(0, len(texts), BATCH):
        scores += _post("/injection", {"texts": texts[i:i + BATCH]}, timeout)["scores"]
    return scores


def rerank_scores(query: str, passages: list[str], timeout: float = 60,
                  prefixes: list[str] | None = None) -> list[float]:
    """Cross-encoder relevance 0..1 of each passage to the query. With `prefixes` (a heading per passage),
    a long passage is scored in windows, each after its heading, and keeps its best window (change 0038).
    Raises GuardUnavailable (also while the reranker is still loading)."""
    if not passages:
        return []
    body = {"query": query, "passages": passages, **({"prefixes": prefixes} if prefixes is not None else {})}
    return _post("/rerank", body, timeout)["scores"]


def nli_scores(pairs: list[dict], timeout: float = 20) -> list[dict]:
    """Entailment / neutral / contradiction probabilities for {premise, hypothesis} pairs (change 0009).
    Raises GuardUnavailable, also while the model is still loading."""
    out: list[dict] = []
    for i in range(0, len(pairs), 64):
        out += _post("/nli", {"pairs": pairs[i:i + 64]}, timeout)["scores"]
    return out


# --------------------------------------------------------------------------- scanning

def scan_passages(texts: list[str], kb_config: dict | None = None) -> list[dict | None]:
    """One verdict per passage: {"injection": score, "quarantined": bool} or {"unscanned": reason};
    None when scanning is off."""
    mode = document_mode(kb_config)
    if mode == "off" or not texts:
        return [None] * len(texts)
    try:
        scores = injection_scores(texts)
    except GuardUnavailable as exc:
        log.warning("passages not scanned (failing open): %s", exc)
        return [{"unscanned": str(exc)[:200]}] * len(texts)
    return [{"injection": s, "flagged": s >= REVIEW_THRESHOLD,
             "quarantined": mode == "quarantine" and s >= DOCUMENT_THRESHOLD} for s in scores]


def scan_question(question: str, kb_config: dict | None = None) -> dict | None:
    """{"injection": score, "flagged": bool, "blocked": bool} or {"unscanned": reason}; None when off."""
    mode = question_mode(kb_config)
    if mode == "off":
        return None
    try:
        score = injection_scores([question], timeout=10)[0]
    except GuardUnavailable as exc:
        log.warning("question not scanned (failing open): %s", exc)
        return {"unscanned": str(exc)[:200]}
    flagged = score >= QUESTION_THRESHOLD
    return {"injection": score, "flagged": flagged, "blocked": flagged and mode == "block"}


# --------------------------------------------------------------------------- redaction

_FALLBACK = [
    ("EMAIL_ADDRESS", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("PHONE_NUMBER", re.compile(r"(?<![\w])(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]?\d{3,4}[ .-]?\d{3,4}(?![\w])")),
]


def regex_redact(text: str) -> str:
    for _, pattern in _FALLBACK:
        text = pattern.sub(REDACTED, text)
    return text


def redact(texts: list[str], entities: list[str] | None = None, timeout: float = 30) -> list[str]:
    """Replace contact and financial details with <redacted>. Never raises: falls back to regexes."""
    if not texts:
        return []
    try:
        out: list[str] = []
        for i in range(0, len(texts), BATCH):
            payload = {"texts": texts[i:i + BATCH]}
            if entities:
                payload["entities"] = entities
            out += _post("/redact", payload, timeout)["texts"]
        return out
    except GuardUnavailable as exc:
        log.warning("redaction by regex only (guard unavailable): %s", exc)
        return [regex_redact(t) for t in texts]


# ids, timestamps, hashes and model names are left alone
_SKIP = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:\d\d)?"
                   r"|[0-9a-f]{16,64}|[\w.-]+:[\w./:-]+", re.I)


def redact_tree(value, entities: list[str] | None = None):
    """Redact every string inside nested dicts / lists (one guard call for all of them)."""
    found: list[str] = []

    def collect(v):
        if isinstance(v, str):
            if len(v) >= 6 and not _SKIP.fullmatch(v):
                found.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                collect(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                collect(x)

    collect(value)
    if not found:
        return value
    unique = list(dict.fromkeys(found))
    mapping = dict(zip(unique, redact(unique, entities)))

    def rebuild(v):
        if isinstance(v, str):
            return mapping.get(v, v)
        if isinstance(v, dict):
            return {k: rebuild(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rebuild(x) for x in v]
        if isinstance(v, tuple):
            return tuple(rebuild(x) for x in v)
        return v

    return rebuild(value)
