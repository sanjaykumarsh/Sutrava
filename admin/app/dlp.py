"""Masking sensitive data in answers (change 0011).

Configured kinds of sensitive data (by default card, bank and account numbers, government ids) are masked
before the model sees the sources, so it can't repeat them and they never reach a cloud model, and again in
the finished answer as a safety net. A group allowed a kind (knowledge base config dlp.allow, for example
{"US_BANK_NUMBER": ["group:treasurers"]}) sees it unmasked. Detection is the guard's Presidio, with regular
expressions as the fallback when the guard is down.
"""
from __future__ import annotations

import os

from . import guard
from .utility import env_flag

ENABLED = env_flag("DLP_ENABLED")
DEFAULT_TYPES = [t.strip() for t in os.environ.get(
    "DLP_ENTITIES", "CREDIT_CARD,IBAN_CODE,US_BANK_NUMBER,US_SSN,US_PASSPORT,US_DRIVER_LICENSE,US_ITIN").split(",") if t.strip()]
MASK = "<redacted>"


def types_for(kb_config: dict | None, principal_keys: set[str]) -> list[str]:
    """The kinds to mask for this asker: the configured ones minus any their groups are allowed."""
    cfg = (kb_config or {}).get("dlp") or {}
    if not ENABLED or cfg.get("enabled") is False:
        return []
    allow = cfg.get("allow") or {}
    kinds = cfg.get("entities") or DEFAULT_TYPES
    return [k for k in kinds if not (set(allow.get(k) or []) & principal_keys)]


def _mask(texts: list[str], kinds: list[str]) -> list[str]:
    # guard.redact never raises: with the guard down it falls back to regular expressions
    return guard.redact(texts, entities=kinds)


def mask_sources(results: list[dict], kinds: list[str]) -> tuple[list[dict], int]:
    """Copies of the sources with sensitive values masked, and how many passages changed."""
    if not kinds or not results:
        return results, 0
    # the passage text and, for a widened section, the child that matched (it becomes the citation quote)
    texts = [r.get("content") or "" for r in results] + [r.get("matched_child") or "" for r in results]
    masked = _mask(texts, kinds)
    out, changed = [], 0
    for i, r in enumerate(results):
        content, child = masked[i], masked[len(results) + i]
        if content != (r.get("content") or "") or child != (r.get("matched_child") or ""):
            changed += 1
            r = {**r, "content": content, **({"matched_child": child} if r.get("matched_child") else {})}
        out.append(r)
    return out, changed


def mask_answer(text: str, kinds: list[str]) -> tuple[str, int]:
    if not kinds or not text:
        return text, 0
    masked = _mask([text], kinds)[0]
    return masked, masked.count(MASK) - text.count(MASK)
