"""Shared helpers: the one home for code that more than one module needs (change 0049).

Rule: a helper used in two or more modules lives here, never copied into each one. Before writing a small
helper, look here first; when a second module needs a helper that lives in another module, move it here.
Standard library only, and nothing runs on import, so any module (and the tests) can use it.
Code shared only by the console's pages (it needs FastAPI, templates or the console's settings) lives in
app/console/common.py instead (change 0051).
"""
from __future__ import annotations

import hashlib
import os


def env_flag(name: str, default: bool = True) -> bool:
    """An on/off setting from the environment: off for 0, false or no (any case); otherwise on. Unset: default."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in ("0", "false", "no")


def vector_literal(v: list[float]) -> str:
    """A vector as pgvector's text form, e.g. [0.1000000,0.2000000]."""
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def signature(*parts) -> str:
    """A short stable fingerprint of some values, e.g. to recognise a finding an admin has already dismissed."""
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:24]


def public_api_url() -> str:
    """The query API's address as people's browsers and AI tools reach it (change 0056): PUBLIC_API_URL when set,
    e.g. https://rag.example.org behind a reverse proxy or http://192.168.1.20:5530 on a network; otherwise
    http://localhost:<API_PORT>. A value that isn't an http(s) address is ignored."""
    url = (os.environ.get("PUBLIC_API_URL") or "").strip().rstrip("/")
    if url.lower().startswith(("http://", "https://")):
        return url
    return f"http://localhost:{os.environ.get('API_PORT', '5530')}"


def is_loopback(address: str) -> bool:
    """True for an address only this computer can reach: 127.0.0.1, ::1 (with or without brackets) or localhost."""
    return (address or "").strip().strip("[]").lower() in ("127.0.0.1", "::1", "localhost")


def ollama_tag(name: str) -> str:
    """An Ollama model name with its tag: bge-m3 -> bge-m3:latest."""
    return name if ":" in name else f"{name}:latest"
