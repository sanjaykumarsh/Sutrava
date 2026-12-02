"""Pinned local models (change 0018, OWASP LLM03 supply chain).

Ollama pulls by tag (qwen2.5:3b), and a tag can be re-pointed upstream. Ollama can't pull by digest, so the
digests below are the ones the platform was tested with. A model is checked after every pull (a mismatch is
refused) and on the dashboard. The guard's Hugging Face models are pinned to commits in guard/app.py.

To move to a newer model: pull it, test it (run the eval set), then put its digest here or in
OLLAMA_MODEL_DIGESTS (JSON, e.g. {"qwen2.5:3b": "sha256-hex"}).
"""
from __future__ import annotations

import json
import os

import httpx

from .utility import ollama_tag

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama:11434").rstrip("/")

OLLAMA_DIGESTS: dict[str, str] = {
    "bge-m3": "7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab",
    # change 0039: the local answer models (Apache 2.0), first and backup, measured against the earlier qwen2.5:3b
    "granite4.2:3b": "40577dc168a3a9ad34e9a1234e0c2570be86097fa75a236d4574ae985705d3c4",
    "qwen3.5:4b": "d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04",
    # the earlier default (Qwen Research License: research and non-commercial use), kept for installs that choose it
    "qwen2.5:3b": "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b",
}
try:
    OLLAMA_DIGESTS.update(json.loads(os.environ.get("OLLAMA_MODEL_DIGESTS") or "{}"))
except ValueError:
    pass


def expected_digest(name: str) -> str | None:
    return OLLAMA_DIGESTS.get(name) or OLLAMA_DIGESTS.get(ollama_tag(name)) or OLLAMA_DIGESTS.get(name.split(":")[0])


def ollama_digests(timeout: float = 5) -> dict[str, str]:
    models = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=timeout).json().get("models", [])
    return {m.get("name", ""): m.get("digest", "") for m in models}


def verify(name: str, installed: dict[str, str] | None = None) -> str | None:
    """None if the model is installed with its pinned digest (or isn't pinned); otherwise what's wrong."""
    want = expected_digest(name)
    if not want:
        return None
    installed = ollama_digests() if installed is None else installed
    have = installed.get(ollama_tag(name)) or installed.get(name)
    if not have:
        return f"{name} is not pulled yet"
    if have != want:
        return f"{name} has digest {have[:12]}, but {want[:12]} is pinned"
    return None


def _chain_models() -> set[str]:
    """The Ollama models named in the answer chains (GEN_CHAIN, REWRITE_CHAIN, LOCAL_CHAIN)."""
    from . import llm
    names = set()
    for var, default in (("GEN_CHAIN", llm.DEFAULT_GEN_CHAIN), ("REWRITE_CHAIN", llm.DEFAULT_REWRITE_CHAIN),
                         ("LOCAL_CHAIN", llm.DEFAULT_LOCAL_CHAIN)):
        names |= {m.name for m in llm.chain_from_env(var, default) if m.provider == "ollama"}
    return names


def check_all() -> list[dict]:
    """[{model, pinned, installed, ok, problem}] for every pinned Ollama model, for the dashboard."""
    try:
        installed = ollama_digests()
    except (httpx.HTTPError, ValueError) as exc:
        return [{"model": m, "pinned": d[:12], "installed": None, "ok": False,
                 "problem": f"Ollama not reachable: {type(exc).__name__}"} for m, d in OLLAMA_DIGESTS.items()]
    out = []
    for name, digest in OLLAMA_DIGESTS.items():
        have = installed.get(ollama_tag(name)) or installed.get(name)
        if not have and name != "bge-m3" and name not in _chain_models():
            continue                  # pinned for installs that choose it (change 0039), but not used here
        problem = verify(name, installed)
        out.append({"model": name, "pinned": digest[:12], "installed": (have or "")[:12] or None,
                    "ok": problem is None, "problem": problem})
    return out
