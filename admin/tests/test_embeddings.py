"""Embedding client unit tests (no network: provider calls are replaced)."""
import math

import pytest

from app import embeddings

GEMINI = {"id": 4, "provider": "google", "name": "gemini-embedding-001", "dimensions": 4}
LOCAL = {"id": 1, "provider": "baai", "name": "bge-m3", "dimensions": 3}


@pytest.fixture
def fake_providers(monkeypatch):
    calls = {"gemini": [], "ollama": []}

    def fake_post(client, url, body, attempts=3):
        if "batchEmbedContents" in url:
            calls["gemini"].append(body)
            return {"embeddings": [{"values": [3.0, 4.0, 0.0, 0.0]} for _ in body["requests"]]}
        calls["ollama"].append(body)
        return {"embeddings": [[0.0, 2.0, 0.0] for _ in body["input"]]}

    monkeypatch.setattr(embeddings, "_post_with_retry", fake_post)
    monkeypatch.setattr(embeddings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(embeddings, "_breaker", {})
    return calls


def test_vectors_are_normalised_and_batched(fake_providers):
    vecs = embeddings.embed(GEMINI, [f"text {i}" for i in range(150)])
    assert len(vecs) == 150 and vecs[0] == [0.6, 0.8, 0.0, 0.0]
    assert [len(b["requests"]) for b in fake_providers["gemini"]] == [100, 50]
    req = fake_providers["gemini"][0]["requests"][0]
    assert req["taskType"] == "RETRIEVAL_DOCUMENT" and req["outputDimensionality"] == 4
    local = embeddings.embed(LOCAL, ["a", "b"])
    assert local == [[0.0, 1.0, 0.0]] * 2


def test_query_task_type(fake_providers):
    embeddings.embed(GEMINI, ["what?"], task="query")
    assert fake_providers["gemini"][0]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


def test_wrong_dimensions_are_rejected(fake_providers):
    with pytest.raises(embeddings.EmbeddingError, match="expected 8"):
        embeddings.embed({**GEMINI, "dimensions": 8}, ["x"])


def test_long_text_is_truncated(fake_providers):
    embeddings.embed(GEMINI, ["x" * 20000])
    assert len(fake_providers["gemini"][0]["requests"][0]["content"]["parts"][0]["text"]) == embeddings.MAX_CHARS


def test_query_falls_back_when_primary_fails(fake_providers, monkeypatch):
    real = embeddings._post_with_retry

    def failing_gemini(client, url, body, attempts=3):
        if "batchEmbedContents" in url:
            raise embeddings.EmbeddingError("HTTP 503: overloaded")
        return real(client, url, body, attempts)

    monkeypatch.setattr(embeddings, "_post_with_retry", failing_gemini)
    model, vec, reason = embeddings.embed_query_with_fallback(GEMINI, LOCAL, "hello")
    assert model is LOCAL and "503" in reason and math.isclose(sum(v * v for v in vec), 1.0)


def test_circuit_breaker_skips_failing_primary_then_retries(fake_providers, monkeypatch):
    real = embeddings._post_with_retry
    gemini_calls = []

    def failing_gemini(client, url, body, attempts=3):
        if "batchEmbedContents" in url:
            gemini_calls.append(1)
            raise embeddings.EmbeddingError("HTTP 402: credits depleted")
        return real(client, url, body, attempts)

    monkeypatch.setattr(embeddings, "_post_with_retry", failing_gemini)
    embeddings.embed_query_with_fallback(GEMINI, LOCAL, "one")
    model, _, reason = embeddings.embed_query_with_fallback(GEMINI, LOCAL, "two")
    assert len(gemini_calls) == 1 and model is LOCAL and "skipped" in reason   # breaker open: no 2nd call

    monkeypatch.setattr(embeddings, "_post_with_retry", real)               # Gemini recovers
    monkeypatch.setitem(embeddings._breaker, GEMINI["id"], (0.0, ""))         # breaker period over
    model, _, reason = embeddings.embed_query_with_fallback(GEMINI, LOCAL, "three")
    assert model is GEMINI and reason is None and GEMINI["id"] not in embeddings._breaker


def test_query_uses_primary_when_healthy(fake_providers):
    model, _, reason = embeddings.embed_query_with_fallback(GEMINI, LOCAL, "hello")
    assert model is GEMINI and reason is None


def test_no_key_means_fallback_without_calling_gemini(fake_providers, monkeypatch):
    monkeypatch.setattr(embeddings, "GEMINI_API_KEY", "")
    model, _, reason = embeddings.embed_query_with_fallback(GEMINI, LOCAL, "hello")
    assert model is LOCAL and "not configured" in reason and not fake_providers["gemini"]
    with pytest.raises(embeddings.NotConfigured):
        embeddings.embed(GEMINI, ["x"])


def test_no_fallback_raises(fake_providers, monkeypatch):
    monkeypatch.setattr(embeddings, "GEMINI_API_KEY", "")
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.embed_query_with_fallback(GEMINI, None, "hello")
