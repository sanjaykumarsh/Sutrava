"""Change 0018: fixes from the OWASP Top 10 for LLM applications review.

LLM05/LLM02 security headers and safe Markdown; LLM03 no CDN scripts and pinned local models; LLM02 OpenRouter
no-data-collection and a per-knowledge-base "cloud models may see" setting; LLM10 a monthly cloud budget.
Everything created here is removed at the end.
"""
import os
import re
import uuid
from pathlib import Path
from urllib.parse import unquote_plus

import pytest
from fastapi.testclient import TestClient

from app import answer, db, llm, model_pins, multistep, search, usage
from app.api import app as api_app
from app.console.common import _create_kb
from app.console.knowledge_bases import CLOUD_LEVELS
from app.main import app

SUFFIX = uuid.uuid4().hex[:8]
TENANT = "00000000-0000-0000-0000-000000000001"
APP_DIR = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture(scope="module")
def console():
    with TestClient(app) as c:
        r = c.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]},
                   follow_redirects=False)
        assert r.status_code == 303
        yield c


@pytest.fixture(scope="module")
def kb():
    """A throwaway knowledge base whose fallback is the local bge-m3 model."""
    with db.tx() as conn:
        local = conn.execute("SELECT id FROM rag.embedding_models WHERE provider IN ('ollama', 'baai') "
                             "OR name LIKE 'bge-m3%%' ORDER BY id LIMIT 1").fetchone()
        kb_id = _create_kb(conn, TENANT, f"owasp-{SUFFIX}", f"OWASP test {SUFFIX}", "", None, None)
        if local:
            conn.execute("UPDATE rag.knowledge_bases SET fallback_embedding_model_id = %s WHERE id = %s "
                         "AND embedding_model_id <> %s", (local["id"], kb_id, local["id"]))
    try:
        yield str(kb_id)
    finally:
        with db.tx() as conn:
            conn.execute("DELETE FROM rag.conversations WHERE knowledge_base_id = %s", (kb_id,))
            conn.execute("DELETE FROM rag.knowledge_bases WHERE id = %s", (kb_id,))


# ---------------------------------------------------------------- LLM05 / LLM02: output handling

def test_console_and_api_send_a_content_security_policy(console):
    with TestClient(api_app) as api:
        for response in (console.get("/login"), api.get("/chat")):
            csp = response.headers["content-security-policy"]
            assert "img-src 'self' data: blob:" in csp and "connect-src 'self'" in csp and "frame-ancestors 'none'" in csp
            assert response.headers["x-content-type-options"] == "nosniff"


def test_model_markdown_is_only_rendered_through_safe_markdown():
    helper = (APP_DIR.parents[0] / "css" / "safe-markdown.js").read_text()
    assert '"img"' in helper and "url.origin === window.location.origin" in helper
    for page in (APP_DIR / "static" / "chat.html", APP_DIR / "templates" / "wiki.html"):
        text = page.read_text(encoding="utf-8")
        assert "safeMarkdown(" in text and "DOMPurify.sanitize(" not in text, page.name


# ---------------------------------------------------------------- LLM03: supply chain

def test_no_page_loads_scripts_or_styles_from_another_site():
    pattern = re.compile(r'<(script|link)[^>]+(src|href)="https?://', re.I)
    for page in list((APP_DIR / "templates").rglob("*.html")) + list((APP_DIR / "static").glob("*.html")):
        assert not pattern.search(page.read_text(encoding="utf-8")), page.name


def test_ollama_models_are_checked_against_their_pinned_digests():
    want = model_pins.OLLAMA_DIGESTS["qwen2.5:3b"]
    assert model_pins.verify("qwen2.5:3b", {"qwen2.5:3b": want}) is None
    assert "pinned" in model_pins.verify("qwen2.5:3b", {"qwen2.5:3b": "f" * 64})
    assert "not pulled" in model_pins.verify("qwen2.5:3b", {})
    assert all(row["ok"] for row in model_pins.check_all()), model_pins.check_all()
    # change 0039: the answer models are pinned, and a pinned model nobody uses isn't reported as missing
    assert {"granite4.2:3b", "qwen3.5:4b"} <= set(model_pins.OLLAMA_DIGESTS)
    assert {"granite4.2:3b", "qwen3.5:4b"} <= {r["model"] for r in model_pins.check_all()}


def test_an_unused_pinned_model_that_isnt_pulled_is_not_a_problem(monkeypatch):
    monkeypatch.setattr(model_pins, "ollama_digests", lambda timeout=5: {"bge-m3:latest": model_pins.OLLAMA_DIGESTS["bge-m3"]})
    monkeypatch.setenv("GEN_CHAIN", "gemini:x")
    monkeypatch.setenv("REWRITE_CHAIN", "gemini:x")
    monkeypatch.setenv("LOCAL_CHAIN", "ollama:granite4.2:3b")
    rows = {r["model"]: r for r in model_pins.check_all()}
    assert "qwen2.5:3b" not in rows and "qwen3.5:4b" not in rows          # pinned, not used, not pulled
    assert rows["granite4.2:3b"]["problem"] and rows["bge-m3"]["ok"]      # used but missing: reported


def test_the_dashboard_shows_local_model_versions_to_platform_admins(console):
    page = console.get("/").text
    assert "Local model versions" in page and "granite4.2:3b" in page and "protectai/deberta" in page


# ---------------------------------------------------------------- LLM02: what reaches cloud models

def test_openrouter_is_asked_not_to_store_or_train_on_prompts(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    class FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def stream(self, method, url, headers=None, json=None):
            seen.update(json)
            raise Stop()

    monkeypatch.setattr(llm, "OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    with pytest.raises(Stop):
        list(llm._openrouter(llm.parse_chain("openrouter:some/model")[0], "s", [{"role": "user", "content": "q"}],
                             0, 10, 5))
    assert seen["provider"] == {"data_collection": "deny"}


def _first_search(monkeypatch, kb_id, question):
    """Run an answer until it searches; return (search kwargs, planning chain)."""
    seen = {}

    class Searched(Exception):
        pass

    def fake_plan(q, chain):
        seen["chain"] = [m.label for m in chain]
        return []

    def fake_search(kb, q, k=8, force_fallback=False):
        seen["force_fallback"] = force_fallback
        raise Searched()

    monkeypatch.setattr(multistep, "plan", fake_plan)
    monkeypatch.setattr(search, "search", fake_search)
    row = db.one("SELECT id::text, config FROM rag.knowledge_bases WHERE id = %s", (kb_id,))
    with pytest.raises(Searched):
        list(answer.answer({"id": kb_id, "config": row["config"]}, question, "user:owasp-test", TENANT, use_cache=False))
    return seen


def test_the_cloud_setting_controls_what_may_leave_the_machine(console, kb, monkeypatch):
    def save(level):
        r = console.post(f"/kbs/{kb}", follow_redirects=False, data={
            "name": f"OWASP test {SUFFIX}", "cloud": level,
            "embedding_model_id": db.one("SELECT embedding_model_id FROM rag.knowledge_bases WHERE id = %s", (kb,))["embedding_model_id"],
            "fallback_embedding_model_id": str(db.one("SELECT fallback_embedding_model_id AS f FROM rag.knowledge_bases WHERE id = %s", (kb,))["f"] or ""),
            "config": "{}"})
        return unquote_plus(r.headers["location"])

    save("public")
    privacy = db.one("SELECT config->'privacy' AS p FROM rag.knowledge_bases WHERE id = %s", (kb,))["p"]
    assert privacy["local_only_classifications"] == CLOUD_LEVELS["public"] and not privacy["questions_local"]
    assert 'value="public" selected' in console.get(f"/kbs/{kb}").text
    seen = _first_search(monkeypatch, kb, f"owasp question {SUFFIX} one")
    assert seen["force_fallback"] is False

    msg = save("none")
    if "needs a local embedding model" in msg:
        pytest.skip("no local embedding model to test 'nothing leaves the machine' with")
    seen = _first_search(monkeypatch, kb, f"owasp question {SUFFIX} two")
    assert seen["force_fallback"] is True and all(c.startswith("ollama:") for c in seen["chain"])


# ---------------------------------------------------------------- LLM10: unbounded consumption

def test_a_used_up_cloud_budget_moves_answers_to_local_models(console, kb, monkeypatch):
    before = db.one("SELECT settings FROM rag.tenants WHERE id = %s", (TENANT,))["settings"]
    try:
        r = console.post(f"/tenants/{TENANT}/budget", data={"budget": "abc"}, follow_redirects=False)
        assert "amount in US dollars" in unquote_plus(r.headers["location"])
        console.post(f"/tenants/{TENANT}/budget", data={"budget": "0"})
        budget = usage.cloud_budget(TENANT)
        assert budget["budget"] == 0 and budget["over"]
        assert "Monthly cloud budget" in console.get("/usage").text and "used up" in console.get("/usage").text
        console.post(f"/kbs/{kb}", data={"name": f"OWASP test {SUFFIX}", "cloud": "public_internal", "config": "{}",
                                         "embedding_model_id": db.one("SELECT embedding_model_id FROM rag.knowledge_bases WHERE id = %s", (kb,))["embedding_model_id"],
                                         "fallback_embedding_model_id": str(db.one("SELECT fallback_embedding_model_id AS f FROM rag.knowledge_bases WHERE id = %s", (kb,))["f"] or "")})
        seen = _first_search(monkeypatch, kb, f"owasp question {SUFFIX} three")
        assert all(c.startswith("ollama:") for c in seen["chain"])
        console.post(f"/tenants/{TENANT}/budget", data={"budget": ""})
        assert usage.cloud_budget(TENANT)["budget"] is None
    finally:
        from psycopg.types.json import Jsonb
        with db.tx() as conn:
            conn.execute("UPDATE rag.tenants SET settings = %s WHERE id = %s", (Jsonb(before), TENANT))


def test_the_budget_function_only_answers_for_the_callers_tenant():
    other = str(uuid.uuid4())
    with db.tx(tenant_id=TENANT) as conn:
        assert conn.execute("SELECT * FROM rag.tenant_cloud_budget(%s)", (other,)).fetchone() is None


def test_console_form_posts_still_work_with_the_referrer_policy(console):
    """Regression: with Referrer-Policy no-referrer, browsers sent "Origin: null" on the console's own form posts
    and the cross-site check refused even sign-in. The policy is same-origin now, and the browser's own
    Sec-Fetch-Site label is trusted."""
    assert console.get("/login").headers["referrer-policy"] == "same-origin"
    with TestClient(app) as fresh:
        r = fresh.post("/login", data={"username": "nobody", "password": "wrong-password-1"}, follow_redirects=False,
                       headers={"Origin": "null", "Sec-Fetch-Site": "same-origin"})
        assert "another site" not in r.text and r.status_code != 403
        r = fresh.post("/login", data={"username": "nobody", "password": "wrong-password-1"}, follow_redirects=False,
                       headers={"Origin": "null"})                      # no browser label: still refused
        assert "another site" in r.text
        r = fresh.post("/login", data={"username": "nobody", "password": "wrong-password-1"}, follow_redirects=False,
                       headers={"Origin": "null", "Sec-Fetch-Site": "cross-site"})
        assert "another site" in r.text


def test_bundled_static_files_are_rechecked_by_browsers(console):
    """A new stylesheet once stayed hidden behind the browser's cached copy (same file name); browsers must re-check."""
    r = console.get("/static/dist/console.css")
    assert r.headers["cache-control"] == "no-cache" and r.headers.get("etag")
    with TestClient(api_app) as api:
        assert api.get("/static/dist/safe-markdown.js").headers["cache-control"] == "no-cache"
