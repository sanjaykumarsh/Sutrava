"""API documentation (change 0013): the OpenAPI schema, Swagger UI served from the image, and the console link.

Needs no worker and creates nothing, so it runs with the live stack up.
"""
import os

import pytest
from fastapi.testclient import TestClient

from app.api import app as api_app
from app.console.common import API_URL
from app.main import app as console_app

INGEST_OPERATIONS = [("post", "/v1/documents"), ("get", "/v1/documents"), ("get", "/v1/documents/{doc_id}"),
                     ("delete", "/v1/documents/{doc_id}"), ("post", "/v1/documents/{doc_id}/reprocess")]


@pytest.fixture(scope="module")
def api():
    with TestClient(api_app) as client:
        yield client


@pytest.fixture(scope="module")
def schema(api):
    response = api.get("/openapi.json")
    assert response.status_code == 200
    return response.json()


def _operations(schema):
    for path, item in schema["paths"].items():
        for method, op in item.items():
            yield path, method, op


def test_openapi_describes_the_api_key_scheme(schema):
    scheme = schema["components"]["securitySchemes"]["ApiKey"]
    assert scheme["type"] == "http" and scheme["scheme"] == "bearer"
    assert "rag_" in scheme["description"]
    assert "Authorization: Bearer rag_" in schema["info"]["description"]


def test_openapi_lists_the_ingest_endpoints_with_scope_and_errors(schema):
    for method, path in INGEST_OPERATIONS:
        op = schema["paths"][path][method]
        assert op["tags"] == ["Ingest"], (method, path)
        assert op["summary"] and op.get("description"), (method, path)
        assert op["security"] == [{"ApiKey": []}], (method, path)
        assert op["x-required-scopes"] == ["ingest"], (method, path)
        assert {"200", "401", "403", "429", "503"} <= set(op["responses"]), (method, path)
    paths = schema["paths"]
    assert {"404", "409", "413", "422"} <= set(paths["/v1/documents"]["post"]["responses"])
    assert "legal hold" in paths["/v1/documents/{doc_id}"]["delete"]["responses"]["409"]["description"]
    assert "404" in paths["/v1/documents/{doc_id}"]["get"]["responses"]
    upload = paths["/v1/documents"]["post"]["requestBody"]["content"]
    assert "multipart/form-data" in upload


def test_ingest_responses_have_models_with_examples(schema):
    models = schema["components"]["schemas"]
    for name in ("UploadResponse", "DocumentList", "DocumentDetail"):
        assert "example" in models[name], name
    status_values = models["UploadResult"]["properties"]["status"]["enum"]
    assert set(status_values) == {"stored", "unchanged", "duplicate", "skipped", "failed"}
    ok = schema["paths"]["/v1/documents/{doc_id}"]["get"]["responses"]["200"]
    assert ok["content"]["application/json"]["schema"]["$ref"].endswith("/DocumentDetail")


def test_every_v1_endpoint_has_a_tag_summary_and_scope(schema):
    for path, method, op in _operations(schema):
        assert op.get("tags") and op.get("summary"), (method, path)
        if path.startswith("/v1/") and path not in ("/v1/me", "/v1/knowledge-bases"):
            assert op["x-required-scopes"] in (["query"], ["ingest"]), (method, path)
            assert "401" in op["responses"] and "403" in op["responses"], (method, path)


def test_swagger_ui_is_served_from_the_image(api):
    page = api.get("/docs")
    assert page.status_code == 200
    assert "/static/dist/swagger-ui/swagger-ui-bundle.js" in page.text and "/openapi.json" in page.text
    assert "cdn.jsdelivr.net" not in page.text and "fastapi.tiangolo.com" not in page.text
    for asset in ("swagger-ui-bundle.js", "swagger-ui.css", "favicon-32x32.png"):
        assert api.get(f"/static/dist/swagger-ui/{asset}").status_code == 200, asset


def test_the_bearer_header_still_authenticates(api):
    assert api.get("/v1/me", headers={"Authorization": "Bearer rag_not-a-real-key"}).json()["detail"] == \
        "Invalid, expired or revoked API key"
    assert api.get("/v1/me", headers={"Authorization": "bearer rag_not-a-real-key"}).status_code == 401
    assert api.get("/v1/me").json()["detail"].startswith("Sign in, or send an API key")


def test_console_links_to_the_api_docs():
    with TestClient(console_app) as console:
        console.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        page = console.get("/api-keys").text
    assert f'href="{API_URL}/docs" target="_blank" rel="noopener"' in page    # the sidebar's "API docs"
    assert f'{API_URL}/openapi.json' in page


def test_the_description_points_ai_tools_to_mcp(schema):
    """Change 0026: MCP isn't an OpenAPI endpoint, so the description names it and its tools."""
    text = schema["info"]["description"]
    for part in ("/mcp", "list_knowledge_bases", "search", "ask", "query"):
        assert part in text, part
    assert "/mcp" not in schema["paths"]


def test_saved_filters_are_documented_with_the_query_scope(schema):
    """Change 0027: the filter endpoints and the filter, folders and tags fields."""
    for path, method in (("/v1/filters", "get"), ("/v1/filters", "post"), ("/v1/filters/{filter_id}", "put"),
                         ("/v1/filters/{filter_id}", "delete"), ("/v1/knowledge-bases/{knowledge_base}/folders", "get")):
        op = schema["paths"][path][method]
        assert op["tags"] == ["Saved filters"] and "query" in str(op.get("x-required-scopes")), (path, method)
    for model in ("ChatRequest", "SearchRequest"):
        props = schema["components"]["schemas"][model]["properties"]
        assert {"filter", "folders", "tags"} <= set(props), model
    assert "Saved filters" in schema["info"]["description"]


def test_a2ui_is_documented(schema):
    """Change 0040: the format field, the actions endpoint (query scope) and a description section."""
    assert "a2ui" in schema["components"]["schemas"]["ChatRequest"]["properties"]["format"]["enum"]
    op = schema["paths"]["/v1/a2ui/actions"]["post"]
    assert op["tags"] == ["A2UI"] and "query" in str(op) and "open_source" in op["description"]
    text = schema["info"]["description"]
    for part in ("A2UI", "1.0", "basic catalog", "/v1/a2ui/actions", "conversation_id"):
        assert part in text, part
