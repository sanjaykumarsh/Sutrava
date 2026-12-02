"""Help pages (change 0014): the console's Help section and the public user guide on the API.

Needs no worker and creates nothing, so it runs with the live stack up.
"""
import os

import pytest
from fastapi.testclient import TestClient

from app.api import app as api_app
from app.console.common import API_URL, HELP_PAGES
from app.main import app as console_app


@pytest.fixture(scope="module")
def console():
    with TestClient(console_app) as client:
        client.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        yield client


def test_every_help_page_renders_with_its_tabs(console):
    for slug, label in HELP_PAGES.items():
        url = "/help" if slug == "overview" else f"/help/{slug}"
        page = console.get(url)
        assert page.status_code == 200, url
        assert f"{label} · Help" in page.text, url                       # title
        assert f'aria-current="page">{label}</a>' in page.text, url      # the current tab
        for other in HELP_PAGES.values():
            assert f">{other}</a>" in page.text, (url, other)
    assert console.get("/help/no-such-page").status_code == 404


def test_help_is_in_the_sidebar_and_needs_an_admin(console):
    assert 'href="/help"' in console.get("/").text
    with TestClient(console_app) as anonymous:
        response = anonymous.get("/help/admin-guide", follow_redirects=False)
    assert response.status_code in (302, 303, 307, 401)


def test_architecture_page_draws_its_diagrams(console):
    page = console.get("/help/architecture").text
    assert page.count('<svg class="diagram"') == 5            # high-level view, data flow, components, ingestion, answering
    for part in ("High-level overview", "Privacy routing", "Measure and improve", "Data flow", "D8", "Spreadsheet tables", "Backups folder", "Components and technology", "granite4.2:3b", "Circuit breakers", "rag_tenant_admin", "PostgreSQL 17", "Worker", "Guard", "Searchable", "Rerank"):
        assert part in page, part


def test_user_guide_is_shared_by_the_console_and_the_api(console):
    in_console = console.get("/help/user-guide").text
    assert f'href="{API_URL}/chat"' in in_console and f"{API_URL}/help" in in_console
    with TestClient(api_app) as api:
        public = api.get("/help")          # no sign-in needed, like /chat
        chat = api.get("/chat").text
    assert public.status_code == 200 and "Using the chat" in public.text
    for heading in ("Sign in", "Ask a question", "Check the sources", "The wiki", "If something goes wrong"):
        assert heading in public.text and heading in in_console, heading
    assert 'href="/chat"' in public.text                              # back to chat
    assert 'href="/help"' in chat                                     # the chat page links to it


def test_api_help_explains_connecting_ai_tools_over_mcp(console):
    """Change 0026: setup for Claude Code, Cursor and Claude Desktop, and what MCP can see."""
    page = console.get("/help/api").text
    for part in ("Connect AI tools (MCP)", "claude mcp add --transport http", "mcp-remote", "claude_desktop_config.json",
                 "Cursor", "shared with everyone", "confidential", "query"):
        assert part in page, part
    assert "Available to AI tools over MCP" in console.get("/help/admin-guide").text
    assert "/mcp" in console.get("/help/architecture").text


def test_help_explains_saved_filters(console):
    """Change 0027: the user guide and the API help describe saved filters."""
    guide = console.get("/help/user-guide").text
    for part in ("Saved filters", "New filter", "Searched:", "subfolders"):
        assert part in guide, part
    api_help = console.get("/help/api").text
    for part in ("/v1/filters", "/folders", '"filter"', "folders", "tags"):
        assert part in api_help, part
    assert "saved filter" in console.get("/help/architecture").text.lower()


def test_api_help_explains_a2ui_answers(console):
    """Change 0040."""
    page = console.get("/help/api").text
    for part in ("Show answers as screens (A2UI)", '"format": "a2ui"', "/v1/a2ui/actions", "basic catalog", "query"):
        assert part in page, part
    assert "A2UI 1.0" in console.get("/help/architecture").text
