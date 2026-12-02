"""Change 0033: 3D charts (three.js). The SVG stays as the fallback; the figure carries the points as JSON."""
import html
import json
import os
import re
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.console.common import templates
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def authed(client):
    r = client.post("/login", data={"username": os.environ["ADMIN_USER"],
                                    "password": os.environ["ADMIN_PASSWORD"]}, follow_redirects=False)
    assert r.status_code == 303
    return client


def test_three_is_served_from_the_console(client):
    for name in ("three.module.js", "three.core.js"):
        r = client.get(f"/static/dist/{name}")
        assert r.status_code == 200, name
        assert "javascript" in r.headers["content-type"]


def _charts():
    return templates.env.get_template("_charts.html").module


def _points(out: str) -> list:
    m = re.search(r"data-chart3d='([^']*)'", out)
    assert m, out
    return json.loads(html.unescape(m.group(1)))


def test_bars_emits_points_for_3d():
    series = [{"date": date(2026, 11, d), "questions": n} for d, n in ((1, 2), (2, 0), (3, 5))]
    out = str(_charts().bars(series, "questions", "Questions"))
    assert _points(out) == [{"label": "01 Nov", "value": 2.0}, {"label": "02 Nov", "value": 0.0},
                            {"label": "03 Nov", "value": 5.0}]
    assert "<svg" in out and 'data-label="Questions"' in out and "/static/dist/charts3d.js" in out


def test_bars_all_zero_series_emits_zero_values():
    series = [{"date": date(2026, 11, d), "cost": 0} for d in (1, 2)]
    out = str(_charts().bars(series, "cost", "Cost ($)"))
    assert [p["value"] for p in _points(out)] == [0.0, 0.0]
    assert "nan" not in out.lower()


def test_cat_bars_escapes_labels():
    out = str(_charts().cat_bars([{"label": "a'\"<b>", "value": 3}, {"label": "done", "value": 0}], "Jobs"))
    assert _points(out) == [{"label": "a'\"<b>", "value": 3.0, "tone": "other"},
                            {"label": "done", "value": 0.0, "tone": "good"}]
    assert "<b>" not in out and "<svg" in out and "total 3" in out


def test_dashboard_shows_job_and_document_charts(authed):
    page = authed.get("/").text
    assert 'aria-label="Ingestion jobs' in page and "/static/dist/charts3d.js" in page


def test_charts3d_module_is_served(client):
    r = client.get("/static/dist/charts3d.js")
    assert r.status_code == 200 and "./three.module.js" in r.text


def _text(out: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", out)))


def test_bars_has_a_title_bar_with_key_figures():
    series = [{"date": date(2026, 11, d), "questions": n} for d, n in ((1, 2), (2, 0), (3, 5))]
    out = str(_charts().bars(series, "questions", "Questions", hue="aqua"))
    text = _text(out)
    assert "Questions per day" in text and "last 3 days" in text
    assert "total 7" in text and "busiest 5 on 03 Nov" in text and "latest 5" in text
    assert 'data-hue="aqua"' in out and "Drag to turn" in out


def test_status_charts_colour_by_status_with_a_legend():
    items = [{"label": s, "value": n} for s, n in
             (("Queued", 1), ("Running", 2), ("Succeeded", 3), ("Failed", 4), ("Cancelled", 5), ("archived", 6))]
    out = str(_charts().cat_bars(items, "Ingestion jobs"))
    assert [p["tone"] for p in _points(out)] == ["info", "warn", "good", "bad", "muted", "other"]
    assert 'class="chart-legend"' in out and "tone-bad" in out and "total 21" in _text(out)


def test_the_console_is_branded_sutrava(client):
    page = client.get("/login").text
    assert "Sign in to Sutrava" in page and 'class="brand-logo"' in page and "/static/dist/sutrava.svg" in page
    assert client.get("/static/dist/sutrava.svg").status_code == 200


def test_the_sidebar_says_what_stays_local(client):
    # the console listens on 127.0.0.1 only; public/internal documents still use cloud models, so the footer
    # must not claim that everything stays on this machine
    page = client.get("/help").text
    assert "Reachable from this computer only." in page and "Confidential files never leave it." in page
    assert "Runs on this machine only" not in page


def test_the_sidebar_says_so_when_the_console_is_published(client, monkeypatch):
    from app.console.common import templates
    monkeypatch.setitem(templates.env.globals, "CONSOLE_LOCAL", False)
    page = client.get("/help").text
    assert "Reachable from other computers." in page and "Reachable from this computer only." not in page


def test_public_api_url_and_loopback(monkeypatch):
    from app.utility import is_loopback, public_api_url
    monkeypatch.delenv("PUBLIC_API_URL", raising=False)
    monkeypatch.setenv("API_PORT", "5530")
    assert public_api_url() == "http://localhost:5530"
    monkeypatch.setenv("PUBLIC_API_URL", " https://rag.example.org/ ")
    assert public_api_url() == "https://rag.example.org"
    monkeypatch.setenv("PUBLIC_API_URL", "javascript:alert(1)")              # not an http(s) address: ignored
    assert public_api_url() == "http://localhost:5530"
    assert all(is_loopback(a) for a in ("127.0.0.1", "::1", "[::1]", "localhost", " LOCALHOST "))
    assert not any(is_loopback(a) for a in ("0.0.0.0", "192.168.1.20", "", "rag.example.org"))


def test_the_help_overview_names_the_licence(client):
    page = client.get("/help").text
    assert "Apache License 2.0" in page and "THIRD_PARTY_NOTICES.md" in page


def test_the_help_overview_plays_the_intro_video(client):
    page = client.get("/help").text
    assert 'src="/static/dist/sutrava-intro.webm"' in page and 'poster="/static/dist/sutrava-intro.jpg"' in page
    for name in ("sutrava-intro.webm", "sutrava-intro.jpg"):
        assert client.get(f"/static/dist/{name}").status_code == 200, name
