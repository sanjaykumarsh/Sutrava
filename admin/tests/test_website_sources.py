"""Change 0028: website sources, and permission keys that differ only in case.

The crawl tests use a small web site served from this test process on 127.0.0.1 (never the internet). Everything
written to the test knowledge base is removed afterwards.
"""
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from app import cache, db
from app.api import app as api_app
from app.main import app as console_app

KB_ID = "00000000-0000-0000-0000-0000000000b1"
TENANT = "00000000-0000-0000-0000-000000000001"
SFX = uuid.uuid4().hex[:6]
GROUP = f"group:Webteam-{SFX}"          # mixed case on purpose: "group:webteam-…" is a case typo of it


@pytest.fixture(scope="module")
def console():
    db.one("INSERT INTO rag.principals (tenant_id, kind, key) VALUES (%s, 'group', %s) RETURNING 1", (TENANT, GROUP))
    with TestClient(console_app) as client:
        client.post("/login", data={"username": os.environ["ADMIN_USER"], "password": os.environ["ADMIN_PASSWORD"]})
        page = client.post("/api-keys", data={"name": f"web test {SFX}", "principal_key": "user:admin",
                                              "scopes": ["query", "ingest"]}).text
        client.key = page.split('user-select: all">', 1)[1].split("<", 1)[0].strip()
        yield client
    with db.tx() as conn:
        conn.execute("DELETE FROM rag.api_keys WHERE name = %s", (f"web test {SFX}",))
        conn.execute("DELETE FROM rag.documents WHERE external_id LIKE %s", (f"%{SFX}%",))
        conn.execute("DELETE FROM rag.sources WHERE name LIKE %s", (f"% {SFX}",))
        conn.execute("DELETE FROM rag.principals WHERE key = %s", (GROUP,))
    cache.r.delete(f"rag:ratelimit:{TENANT}:user:admin")


def _doc_id(console):
    """A document of the test knowledge base to change permissions on (uploaded once)."""
    row = db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (f"acl-{SFX}.md",))
    if row:
        return row["id"]
    console.post(f"/kbs/{KB_ID}/upload", files={"files": (f"acl-{SFX}.md", b"# Acl\n\nA test page.")},
                 data={"acl": "public", "classification": "internal"})
    return db.one("SELECT id::text FROM rag.documents WHERE external_id = %s", (f"acl-{SFX}.md",))["id"]


# --------------------------------------------------------------------------- Task 1: permission keys

def test_case_typos_are_refused_everywhere(console):
    lower = GROUP.lower()
    # adding a source
    r = console.post(f"/kbs/{KB_ID}/sources", data={"kind": "upload", "name": f"typo {SFX}", "default_acl": "Public"})
    assert "Did you mean &#39;public&#39;?" in r.text or "Did you mean 'public'?" in r.text
    assert not db.one("SELECT 1 FROM rag.sources WHERE name = %s", (f"typo {SFX}",))
    r = console.post(f"/kbs/{KB_ID}/sources", data={"kind": "upload", "name": f"typo {SFX}", "default_acl": lower})
    assert "Did you mean" in r.text and GROUP in r.text
    assert not db.one("SELECT 1 FROM rag.sources WHERE name = %s", (f"typo {SFX}",))
    # editing a source's permissions
    src = db.one("SELECT id::text FROM rag.sources WHERE knowledge_base_id = %s AND kind = 'upload' LIMIT 1", (KB_ID,))
    before = db.one("SELECT default_acl FROM rag.sources WHERE id = %s", (src["id"],))["default_acl"]
    r = console.post(f"/sources/{src['id']}/acl", data={"default_acl": "Public"})
    assert "Did you mean" in r.text
    assert db.one("SELECT default_acl FROM rag.sources WHERE id = %s", (src["id"],))["default_acl"] == before
    # a document's permissions, and the bulk edit
    doc = _doc_id(console)
    r = console.post(f"/documents/{doc}/acl", data={"acl": "PUBLIC"})
    assert "Did you mean" in r.text
    assert db.one("SELECT acl FROM rag.documents WHERE id = %s", (doc,))["acl"] == ["public"]
    r = console.post(f"/kbs/{KB_ID}/permissions", data={"mode": "add", "keys": lower, "target": "ticked",
                                                        "document_ids": [doc]})
    assert "Did you mean" in r.text
    assert db.one("SELECT acl FROM rag.documents WHERE id = %s", (doc,))["acl"] == ["public"]
    # a console upload
    r = console.post(f"/kbs/{KB_ID}/upload", files={"files": (f"typo-{SFX}.md", b"# T\n\nx")},
                     data={"acl": "Public", "classification": "internal"})
    assert "Did you mean" in r.text
    assert not db.one("SELECT 1 FROM rag.documents WHERE external_id = %s", (f"typo-{SFX}.md",))
    # the REST upload API
    with TestClient(api_app) as api:
        r = api.post("/v1/documents", data={"knowledge_base": "default", "acl": "Public"},
                     files={"files": (f"typo-api-{SFX}.md", b"# T\n\nx")},
                     headers={"Authorization": f"Bearer {console.key}"})
    assert r.status_code == 422 and "Did you mean 'public'?" in r.text
    assert not db.one("SELECT 1 FROM rag.documents WHERE external_id = %s", (f"typo-api-{SFX}.md",))


def test_unknown_new_keys_still_only_warn(console):
    r = console.post(f"/kbs/{KB_ID}/sources", data={"kind": "upload", "name": f"ahead {SFX}",
                                                    "default_acl": f"group:not-yet-{SFX}"})
    assert "Did you mean" not in r.text
    assert db.one("SELECT 1 FROM rag.sources WHERE name = %s", (f"ahead {SFX}",))


def test_security_page_suggests_the_right_spelling(console):
    with db.tx() as conn:   # an existing typo, as saved before this change
        conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name, default_acl)
                        VALUES (%s, %s, 'upload', %s, %s)""", (TENANT, KB_ID, f"old typo {SFX}", [GROUP.lower()]))
    page = console.get("/security").text
    row = page.split(f"<code>{GROUP.lower()}</code>", 1)[1].split("</tr>", 1)[0]
    assert GROUP in row


def test_permissions_are_picked_from_a_list_not_typed(console):
    """Change 0028 (owner's request): every permission field is a dropdown of real keys, so typos can't happen."""
    page = console.get(f"/kbs/{KB_ID}").text
    for name in ("acl", "default_acl", "keys"):
        assert f'<input name="{name}" ' not in page and f'<input name="{name}">' not in page, name
    assert page.count('class="acl-picker"') >= 3
    assert f'value="{GROUP}"' in page and 'value="public"' in page
    doc = console.get(f"/documents/{_doc_id(console)}").text
    assert 'class="acl-picker"' in doc and '<input name="acl" value=' not in doc


# --------------------------------------------------------------------------- Task 3: the crawler and the worker

from psycopg.types.json import Jsonb            # noqa: E402

from app import crawl, worker                  # noqa: E402
from app.webfetch import Fetcher                # noqa: E402
from web_test_site import TestSite              # noqa: E402

LOCAL = frozenset({"127.0.0.1"})
MENU = "<nav><a href='/'>Home</a> <a href='/events'>Events</a> <a href='/about/'>About us</a> Menutext</nav>"
FOOT = "<footer>Footertext copyright</footer>"
BODY = ("Members gather every Sunday morning for prayers, followed by a shared lunch in the main hall. "
        "Volunteers prepare the food on Saturday evening and clean up afterwards. ")


def html(title, body, links=""):
    return (f"<html><head><title>{title}</title></head><body>{MENU}<main><h1>{title}</h1>"
            f"<p>{body * 2}</p>{links}</main>{FOOT}</body></html>")


def build_site(s: TestSite):
    s.page("/", html("Home page", BODY, "<a href='/events'>Events</a> <a href='/about/'>About</a> "
                     "<a href='https://other.example.org/x'>Other</a> <a href='/search?q=1'>Search</a> "
                     "<a href='/video.mp4'>Video</a> <a href='/files/rules.pdf'>Rules</a> "
                     "<a href='/private/x'>P</a> <a href='#top'>Top</a> <a href='/thin'>Thin</a>"), ETag='"h1"')
    s.page("/events", html("Events", "Harvest dinner on the first Saturday of November. " + BODY), ETag='"e1"')
    s.page("/about/", html("About us", "The society was founded by families in the area. " + BODY))
    s.page("/thin", "<html><body><p>Hi</p></body></html>")
    s.page("/private/x", html("Private", BODY))
    s.page("/from-sitemap", html("Sitemap only", "A page only the sitemap lists. " + BODY))
    s.file("/files/rules.pdf", b"%PDF-1.4 test", "application/pdf")
    s.file("/video.mp4", b"x", "video/mp4")
    s.file("/robots.txt", b"User-agent: *\nDisallow: /private/\n", "text/plain")
    s.file("/sitemap.xml", f"<urlset><url><loc>http://127.0.0.1:{s.port}/from-sitemap</loc></url></urlset>".encode(),
           "application/xml")


@pytest.fixture
def test_site():
    with TestSite() as s:
        build_site(s)
        yield s


def run_crawl(s: TestSite, known=None, **config):
    st = crawl.settings({"start_url": s.url("/"), **config})
    return crawl.crawl(st["start_url"], st, Fetcher(allow=LOCAL), known or {}, sleep=lambda _: None)


def test_settings_are_checked_and_filled_in():
    st = crawl.settings({"start_url": "https://Example.org"})
    assert st == {"start_url": "https://example.org/", "max_pages": 200, "delay_seconds": 1.0,
                  "interval_minutes": 1440, "classification": "internal"}
    for bad in ({}, {"start_url": "ftp://x.org/"}, {"start_url": "https://x.org/?a=1"},
                {"start_url": "https://x.org", "max_pages": 5000}, {"start_url": "https://x.org", "max_pages": "lots"},
                {"start_url": "https://x.org", "classification": "secret"}):
        with pytest.raises(ValueError):
            crawl.settings(bad)


def test_paths_name_documents_by_site_and_page():
    assert crawl.path_for("https://www.example.org/") == "example.org/index.md"
    assert crawl.path_for("https://example.org/events") == "example.org/events.md"
    assert crawl.path_for("http://example.org/about/") == "example.org/about.md"
    assert crawl.path_for("https://example.org/files/rules.pdf") == "example.org/files/rules.pdf"


def test_main_text_leaves_out_menu_and_footer():
    text, title = crawl.main_text(html("Events", "Harvest dinner on Saturday. " + BODY).encode(), "https://example.org/e")
    assert title == "Events" and "Harvest dinner" in text
    assert "Menutext" not in text and "Footertext" not in text
    assert crawl.main_text(b"<html><body><p>Hi</p></body></html>", "https://example.org/")[0] is None


def test_crawl_stays_on_site_and_obeys_robots_and_sitemap(test_site):
    r = run_crawl(test_site)
    paths = {p.path for p in r.pages}
    assert paths == {"127.0.0.1/index.md", "127.0.0.1/events.md", "127.0.0.1/about.md",
                     "127.0.0.1/from-sitemap.md", "127.0.0.1/files/rules.pdf"}
    assert not any(h.startswith(("/private", "/search", "/video.mp4")) for h in test_site.hits)
    assert r.healthy and r.counts["skipped"] >= 1                      # /thin has too little text
    rules = next(p for p in r.pages if p.path.endswith(".pdf"))
    assert rules.content.startswith(b"%PDF") and rules.url == test_site.url("/files/rules.pdf")
    events = next(p for p in r.pages if p.path.endswith("events.md"))
    assert events.title == "Events" and b"Menutext" not in events.content and events.etag == '"e1"'


def test_url_variants_are_one_document(test_site):
    test_site.page("/", html("Home page", BODY, "<a href='/events'>a</a> <a href='/events/'>b</a> "
                             f"<a href='http://127.0.0.1:{test_site.port}/events#x'>c</a>"))
    r = run_crawl(test_site)
    assert [p.path for p in r.pages].count("127.0.0.1/events.md") == 1


def test_max_pages_stops_the_crawl_and_marks_it_incomplete(test_site):
    r = run_crawl(test_site, max_pages=2)
    assert len(r.pages) <= 2 and not r.healthy and "limit" in r.reason


def test_unchanged_documents_are_not_downloaded_again(test_site):
    """Documents are asked "changed since?"; HTML pages are always read so their links are followed."""
    test_site.file("/files/rules.pdf", b"%PDF-1.4 test", "application/pdf", ETag='"p1"')
    r = run_crawl(test_site, known={"127.0.0.1/files/rules.pdf": {"etag": '"p1"', "last_modified": None,
                                                                  "url": test_site.url("/files/rules.pdf")},
                                    "127.0.0.1/events.md": {"etag": '"e1"', "last_modified": None}})
    rules = next(p for p in r.pages if p.path == "127.0.0.1/files/rules.pdf")
    events = next(p for p in r.pages if p.path == "127.0.0.1/events.md")
    assert rules.unchanged and rules.content == b""
    assert not events.unchanged and b"Harvest" in events.content


def test_gone_pages_are_reported(test_site):
    r = run_crawl(test_site, known={"127.0.0.1/old.md": {"etag": None, "last_modified": None,
                                                         "url": test_site.url("/old")}})
    assert "127.0.0.1/old.md" in r.gone


def test_a_site_that_fails_after_the_first_page_is_unhealthy(test_site):
    for path in ("/events", "/about/", "/from-sitemap", "/files/rules.pdf"):
        test_site.routes[path] = (500, {"Content-Type": "text/html"}, b"down")
    r = run_crawl(test_site)
    assert not r.healthy and "failed" in r.reason


# ---- the worker: storing pages, re-syncing, removing

@pytest.fixture
def kb_source(test_site, monkeypatch):
    monkeypatch.setattr(crawl, "TEST_ALLOW", LOCAL)
    monkeypatch.setattr(crawl, "SLEEP", lambda _: None)
    src = db.one("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name, default_acl, config)
                    VALUES (%s, %s, 'web', %s, '{public}', %s) RETURNING id::text AS id""",
                 (TENANT, KB_ID, f"site {SFX}", Jsonb({"start_url": test_site.url("/")})))
    job = {"id": None, "tenant_id": TENANT, "source_id": src["id"]}
    yield src, job
    with db.tx() as conn:
        conn.execute("""DELETE FROM rag.ingestion_jobs WHERE document_id IN
                        (SELECT id FROM rag.documents WHERE source_id = %s)""", (src["id"],))
        conn.execute("DELETE FROM rag.documents WHERE source_id = %s", (src["id"],))
        conn.execute("DELETE FROM rag.sources WHERE id = %s", (src["id"],))


def load(src):
    return db.one("SELECT *, id::text AS id, knowledge_base_id::text AS kb_id FROM rag.sources WHERE id = %s",
                  (src["id"],))


def docs_of(src) -> dict:
    return {r["external_id"]: r for r in db.all_rows(
        "SELECT external_id, status, title, metadata, acl, classification FROM rag.documents WHERE source_id = %s",
        (src["id"],))}


def test_sync_stores_pages_as_documents(test_site, kb_source):
    src, job = kb_source
    out = worker.sync_website(job, load(src))
    docs = docs_of(src)
    assert out["stored"] == 5 and out["healthy"] is True
    ev = docs["127.0.0.1/events.md"]
    assert ev["title"] == "Events" and ev["metadata"]["url"] == test_site.url("/events")
    assert ev["acl"] == ["public"] and ev["classification"] == "internal"
    cursor = db.one("SELECT sync_cursor, last_synced_at FROM rag.sources WHERE id = %s", (src["id"],))
    assert cursor["sync_cursor"]["site"] == "127.0.0.1" and cursor["last_synced_at"]


def test_second_sync_skips_unchanged_reindexes_changed_removes_gone(test_site, kb_source):
    src, job = kb_source
    worker.sync_website(job, load(src))
    test_site.page("/about/", html("About us", "The society was founded in 1999 by families. " + BODY))
    del test_site.routes["/from-sitemap"]                                          # vanished: 404 now
    out = worker.sync_website(job, load(src))
    docs = docs_of(src)
    assert out["unchanged"] >= 1 and out["stored"] == 1 and out["deleted"] == 1
    assert docs["127.0.0.1/from-sitemap.md"]["status"] == "deleted"
    assert docs["127.0.0.1/events.md"]["status"] != "deleted"


def test_unhealthy_crawl_removes_nothing(test_site, kb_source):
    src, job = kb_source
    worker.sync_website(job, load(src))
    test_site.page("/", html("Home page", BODY, ""))                               # no links any more ...
    test_site.file("/sitemap.xml", b"<urlset></urlset>", "application/xml")
    test_site.routes["/robots.txt"] = (500, {"Content-Type": "text/plain"}, b"oops")   # ... and robots.txt fails
    out = worker.sync_website(job, load(src))
    assert out["healthy"] is False and out["deleted"] == 0
    assert all(d["status"] != "deleted" for d in docs_of(src).values())


def test_pages_no_longer_linked_are_removed_after_a_healthy_crawl(test_site, kb_source):
    src, job = kb_source
    worker.sync_website(job, load(src))
    test_site.file("/sitemap.xml", b"<urlset></urlset>", "application/xml")   # still there, but nothing links it
    out = worker.sync_website(job, load(src))
    assert out["healthy"] is True and docs_of(src)["127.0.0.1/from-sitemap.md"]["status"] == "deleted"
    assert docs_of(src)["127.0.0.1/about.md"]["status"] != "deleted"


def test_scheduler_queues_web_sources_daily():
    class Rollback(Exception):
        pass
    seen = {}
    try:
        with db.tx() as conn:
            conn.execute("UPDATE rag.sources SET sync_mode = 'manual' WHERE sync_mode = 'scheduled'")
            for name, hours in (("recent", 2), ("due", 25)):
                conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name, sync_mode, config,
                                                         last_synced_at)
                                VALUES (%s, %s, 'web', %s, 'scheduled', '{"start_url": "https://example.org/"}',
                                        now() - make_interval(hours => %s))""", (TENANT, KB_ID, f"{name} {SFX}", hours))
            seen["queued"] = conn.execute("SELECT rag.queue_scheduled_syncs() AS n").fetchone()["n"]
            seen["names"] = [r["name"] for r in conn.execute(
                """SELECT s.name FROM rag.ingestion_jobs j JOIN rag.sources s ON s.id = j.source_id
                   WHERE s.name LIKE %s""", (f"% {SFX}",)).fetchall()]
            raise Rollback
    except Rollback:
        pass
    assert seen == {"queued": 1, "names": [f"due {SFX}"]}


# --------------------------------------------------------------------------- Task 4: the console

def test_adding_a_website_source_checks_its_settings(console):
    def add(name, config):
        return console.post(f"/kbs/{KB_ID}/sources", data={"kind": "web", "name": f"{name} {SFX}",
                                                           "default_acl": "public", "config": config})
    for bad in ('{"start_url": "ftp://x.org/"}', '{"start_url": "https://x.org", "max_pages": 5000}', "{}"):
        r = add("badweb", bad)
        assert "start_url" in r.text or "max_pages" in r.text
        assert not db.one("SELECT 1 FROM rag.sources WHERE name = %s", (f"badweb {SFX}",))
    add("goodweb", '{"start_url": "https://Example.org"}')
    cfg = db.one("SELECT config FROM rag.sources WHERE name = %s", (f"goodweb {SFX}",))["config"]
    assert cfg == {"start_url": "https://example.org/", "max_pages": 200, "delay_seconds": 1.0,
                   "interval_minutes": 1440, "classification": "internal"}


def test_a_website_source_can_be_switched_to_scheduled(console):
    console.post(f"/kbs/{KB_ID}/sources", data={"kind": "web", "name": f"sched {SFX}", "default_acl": "public",
                                                "config": '{"start_url": "https://example.org"}'})
    src = db.one("SELECT id::text FROM rag.sources WHERE name = %s", (f"sched {SFX}",))["id"]
    r = console.post(f"/sources/{src}/settings", data={"sync_mode": "scheduled",
                                                       "config": '{"start_url": "https://example.org", "max_pages": 9000}'})
    assert "max_pages" in r.text
    assert db.one("SELECT sync_mode FROM rag.sources WHERE id = %s", (src,))["sync_mode"] == "manual"
    console.post(f"/sources/{src}/settings", data={"sync_mode": "scheduled",
                                                   "config": '{"start_url": "https://example.org", "max_pages": 50}'})
    row = db.one("SELECT sync_mode, config FROM rag.sources WHERE id = %s", (src,))
    assert row["sync_mode"] == "scheduled" and row["config"]["max_pages"] == 50


def test_kb_page_shows_the_last_website_sync(console):
    with db.tx() as conn:
        conn.execute("""INSERT INTO rag.sources (tenant_id, knowledge_base_id, kind, name, default_acl, config,
                                                 sync_cursor, last_synced_at)
                        VALUES (%s, %s, 'web', %s, '{public}', '{"start_url": "https://example.org/"}', %s, now())""",
                     (TENANT, KB_ID, f"shown {SFX}", Jsonb({"stored": 7, "unchanged": 3, "deleted": 1, "failed": 0,
                                                            "read": 10, "site": "example.org", "healthy": False,
                                                            "reason": "stopped at the page limit (10)"})))
    page = console.get(f"/kbs/{KB_ID}").text
    row = page.split(f"shown {SFX}", 1)[1].split("</tr>", 1)[0]
    assert "example.org" in row and "7 new/changed" in row and "stopped at the page limit" in row


def test_document_page_links_to_the_web_page(console):
    doc = _doc_id(console)
    db.one("""UPDATE rag.documents SET metadata = metadata || '{"url": "https://example.org/events"}'
              WHERE id = %s RETURNING 1""", (doc,))
    assert 'href="https://example.org/events"' in console.get(f"/documents/{doc}").text


def test_help_explains_website_sources(console):
    guide = console.get("/help/admin-guide").text
    for part in ("Website sources", "robots.txt", "start_url", "max_pages", "once a day", "private"):
        assert part in guide, part


# --------------------------------------------------------------------------- final review fixes

def test_start_redirect_to_another_site_reads_nothing(test_site):
    """#1: the start page now leads to another site (a maintenance page elsewhere): nothing is read or removed."""
    test_site.redirect("/", f"http://localhost:{test_site.port}/events")
    r = run_crawl(test_site)
    assert r.pages == [] and not r.healthy and "another site" in r.reason


def test_a_failing_hub_page_doesnt_remove_the_pages_behind_it(test_site, kb_source):
    """#2: a page reachable only through a hub that failed once must survive the sync."""
    src, job = kb_source
    test_site.page("/", html("Home page", BODY, "<a href='/events'>E</a> <a href='/hub'>Hub</a>"))
    test_site.page("/hub", html("Hub", BODY, "<a href='/deep'>Deep</a>"))
    test_site.page("/deep", html("Deep page", "Only the hub links here. " + BODY))
    worker.sync_website(job, load(src))
    assert docs_of(src)["127.0.0.1/deep.md"]["status"] != "deleted"
    test_site.routes["/hub"] = (503, {"Content-Type": "text/html"}, b"busy")
    worker.sync_website(job, load(src))
    assert docs_of(src)["127.0.0.1/deep.md"]["status"] != "deleted"


def test_a_site_wide_404_removes_nothing(test_site, kb_source):
    """Raised to Important at review: a night of 404s everywhere must not empty the knowledge base."""
    src, job = kb_source
    worker.sync_website(job, load(src))
    for path in ("/events", "/about/", "/from-sitemap", "/files/rules.pdf"):
        del test_site.routes[path]
    out = worker.sync_website(job, load(src))
    assert out["deleted"] == 0 and out["healthy"] is False
    assert all(d["status"] != "deleted" for d in docs_of(src).values())


def test_unreadable_robots_still_stores_the_start_page(test_site):
    """#3: robots.txt fails: only the start page is read, nothing more, and the crawl isn't healthy."""
    test_site.routes["/robots.txt"] = (500, {"Content-Type": "text/plain"}, b"oops")
    r = run_crawl(test_site)
    assert [p.path for p in r.pages] == ["127.0.0.1/index.md"] and not r.healthy


def test_thin_page_trap_stops_at_the_request_limit(test_site):
    """#4: endless pages with too little text don't count as stored pages, but they count as requests."""
    test_site.page("/", html("Home page", BODY, "<a href='/t0'>t</a>"))
    for i in range(400):
        test_site.page(f"/t{i}", f"<html><body><a href='/t{i + 1}'>next</a></body></html>")
    r = run_crawl(test_site, max_pages=5)
    assert len(test_site.hits) <= 3 * 5 + 30 and not r.healthy and "limit" in r.reason


def test_the_crawl_reports_progress(test_site):
    """#4: a long crawl keeps its job alive (the heartbeat), so another worker doesn't start it again."""
    beats = []
    st = crawl.settings({"start_url": test_site.url("/")})
    crawl.crawl(st["start_url"], st, Fetcher(allow=LOCAL), {}, sleep=lambda _: None, heartbeat=lambda: beats.append(1))
    assert beats


def test_pages_are_handed_over_as_they_are_read(test_site):
    """#6: documents aren't all held in memory until the crawl ends."""
    got = []
    st = crawl.settings({"start_url": test_site.url("/")})
    r = crawl.crawl(st["start_url"], st, Fetcher(allow=LOCAL), {}, sleep=lambda _: None, on_page=got.append)
    assert len(got) == 5 and any(p.content for p in got)
    assert all(p.content == b"" for p in r.pages)


def test_an_odd_link_doesnt_stop_the_sync(test_site, kb_source):
    """Raised to Important at review: one unusual link must not make the whole site unsyncable."""
    src, job = kb_source
    test_site.page("/", html("Home page", BODY, "<a href='/events'>E</a> <a href='/" + "a" * 70_000 + "'>long</a>"))
    out = worker.sync_website(job, load(src))
    assert out["stored"] >= 2 and "127.0.0.1/events.md" in docs_of(src)


def test_a_bad_interval_is_refused_and_doesnt_stop_the_scheduler(console):
    """#7: interval_minutes must be a whole number, and one bad value must not stop every tenant's syncs."""
    console.post(f"/kbs/{KB_ID}/sources", data={"kind": "filesystem", "name": f"folder {SFX}", "default_acl": "public",
                                                "config": '{"path": "x"}'})
    src = db.one("SELECT id::text FROM rag.sources WHERE name = %s", (f"folder {SFX}",))["id"]
    r = console.post(f"/sources/{src}/settings", data={"sync_mode": "scheduled",
                                                       "config": '{"path": "x", "interval_minutes": "60.5"}'})
    assert "interval_minutes" in r.text
    assert db.one("SELECT config FROM rag.sources WHERE id = %s", (src,))["config"] == {"path": "x"}

    class Rollback(Exception):
        pass
    try:
        with db.tx() as conn:
            conn.execute("""UPDATE rag.sources SET sync_mode = 'scheduled', config = '{"interval_minutes": "soon"}',
                            last_synced_at = NULL WHERE id = %s""", (src,))
            conn.execute("SELECT rag.queue_scheduled_syncs()")       # must not raise
            raise Rollback
    except Rollback:
        pass


# --------------------------------------------------------------------------- change 0029: page titles

def test_a_page_titled_with_the_site_name_gets_its_main_heading():
    # like the real site: the page title is the site's name, the event name is the first heading (an h2)
    page = ("<html><head><title>EXAMPLE SOCIETY</title><meta property='og:site_name' content='Example Society Inc'>"
            "</head><body><main><h2>Lantern Evening</h2><p>" + BODY * 2 + "</p></main></body></html>").encode()
    text, title = crawl.main_text(page, "https://examplesociety.org/event/Lantern_Evening/6a3a7456b9abecb47f3f41b2")
    assert title == "Lantern Evening"
    own = html("Events", "Harvest dinner on Saturday. " + BODY).encode()
    assert crawl.main_text(own, "https://example.org/events")[1] == "Events"


# --------------------------------------------------------------------------- change 0031: website hardening

def test_a_redirected_page_is_named_by_where_it_landed(test_site):
    test_site.page("/", html("Home page", BODY, "<a href='/old-name'>old</a> <a href='/new-name'>new</a>"))
    test_site.redirect("/old-name", "/new-name")
    test_site.page("/new-name", html("New name", "Moved here last spring. " + BODY))
    r = run_crawl(test_site)
    paths = [p.path for p in r.pages]
    assert "127.0.0.1/new-name.md" in paths and "127.0.0.1/old-name.md" not in paths
    assert paths.count("127.0.0.1/new-name.md") == 1


def test_another_port_is_another_site(test_site):
    other = test_site.port + 1 if test_site.port < 65000 else test_site.port - 1
    test_site.page("/", html("Home page", BODY, f"<a href='http://127.0.0.1:{other}/x'>elsewhere</a>"))
    r = run_crawl(test_site)
    assert r.counts["failed"] == 0 and not any(str(other) in p for p in r.problems)


def test_sitemap_indexes_are_followed(test_site):
    test_site.file("/sitemap.xml", f"<sitemapindex><sitemap><loc>http://127.0.0.1:{test_site.port}/sm2.xml</loc>"
                                   "</sitemap></sitemapindex>".encode(), "application/xml")
    test_site.file("/sm2.xml", f"<urlset><url><loc>http://127.0.0.1:{test_site.port}/only-in-sm2</loc></url></urlset>".encode(),
                   "application/xml")
    test_site.page("/only-in-sm2", html("Deep sitemap page", "Only the second sitemap lists it. " + BODY))
    r = run_crawl(test_site)
    assert "127.0.0.1/only-in-sm2.md" in {p.path for p in r.pages}


def test_crawl_delay_is_honoured_and_capped(test_site):
    waits = []
    test_site.file("/robots.txt", b"User-agent: *\nCrawl-delay: 3\nDisallow: /private/\n", "text/plain")
    st = crawl.settings({"start_url": test_site.url("/")})
    crawl.crawl(st["start_url"], st, Fetcher(allow=LOCAL), {}, sleep=waits.append)
    assert waits and max(waits) == 3
    waits.clear()
    test_site.file("/robots.txt", b"User-agent: *\nCrawl-delay: 600\n", "text/plain")
    crawl.crawl(st["start_url"], st, Fetcher(allow=LOCAL), {}, sleep=waits.append)
    assert max(waits) == crawl.MAX_CRAWL_DELAY


def test_a_redirected_document_with_a_stored_tag_is_read_again(test_site):
    """Review #1: the stored 'changed since?' tag belongs to the final address; asking the old address with it would
    get 'not modified' from the new one and store nothing under the new name."""
    test_site.page("/", html("Home page", BODY, "<a href='/files/old.pdf'>rules</a>"))
    test_site.redirect("/files/old.pdf", "/files/new.pdf")
    test_site.file("/files/new.pdf", b"%PDF-1.4 rules", "application/pdf", ETag='"p1"')
    known = {"127.0.0.1/files/old.pdf": {"etag": '"p1"', "last_modified": None, "url": test_site.url("/files/new.pdf")}}
    r = run_crawl(test_site, known=known)
    new = next(p for p in r.pages if p.path == "127.0.0.1/files/new.pdf")
    assert not new.unchanged and new.content.startswith(b"%PDF")


def test_a_redirecting_link_is_fetched_once(test_site):
    """Review #2: a menu link that redirects must not be fetched again from every page that has it."""
    test_site.page("/", html("Home page", BODY, "<a href='/a'>a</a> <a href='/b'>b</a> <a href='/c'>c</a>"))
    for p in ("/a", "/b", "/c"):
        test_site.page(p, html(f"Page {p}", BODY, "<a href='/home'>home</a>"))
    test_site.redirect("/home", "/")
    run_crawl(test_site)
    assert test_site.hits.count("/home") == 1


def test_an_odd_crawl_delay_doesnt_stop_the_sync(test_site):
    """Raised at review: robotparser raises on some Crawl-delay values ('²' passes isdigit but not int)."""
    test_site.file("/robots.txt", "User-agent: *\nCrawl-delay: ²\n".encode(), "text/plain")
    r = run_crawl(test_site)
    assert "127.0.0.1/index.md" in {p.path for p in r.pages}
