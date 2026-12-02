"""Reading one public website into a knowledge base (change 0028: website sources).

A `web` source names a start address. The crawl:
  * the site is the start address's host, with or without "www."; the start page may redirect within the site
    (http -> https, adding or dropping www.), but a start address that now leads to another site reads nothing;
  * reads robots.txt (and obeys it), the sitemap, then follows links breadth-first, on the site only;
  * reads HTML pages (main text only, via trafilatura: no menus, headers, footers) and same-site PDF, Word,
    PowerPoint and Excel files; skips query strings, other file types and pages with almost no text;
  * stops at max_pages, waits delay_seconds between requests, and never fetches non-public addresses (webfetch).

It returns what it found; the worker (worker.sync_website) stores pages like uploads and decides what to remove.
A crawl is "healthy" only if it could tell what the whole site holds: the start page loaded, the page limit wasn't
reached, under a fifth of the requests failed, and robots.txt was readable or absent. Only then are pages that are
no longer linked removed.
"""
from __future__ import annotations

import posixpath
import re
import time
import urllib.robotparser
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from . import ingest
from .webfetch import USER_AGENT, Fetcher, FetchFailed, FetchRefused, normalize, site_of

DEFAULTS = {"max_pages": 200, "delay_seconds": 1.0, "interval_minutes": 1440, "classification": "internal"}
MAX_PAGES = 2000
MIN_DELAY = 0.2
MIN_INTERVAL = 15
MAX_HTML_BYTES = 5 * 1024 * 1024
MIN_TEXT = 200
DOCUMENT_TYPES = {".pdf": "application/pdf",
                  ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                  ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                  ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}
PAGE_EXTENSIONS = {"", ".html", ".htm", ".php", ".asp", ".aspx", ".jsp", ".shtml"}
# Tests point the worker at a local test site on 127.0.0.1; production fetches public addresses only.
MAX_CRAWL_DELAY = 30                     # robots.txt Crawl-delay is honoured up to this many seconds (change 0031)
MAX_CHILD_SITEMAPS = 20                  # a sitemap index is followed one level down, to at most this many sitemaps
TEST_ALLOW: frozenset = frozenset()
SLEEP = time.sleep


@dataclass
class Page:
    path: str
    url: str
    title: str | None
    content: bytes
    content_type: str
    etag: str | None = None
    last_modified: str | None = None
    unchanged: bool = False


@dataclass
class CrawlResult:
    site: str = ""
    pages: list[Page] = field(default_factory=list)
    gone: set[str] = field(default_factory=set)
    seen: set[str] = field(default_factory=set)
    healthy: bool = False
    reason: str | None = None
    counts: dict = field(default_factory=lambda: {"read": 0, "unchanged": 0, "skipped": 0, "failed": 0, "gone": 0})
    problems: list[str] = field(default_factory=list)


def settings(config: dict | None) -> dict:
    """A web source's settings, checked, with defaults filled in. Raises ValueError with a message for people."""
    config = config or {}
    start = normalize(str(config.get("start_url") or "").strip())
    if not start:
        raise ValueError("Give the site's address as start_url, for example https://example.org/ "
                         "(http or https, without ?query).")

    def number(key, kind, low, high):
        try:
            value = kind(config.get(key, DEFAULTS[key]))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number.")
        if not low <= value <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
        return value

    classification = str(config.get("classification", DEFAULTS["classification"]))
    if classification not in ingest.CLASSIFICATIONS:
        raise ValueError(f"classification must be one of {', '.join(ingest.CLASSIFICATIONS)}.")
    return {"start_url": start, "max_pages": number("max_pages", int, 1, MAX_PAGES),
            "delay_seconds": number("delay_seconds", float, 0, 60),
            "interval_minutes": number("interval_minutes", int, MIN_INTERVAL, 60 * 24 * 31),
            "classification": classification}


def _extension(url: str) -> str:
    return posixpath.splitext(urlsplit(url).path)[1].lower()


def path_for(url: str) -> str:
    """The document path of a page: <site>/<path>.md for pages; documents keep their name. '/a' and '/a/' are one."""
    parts = urlsplit(url)
    path = parts.path.strip("/") or "index"
    ext = posixpath.splitext(path)[1].lower()
    if ext in DOCUMENT_TYPES:
        name = path
    else:
        name = (path[: -len(ext)] if ext and ext in PAGE_EXTENSIONS else path) + ".md"
    return ingest.safe_path(f"{site_of(parts.hostname or '')}/{name}")


def main_text(html: bytes, url: str) -> tuple[str | None, str | None]:
    """A page's main text as Markdown (headings, paragraphs, lists, tables) and its title; None if under MIN_TEXT."""
    import trafilatura

    text = trafilatura.extract(html, url=url, output_format="markdown", include_tables=True, include_links=False,
                               include_comments=False, favor_precision=True)
    meta = trafilatura.extract_metadata(html, default_url=url)
    title = (meta.title if meta and meta.title else None)
    if not text or len(text.strip()) < MIN_TEXT:
        return None, title
    # change 0029: a title that is just the site's name (many sites use it on every page) says nothing: use the
    # page's first heading instead, for example the event's name
    letters = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    generic = {letters(meta.sitename if meta else ""), letters(site_of(url).split(".")[0])} - {""}
    if not title or letters(title) in generic:
        heading = re.search(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, re.M)
        if heading:
            title = heading.group(1).strip()[:300]
    return text.strip(), title


_HREF = re.compile(r"""<a\b[^>]*?\bhref\s*=\s*["']([^"'#][^"']*|#[^"']*)["']""", re.I)
_LOC = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.I)


def _links(html: bytes, base: str) -> list[str]:
    text = html.decode("utf-8", errors="replace")
    return [u for u in (normalize(h.strip(), base) for h in _HREF.findall(text)) if u]


def _explicit_port(url: str) -> int | None:
    """A URL's port when it isn't the scheme's default (http and https on their default ports count as one site)."""
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        return -1
    return None if port in (None, 80, 443) else port


def _wanted(url: str) -> bool:
    ext = _extension(url)
    return ext in PAGE_EXTENSIONS or ext in DOCUMENT_TYPES


def crawl(start_url: str, st: dict, fetcher: Fetcher, known: dict, sleep=None, heartbeat=None,
          on_page=None) -> CrawlResult:
    """Read the site. `known` maps document paths to {"etag", "last_modified", "url"} from the last sync.

    `on_page(page)` receives each page as soon as it is read (the worker stores it then), so documents aren't all
    held in memory; the result then keeps the pages without their content. `heartbeat()` is called every few
    requests so a long crawl keeps its job alive."""
    sleep = sleep or SLEEP
    res = CrawlResult()
    requests = 0
    max_requests = 3 * st["max_pages"] + 20     # thin pages, failures and 404s count too: no endless traps
    delay = st["delay_seconds"]

    def fetch(url, site, limit, k=None):
        nonlocal requests
        if requests:
            sleep(delay)
        requests += 1
        if heartbeat and requests % 5 == 0:
            heartbeat()
        return fetcher.get(url, site, limit, etag=(k or {}).get("etag"), last_modified=(k or {}).get("last_modified"))

    def add(page: Page):
        if on_page:
            on_page(page)
            page = Page(page.path, page.url, page.title, b"", page.content_type, page.etag, page.last_modified,
                        page.unchanged)
        res.pages.append(page)

    # 1. the start page. Its redirects may move to the site's real host (http -> https, with or without www.), but
    #    not to another site: a start address that now leads elsewhere (a maintenance page on another host) reads
    #    nothing and removes nothing.
    start_site = site_of(start_url)
    try:
        first = fetch(start_url, start_site, MAX_HTML_BYTES)
    except FetchRefused as exc:
        res.reason = (f"the start address leads to another site ({exc}); check start_url"
                      if "isn't on the site" in str(exc) else f"the start page couldn't be read ({exc})")
        res.problems.append(res.reason)
        return res
    except FetchFailed as exc:
        res.reason = f"the start page couldn't be read ({exc})"
        res.problems.append(res.reason)
        return res
    res.site = start_site
    origin = f"{urlsplit(first.url).scheme}://{urlsplit(first.url).netloc}"
    start_port = _explicit_port(first.url)

    def on_site(u: str) -> bool:
        """The site's host (with or without www.) on the start page's port: another port is another site."""
        return site_of(u) == res.site and _explicit_port(u) == start_port

    # 2. robots.txt: obeyed. If it fails (rather than being absent), only the start page is read.
    robots = urllib.robotparser.RobotFileParser()
    robots_ok, sitemaps = True, []
    try:
        r = fetch(origin + "/robots.txt", res.site, 512 * 1024)
        lines = r.body.decode("utf-8", errors="replace").splitlines()
        try:
            robots.parse(lines)
        except Exception:                 # robotparser raises on some values (e.g. Crawl-delay: ²): rules unknown
            robots = urllib.robotparser.RobotFileParser()
            robots.parse([])
            robots_ok = False
            res.problems.append("robots.txt couldn't be read (unparsable)")
            lines = []
        crawl_delay = robots.crawl_delay(USER_AGENT)
        if crawl_delay:
            delay = max(delay, min(float(crawl_delay), MAX_CRAWL_DELAY))
        sitemaps = [normalize(line.split(":", 1)[1].strip()) for line in lines
                    if line.lower().startswith("sitemap:")]
    except FetchFailed as exc:
        robots.parse([])                       # an unparsed parser refuses everything, even the start page
        if exc.status not in (404, 410):
            robots_ok = False
            res.problems.append(f"robots.txt couldn't be read ({exc})")
    except FetchRefused as exc:
        robots.parse([])
        robots_ok = False
        res.problems.append(f"robots.txt: {exc}")

    queue: deque[str] = deque([first.url])
    # 3. the sitemap (robots.txt's, or /sitemap.xml)
    if robots_ok:
        for sm in [s for s in sitemaps if s] or [origin + "/sitemap.xml"]:
            try:
                body = fetch(sm, res.site, MAX_HTML_BYTES).body.decode("utf-8", errors="replace")
            except (FetchFailed, FetchRefused):
                continue
            locs = _LOC.findall(body)
            if "<sitemapindex" in body.lower():          # an index of sitemaps: one level down
                children, locs = [normalize(x) for x in locs][:MAX_CHILD_SITEMAPS], []
                for child in children:
                    if not child or not on_site(child):
                        continue
                    try:
                        locs += _LOC.findall(fetch(child, res.site, MAX_HTML_BYTES).body.decode("utf-8", errors="replace"))
                    except (FetchFailed, FetchRefused):
                        continue
            for loc in locs:
                u = normalize(loc)
                if u and on_site(u):
                    queue.append(u)

    # 4. breadth-first over the site. `fetched` remembers every address already requested (also the old address of
    # a redirect), so a redirecting menu link is fetched once, not once per page that links to it.
    fetched: set[str] = set()
    read_first = False
    hit_limit = False
    while queue:
        url = queue.popleft()
        path = path_for(url)
        if path in res.seen or path in fetched or not on_site(url) or not _wanted(url):
            continue
        if not robots_ok and read_first:
            break
        if url != first.url and not robots.can_fetch(USER_AGENT, url):
            continue
        if len(res.pages) >= st["max_pages"] or requests >= max_requests:
            hit_limit = True
            break
        res.seen.add(path)
        fetched.add(path)
        ext = _extension(url)
        is_doc = ext in DOCUMENT_TYPES
        try:
            if url == first.url and not read_first:
                resp = first
            else:
                # only documents are asked "changed since?": an HTML page is always read, because its links must be
                # followed every time (a page reached only through it would otherwise look vanished)
                # ... and only with the tag stored for this very address: a document stored under another address
                # (it was reached through a redirect) would otherwise answer "not modified" and be stored nowhere
                k0 = known.get(path) or {}
                resp = fetch(url, res.site, ingest.MAX_FILE_BYTES if is_doc else MAX_HTML_BYTES,
                             k0 if is_doc and k0.get("url") == url else None)
        except FetchFailed as exc:
            if exc.status in (404, 410):
                res.gone.add(path)
                res.counts["gone"] += 1
            else:
                res.counts["failed"] += 1
                res.problems.append(f"{url[:200]}: {exc}")
            continue
        except FetchRefused as exc:
            res.counts["skipped"] += 1
            res.problems.append(f"{url[:200]}: {exc}")
            continue
        read_first = True
        if resp.url != url:                       # redirected: the page is named by where it landed
            final = path_for(resp.url)
            fetched.add(final)
            if not on_site(resp.url):
                res.counts["skipped"] += 1
                continue
            if final != path:
                res.seen.discard(path)
                if final in res.seen:
                    continue
                res.seen.add(final)
                path = final
        try:
            k = known.get(path) or {}
            if resp.not_modified:
                res.counts["unchanged"] += 1
                add(Page(path, url, None, b"", "", resp.etag or k.get("etag"),
                         resp.last_modified or k.get("last_modified"), unchanged=True))
                continue       # only documents get here (see above): they have no links to follow
            res.counts["read"] += 1
            ctype = (resp.content_type or "").split(";")[0].strip().lower()
            if is_doc:
                add(Page(path, resp.url, None, resp.body, DOCUMENT_TYPES[ext], resp.etag, resp.last_modified))
                continue
            if ctype not in ("text/html", "application/xhtml+xml"):
                res.counts["skipped"] += 1
                continue
            for link in _links(resp.body, resp.url):
                if on_site(link) and path_for(link) not in res.seen and path_for(link) not in fetched:
                    queue.append(link)
            text, title = main_text(resp.body, resp.url)
            if text is None:
                res.counts["skipped"] += 1
                continue
            add(Page(path, resp.url, title, text.encode(), "text/markdown", resp.etag, resp.last_modified))
        except Exception as exc:          # one odd page (unreadable HTML, an over-long link) never stops the sync
            res.counts["failed"] += 1
            res.problems.append(f"{url[:200]}: {type(exc).__name__}")

    # 5. known pages that weren't reached: ask once whether they still exist. 404 or 410 means gone, even when the
    #    crawl wasn't healthy. If anything failed on the way, a page that still answers is kept: it may simply sit
    #    behind a page that failed this time.
    for path, k in list(known.items())[: st["max_pages"]]:
        url = (k or {}).get("url")
        if path in res.seen or not url or not on_site(url) or not robots.can_fetch(USER_AGENT, url):
            continue
        if requests >= max_requests:
            hit_limit = True
            break
        try:
            fetch(url, res.site, 1024 * 1024)
            if res.counts["failed"]:
                res.seen.add(path)
        except FetchFailed as exc:
            if exc.status in (404, 410):
                res.gone.add(path)
                res.counts["gone"] += 1
            else:
                res.seen.add(path)             # couldn't tell: keep it
        except FetchRefused:
            res.seen.add(path)

    failed_share = res.counts["failed"] / max(requests, 1)
    if hit_limit:
        res.reason = f"stopped at the page or request limit ({st['max_pages']} pages)"
    elif not robots_ok:
        res.reason = "robots.txt couldn't be read"
    elif failed_share >= 0.2:
        res.reason = f"{res.counts['failed']} of {requests} requests failed"
    # a site answering "not found" for most known pages at once is having a bad night, not losing its pages
    if known and len(res.gone) >= max(3, len(known) // 2):
        res.reason = f"{len(res.gone)} of {len(known)} known pages answered 'not found' at once; nothing removed"
        res.gone = set()
    res.healthy = res.reason is None
    return res


def fetcher() -> Fetcher:
    return Fetcher(allow=TEST_ALLOW)
