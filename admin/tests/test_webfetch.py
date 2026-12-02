"""Change 0028: the safe fetcher. The server must never fetch addresses on this machine or its networks."""
import socket

import pytest

from app.webfetch import Fetcher, FetchFailed, FetchRefused, check_host, normalize, site_of
from web_test_site import TestSite

LOCAL = frozenset({"127.0.0.1"})          # only the test site itself


def fake_resolve(*addresses):
    def resolve(host, port, *args, **kwargs):
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port))
                for a in addresses]
    return resolve


def resolve_in_turn(*answers):
    """A resolver that gives a different answer each time it is asked (DNS rebinding)."""
    answers = list(answers)

    def resolve(host, port, *args, **kwargs):
        a = answers.pop(0) if len(answers) > 1 else answers[0]
        return fake_resolve(a)(host, port)
    return resolve


@pytest.fixture
def site():
    with TestSite() as s:
        yield s


def test_site_and_normalize():
    assert site_of("https://WWW.Example.org/a") == "example.org"
    assert site_of("http://127.0.0.1:8000/") == "127.0.0.1"
    assert normalize("/a/b#x", "https://example.org/") == "https://example.org/a/b"
    assert normalize("https://example.org:443/a") == "https://example.org/a"
    assert normalize("HTTPS://Example.ORG") == "https://example.org/"
    assert normalize("/s?q=1", "https://example.org/") is None
    assert normalize("mailto:x@example.org") is None and normalize("ftp://example.org/x") is None
    assert normalize("javascript:alert(1)") is None


@pytest.mark.parametrize("addr", ["127.0.0.1", "10.0.0.5", "172.18.0.3", "192.168.1.1", "169.254.169.254",
                                  "100.64.0.1", "::1", "fd00::1", "fe80::1", "::ffff:127.0.0.1", "0.0.0.0",
                                  "224.0.0.1", "240.0.0.1"])
def test_private_and_special_addresses_are_refused(addr):
    with pytest.raises(FetchRefused):
        check_host("example.org", 443, resolve=fake_resolve(addr))


def test_public_addresses_pass():
    assert check_host("example.org", 443, resolve=fake_resolve("93.184.216.34")) == ["93.184.216.34"]


def test_a_name_with_one_private_address_is_refused():
    with pytest.raises(FetchRefused):
        check_host("example.org", 443, resolve=fake_resolve("93.184.216.34", "10.0.0.1"))


def test_a_name_that_doesnt_resolve_is_refused():
    def nowhere(*a, **k):
        raise socket.gaierror("no such host")
    with pytest.raises(FetchRefused):
        check_host("nowhere.invalid", 443, resolve=nowhere)


def test_docker_service_names_are_refused():
    for url, host in (("http://postgres:5432/", "postgres"), ("http://redis:6379/", "redis"),
                      ("http://host.docker.internal/", "host.docker.internal")):
        with pytest.raises(FetchRefused):
            Fetcher().get(url, site=host, max_bytes=1000)


def test_a_page_is_fetched(site):
    site.page("/", "<h1>Hello</h1>", ETag='"v1"')
    r = Fetcher(allow=LOCAL).get(site.url("/"), site="127.0.0.1", max_bytes=10_000)
    assert r.status == 200 and b"Hello" in r.body and r.etag == '"v1"' and r.content_type.startswith("text/html")


def test_redirect_on_site_is_followed(site):
    site.redirect("/old", "/new")
    site.page("/new", "<p>moved</p>")
    r = Fetcher(allow=LOCAL).get(site.url("/old"), site="127.0.0.1", max_bytes=10_000)
    assert r.url == site.url("/new") and b"moved" in r.body


def test_redirect_off_site_is_not_followed(site):
    site.redirect("/away", "https://example.org/")
    with pytest.raises(FetchRefused, match="site"):
        Fetcher(allow=LOCAL).get(site.url("/away"), site="127.0.0.1", max_bytes=10_000)


def test_redirect_to_private_address_is_refused(site):
    # the site is the name "localhost": first it resolves to the test site (allowed), then to a private address
    site.redirect("/go", f"http://localhost:{site.port}/next")
    site.page("/next", "<p>secret</p>")
    fetcher = Fetcher(allow=LOCAL, resolve=resolve_in_turn("127.0.0.1", "10.0.0.7"))
    with pytest.raises(FetchRefused):
        fetcher.get(f"http://localhost:{site.port}/go", site="localhost", max_bytes=10_000)
    assert "/next" not in site.hits


def test_too_many_redirects_fail(site):
    for i in range(7):
        site.redirect(f"/r{i}", f"/r{i + 1}")
    with pytest.raises(FetchFailed, match="redirects"):
        Fetcher(allow=LOCAL).get(site.url("/r0"), site="127.0.0.1", max_bytes=10_000)


def test_connected_address_is_checked_again(site, monkeypatch):
    """Backstop: if a connection ever landed on a private address behind the check's back, the body isn't read."""
    import httpcore
    from app import webfetch
    site.page("/", "<p>inside</p>")
    monkeypatch.setattr(webfetch._CheckedBackend, "connect_tcp",
                        lambda self, host, port, *a, **k: httpcore.SyncBackend.connect_tcp(self, "127.0.0.1", port, *a, **k))
    fetcher = Fetcher(allow=frozenset(), resolve=fake_resolve("93.184.216.34"))
    with pytest.raises(FetchRefused, match="connected"):
        fetcher.get(f"http://localhost:{site.port}/", site="localhost", max_bytes=10_000)


def test_size_limit_stops_the_download(site):
    site.file("/big", b"x" * 50_000, "application/pdf")
    with pytest.raises(FetchFailed, match="large"):
        Fetcher(allow=LOCAL).get(site.url("/big"), site="127.0.0.1", max_bytes=10_000)


def test_not_modified_uses_etag(site):
    site.page("/", "<p>same</p>", ETag='"v7"')
    r = Fetcher(allow=LOCAL).get(site.url("/"), site="127.0.0.1", max_bytes=10_000, etag='"v7"')
    assert r.not_modified and r.status == 304 and r.body == b""


def test_errors_carry_their_status(site):
    with pytest.raises(FetchFailed) as exc:
        Fetcher(allow=LOCAL).get(site.url("/missing"), site="127.0.0.1", max_bytes=10_000)
    assert exc.value.status == 404


def test_only_http_and_https():
    with pytest.raises(FetchRefused):
        Fetcher().get("file:///etc/passwd", site="", max_bytes=1000)


# --------------------------------------------------------------------------- final review fixes

def test_connects_to_the_address_it_checked(site):
    """The checked address is the one connected to: no second, unchecked DNS lookup (a name only our resolver knows
    can only be reached through it)."""
    site.page("/", "<p>reached</p>")
    fetcher = Fetcher(allow=LOCAL, resolve=fake_resolve("127.0.0.1"))
    r = fetcher.get(f"http://only-our-resolver.test:{site.port}/", site="only-our-resolver.test", max_bytes=10_000)
    assert b"reached" in r.body


def test_a_rebinding_name_never_gets_a_request(site):
    """First answer allowed, second private: the request must not be sent to the second."""
    site.page("/", "<p>inside</p>")
    fetcher = Fetcher(allow=LOCAL, resolve=resolve_in_turn("127.0.0.1", "10.0.0.7"))
    fetcher.get(f"http://rebind.test:{site.port}/", site="rebind.test", max_bytes=10_000)   # first: allowed
    before = len(site.hits)
    fetcher.client.close()
    fetcher = Fetcher(allow=LOCAL, resolve=resolve_in_turn("10.0.0.7"))
    with pytest.raises(FetchRefused):
        fetcher.get(f"http://rebind.test:{site.port}/again", site="rebind.test", max_bytes=10_000)
    assert len(site.hits) == before


def test_a_dripping_server_is_cut_off(site):
    site.page("/drip", "x" * 30)
    site.slow["/drip"] = 0.1                      # 3 seconds in all, each byte well within the per-read timeout
    with pytest.raises(FetchFailed, match="slow"):
        Fetcher(allow=LOCAL, timeout=1).get(site.url("/drip"), site="127.0.0.1", max_bytes=10_000)


def test_an_unusual_url_is_a_failure_not_a_crash(site):
    with pytest.raises((FetchFailed, FetchRefused)):
        Fetcher(allow=LOCAL).get(site.url("/" + "a" * 70_000), site="127.0.0.1", max_bytes=10_000)


# --------------------------------------------------------------------------- change 0031: website hardening

def test_uncompressed_responses_are_asked_for(site):
    """Asking for identity encoding means the size limit counts the real bytes."""
    site.page("/", "<p>plain</p>")
    Fetcher(allow=LOCAL).get(site.url("/"), site="127.0.0.1", max_bytes=10_000)
    assert site.headers[-1].get("accept-encoding") == "identity"


def test_a_compressed_response_is_unpacked_within_the_limit(site):
    import gzip
    site.routes["/small"] = (200, {"Content-Type": "text/html", "Content-Encoding": "gzip"}, gzip.compress(b"<p>ok</p>" * 100))
    assert Fetcher(allow=LOCAL).get(site.url("/small"), site="127.0.0.1", max_bytes=10_000).body == b"<p>ok</p>" * 100
    site.routes["/bomb"] = (200, {"Content-Type": "text/html", "Content-Encoding": "gzip"}, gzip.compress(b"a" * 20_000_000))
    with pytest.raises(FetchFailed, match="large"):
        Fetcher(allow=LOCAL).get(site.url("/bomb"), site="127.0.0.1", max_bytes=10_000)


def test_nat64_addresses_are_refused():
    for addr in ("64:ff9b::7f00:1", "64:ff9b::a00:1", "64:ff9b:1::1"):
        with pytest.raises(FetchRefused):
            check_host("example.org", 443, resolve=fake_resolve(addr))


def test_international_names_match_their_punycode():
    assert normalize("https://Bücher.example/a") == "https://xn--bcher-kva.example/a"
    assert site_of("https://www.bücher.example/") == "xn--bcher-kva.example"
    assert site_of("https://xn--bcher-kva.example/x") == site_of("https://bücher.example/")
