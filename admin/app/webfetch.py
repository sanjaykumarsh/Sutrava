"""Fetching web pages safely (change 0028: website sources).

The worker reads an organisation's public site. Whatever address a page links to, the server must never fetch
addresses on this machine or its networks (server-side request forgery): not localhost, not the Docker services
(postgres, redis, minio, ...), not the home router, not cloud metadata addresses.

So, for every request and every redirect hop:
  * only http and https, and only the site being read (its host, with or without "www.");
  * every address the host name resolves to must be a public unicast address (ipaddress.is_global): loopback,
    private, link-local (169.254.169.254), shared (100.64/10), multicast, reserved and IPv4-mapped forms are refused;
  * the connection is opened to the very address that was checked (no second DNS lookup), so a DNS answer that
    changes between the check and the connection (DNS rebinding) can't send the request anywhere private; the
    connected address is checked again before the body is read, as a backstop;
  * redirects are followed by hand (at most 5); size and total time per page are limited; proxies from the
    environment are ignored.

`allow` admits specific addresses (the tests' local site on 127.0.0.1). It is a constructor argument only, never
configuration.
"""
from __future__ import annotations

import ipaddress
import socket
import time
import zlib
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpcore
import httpx

USER_AGENT = "rag-platform-crawler"
REDIRECTS = (301, 302, 303, 307, 308)


class FetchRefused(Exception):
    """The address isn't allowed (not on the site, not http(s), or not a public address)."""


class FetchFailed(Exception):
    """The fetch didn't work (network error, HTTP error, too large, too many redirects)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class Response:
    url: str
    status: int
    content_type: str
    body: bytes
    etag: str | None = None
    last_modified: str | None = None
    not_modified: bool = False


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def _ascii_host(host: str) -> str:
    """International domain names in their ASCII (punycode) form, so 'bücher.example' and 'xn--bcher-kva.example'
    are the same site (change 0031). Names that can't be converted stay as they are (and won't resolve)."""
    host = host.lower()
    if host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def site_of(url_or_host: str) -> str:
    """The site a URL belongs to: its host, lower-cased, in ASCII, without a leading 'www.' (IPs as they are)."""
    host = _ascii_host(_host(url_or_host) if "//" in url_or_host else url_or_host)
    return host[4:] if host.startswith("www.") else host


def normalize(url: str, base: str | None = None) -> str | None:
    """An absolute http(s) URL without fragment or default port, or None (other schemes, query strings)."""
    try:
        parts = urlsplit(urljoin(base, url) if base else url)
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname or parts.query:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    host = _ascii_host(parts.hostname)
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None or port == {"http": 80, "https": 443}[scheme] else f"{host}:{port}"
    return urlunsplit((scheme, netloc, parts.path or "/", "", ""))


# NAT64 prefixes translate to IPv4 addresses, which could be private ones (change 0031)
_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))


def _allowed(address: str, allow: frozenset) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if str(ip) in allow:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and any(ip in n for n in _NAT64):
        return False
    return ip.is_global and not ip.is_multicast          # Python counts 224.0.0.0/4 as "global"


def check_host(host: str, port: int, resolve=socket.getaddrinfo, allow: frozenset = frozenset()) -> list[str]:
    """Every address the host resolves to, if all of them may be fetched; otherwise FetchRefused."""
    try:
        infos = resolve(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise FetchRefused(f"{host} can't be resolved") from exc
    addresses = sorted({info[4][0] for info in infos})
    if not addresses:
        raise FetchRefused(f"{host} can't be resolved")
    for a in addresses:
        if not _allowed(a, allow):
            raise FetchRefused(f"{host} resolves to a non-public address ({a}); it isn't fetched")
    return addresses


class _CheckedBackend(httpcore.SyncBackend):
    """Opens connections only to addresses it has just checked: the name is resolved once, here, every address must
    be public, and the socket connects to one of those same addresses. There is no second, unchecked DNS lookup, so a
    name that changes its answer (DNS rebinding) can't send the request somewhere private."""

    def __init__(self, resolve, allow: frozenset):
        self.resolve, self.allow = resolve, allow

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        last: Exception | None = None
        for address in check_host(host, port, self.resolve, self.allow):
            try:
                return super().connect_tcp(address, port, timeout, local_address, socket_options)
            except httpcore.ConnectError as exc:
                last = exc
        raise last or httpcore.ConnectError(f"can't connect to {host}")


class Fetcher:
    def __init__(self, allow: frozenset = frozenset(), resolve=socket.getaddrinfo, timeout: float = 20,
                 max_redirects: int = 5):
        self.allow, self.resolve, self.max_redirects = frozenset(allow), resolve, max_redirects
        self.timeout = timeout                    # per request and also in total, so a dripping server is cut off
        transport = httpx.HTTPTransport(retries=0)
        transport._pool._network_backend = _CheckedBackend(resolve, self.allow)   # httpx exposes no public hook
        self.client = httpx.Client(transport=transport, follow_redirects=False, trust_env=False, timeout=timeout,
                                   headers={"User-Agent": USER_AGENT})

    def close(self):
        self.client.close()

    def _check(self, url: str, site: str | None) -> None:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise FetchRefused(f"Only http and https addresses are fetched: {url[:200]}")
        if site is not None and site_of(parts.hostname) != site_of(site):
            raise FetchRefused(f"{parts.hostname} isn't on the site {site}")

    def get(self, url: str, site: str | None, max_bytes: int, etag: str | None = None,
            last_modified: str | None = None) -> Response:
        deadline = time.monotonic() + self.timeout
        for _ in range(self.max_redirects + 1):
            self._check(url, site)
            # uncompressed, so the size limit counts the real bytes (a compressed response is unpacked within it)
            headers = {"Accept-Encoding": "identity"}
            if etag:
                headers["If-None-Match"] = etag
            if last_modified:
                headers["If-Modified-Since"] = last_modified
            try:
                with self.client.stream("GET", url, headers=headers) as r:
                    stream = r.extensions.get("network_stream")
                    peer = stream.get_extra_info("server_addr") if stream else None
                    if not peer or not _allowed(str(peer[0]), self.allow):
                        raise FetchRefused(f"connected to a non-public address ({peer and peer[0]}); not read")
                    if r.status_code in REDIRECTS and r.headers.get("location"):
                        nxt = normalize(r.headers["location"], url)
                        if not nxt:
                            raise FetchFailed("redirect to an address that isn't read", r.status_code)
                        url = nxt
                        continue
                    if r.status_code == 304:
                        return Response(url, 304, r.headers.get("content-type", ""), b"", etag, last_modified, True)
                    if r.status_code >= 400:
                        raise FetchFailed(f"HTTP {r.status_code}", r.status_code)
                    declared = r.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > max_bytes:
                        raise FetchFailed(f"too large ({int(declared) // 1024} KB)", r.status_code)
                    body = bytearray()
                    encoding = (r.headers.get("content-encoding") or "identity").strip().lower()
                    if encoding not in ("identity", "gzip", "x-gzip", "deflate"):
                        raise FetchFailed(f"unsupported content encoding ({encoding[:20]})", r.status_code)
                    # unpacked here, never more than max_bytes + 1 at a time, so a small compressed response can't
                    # balloon in memory before the size check (a "zip bomb")
                    unpack = None if encoding == "identity" else zlib.decompressobj(
                        zlib.MAX_WBITS | 16 if "gzip" in encoding else zlib.MAX_WBITS)
                    for raw in r.iter_raw(chunk_size=16384):
                        if unpack is None:
                            body += raw
                        else:
                            data = raw
                            while data and len(body) <= max_bytes:
                                body += unpack.decompress(data, max_bytes + 1 - len(body))
                                data = unpack.unconsumed_tail
                        if len(body) > max_bytes:
                            raise FetchFailed(f"too large (over {max_bytes // 1024} KB)", r.status_code)
                        if time.monotonic() > deadline:
                            raise FetchFailed(f"too slow (over {self.timeout:g} s)", r.status_code)
                    return Response(str(url), r.status_code, r.headers.get("content-type", ""), bytes(body),
                                    r.headers.get("etag"), r.headers.get("last-modified"))
            except (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError, httpcore.ConnectError, ValueError,
                    UnicodeError, zlib.error) as exc:
                raise FetchFailed(f"{type(exc).__name__}") from exc
        raise FetchFailed(f"more than {self.max_redirects} redirects")
