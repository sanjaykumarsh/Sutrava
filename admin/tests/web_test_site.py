"""A tiny web site served from the test process on 127.0.0.1, for the website-source tests (change 0028).

Routes are a dict the test can change between requests: path -> (status, headers, body). Every request is counted
in `hits`, so tests can check what was (and wasn't) fetched.
"""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class TestSite:
    __test__ = False      # a helper, not a test class
    def __init__(self):
        self.routes: dict[str, tuple[int, dict, bytes]] = {}
        self.hits: list[str] = []
        self.headers: list[dict] = []                # request headers, in order (lower-case names)
        self.slow: dict[str, float] = {}           # path -> seconds between 1-byte writes (a dripping server)
        site = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):        # noqa: N802 (http.server's naming)
                site.hits.append(self.path)
                site.headers.append({k.lower(): v for k, v in self.headers.items()})
                status, headers, body = site.routes.get(self.path, (404, {"Content-Type": "text/html"}, b"<h1>Not found</h1>"))
                if headers.get("ETag") and self.headers.get("If-None-Match") == headers["ETag"]:
                    self.send_response(304)
                    self.end_headers()
                    return
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.path in site.slow:
                    import time
                    for i in range(len(body)):
                        self.wfile.write(body[i:i + 1])
                        self.wfile.flush()
                        time.sleep(site.slow[self.path])
                    return
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def url(self, path: str = "/") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def page(self, path: str, html: str, status: int = 200, **headers):
        self.routes[path] = (status, {"Content-Type": "text/html; charset=utf-8", **headers}, html.encode())

    def file(self, path: str, body: bytes, content_type: str, **headers):
        self.routes[path] = (200, {"Content-Type": content_type, **headers}, body)

    def redirect(self, path: str, to: str, status: int = 302):
        self.routes[path] = (status, {"Location": to}, b"")
