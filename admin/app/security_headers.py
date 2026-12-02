"""Browser security headers for the console and the API (change 0018, OWASP LLM05 / LLM02).

The Content-Security-Policy is the second line of defence behind safe-markdown.js: even if model output got past
the sanitiser, the browser may only load scripts, styles, images and fonts from this site, and may only send
requests back to it. Inline scripts stay allowed (the pages use them); nothing loads from a CDN any more.
"""
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",          # no images from other sites: an image URL can carry data out
    "font-src 'self' data:",
    "connect-src 'self'",
    "worker-src 'self' blob:",             # PDF.js
    "frame-src 'self' blob:",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])

HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    # same-origin, not no-referrer: with no-referrer browsers send "Origin: null" on form posts, and the console's
    # cross-site check refuses them. Other sites still get no referrer.
    (b"referrer-policy", b"same-origin"),
    (b"x-frame-options", b"DENY"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
]


class SecurityHeaders:
    """Pure ASGI middleware (streams pass through untouched), adding the headers to every HTTP response."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        static = scope.get("path", "").startswith("/static/")

        async def send_with_headers(message: Message):
            if message["type"] == "http.response.start":
                existing = {k.lower() for k, _ in message.get("headers", [])}
                message.setdefault("headers", [])
                extra = [(k, v) for k, v in HEADERS if k not in existing]
                if static and b"cache-control" not in existing:
                    # the bundled files keep their names across releases: make browsers re-check them (a cheap 304
                    # when unchanged), so a new stylesheet or script is never hidden behind a cached copy
                    extra.append((b"cache-control", b"no-cache"))
                message["headers"] = list(message["headers"]) + extra
            await send(message)

        await self.app(scope, receive, send_with_headers)
