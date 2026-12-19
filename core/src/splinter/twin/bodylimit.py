"""A request body size limit for the HTTP app (spec #65 S10 threat tests: an oversized body).

Starlette reads a whole request body into memory before it is parsed, and the app's own field limits
(a message is at most 4000 characters, a rewrite the same) apply only after that. Without a bound here, one
unauthenticated POST of tens of megabytes would be held in a worker's memory before it was refused for a bad
token. The limit is checked twice: on `Content-Length` before a byte is read (the common case, and cheap), and
on the bytes actually received (a chunked body names no length, and a `Content-Length` can lie).

64 KiB: the longest body the routes accept is a 4000-character text, which JSON escapes to at most six bytes per
character (24 KB), plus a few short fields.
"""

from __future__ import annotations

import json

MAX_BODY_BYTES = 64 * 1024


class _TooLarge(Exception):  # not a ValueError: the routes turn a ValueError into a 422 and carry on
    pass


class BodyLimitMiddleware:
    """Pure ASGI, so the count is on the bytes as they arrive and nothing is buffered here."""

    def __init__(self, app, *, max_bytes: int = MAX_BODY_BYTES):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        try:
            if declared is not None and int(declared) > self.max_bytes:
                raise _TooLarge
        except ValueError:  # a Content-Length that is not a number: the server rejects it; do not guess
            pass
        except _TooLarge:
            await self._refuse(send)
            return

        seen = 0
        started = False

        async def counted():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    raise _TooLarge
            return message

        async def watched(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counted, watched)
        except _TooLarge:
            if not started:
                await self._refuse(send)

    async def _refuse(self, send) -> None:
        body = json.dumps({"error": "payload_too_large"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})
