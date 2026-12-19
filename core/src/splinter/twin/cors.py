"""Which browser origins may call the Twin API (the web chat on Vercel calls Cloud Run cross-origin).

The token travels in an `Authorization` header, never a cookie, so CORS is not what stops a forged
request: a page without the token gets 401 either way. The allowlist is defence in depth and keeps the
API from being a general backend for any site. No origin configured means no CORS headers at all, which
is the right answer for the Owner's CLI and for tests.
"""

from __future__ import annotations

from collections.abc import Mapping
from urllib.parse import urlsplit

ENV = "SPLINTER_WEB_ORIGINS"


def parse_web_origins(raw: str | None) -> tuple[str, ...]:
    """Comma-separated origins; ValueError on anything that is not a bare https origin (or http on
    localhost for local work). A wildcard is refused: every allowed site is named."""
    origins: list[str] = []
    for item in (raw or "").split(","):
        origin = item.strip().rstrip("/")
        if not origin:
            continue
        parts = urlsplit(origin)
        local = parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1"}
        if "*" in origin or not (parts.scheme == "https" or local) or not parts.hostname \
                or parts.path or parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError(f"{ENV}: not a bare https origin: {origin!r}")
        origins.append(f"{parts.scheme}://{parts.netloc.lower()}")
    return tuple(dict.fromkeys(origins))


def web_origins_from_env(environ: Mapping[str, str]) -> tuple[str, ...]:
    return parse_web_origins(environ.get(ENV))


def middleware_options(origins: tuple[str, ...]) -> dict:
    """Keyword arguments for Starlette's CORSMiddleware: POST with a bearer token and a JSON body, and the
    browser may read `Retry-After` on a 429."""
    return {"allow_origins": list(origins), "allow_methods": ["POST"],
            "allow_headers": ["Authorization", "Content-Type"], "expose_headers": ["Retry-After"],
            "allow_credentials": False, "max_age": 600}
