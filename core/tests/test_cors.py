"""The web chat calls the Twin API cross-origin: only named origins get CORS headers (cors.py)."""

from __future__ import annotations

import types

import pytest

from splinter.twin.cors import parse_web_origins, web_origins_from_env


def test_origins_are_parsed_normalised_and_deduplicated():
    raw = " https://Chat.Example.com/ ,https://chat.example.com, http://localhost:3000 ,,"
    assert parse_web_origins(raw) == ("https://chat.example.com", "http://localhost:3000")


@pytest.mark.parametrize("raw", ["*", "https://*.vercel.app", "http://chat.example.com", "https://chat.example.com/app",
                                 "https://chat.example.com?x=1", "chat.example.com", "https://user:pw@chat.example.com"])
def test_anything_but_a_bare_https_origin_is_refused(raw):
    with pytest.raises(ValueError):
        parse_web_origins(raw)


def test_no_origin_configured_means_none():
    assert parse_web_origins(None) == () == web_origins_from_env({})


def _app(origins, **kw):
    for module in ("psycopg", "starlette", "jwt"):
        pytest.importorskip(module, reason="the HTTP tests need the `db` and `serve` extras")
    from starlette.testclient import TestClient

    from splinter.twin.app import create_app
    from splinter.twin.auth import TokenVerifier
    from twin_ask_fixtures import JWT_SECRET, config

    service = types.SimpleNamespace(config=config())  # every request below stops before the service
    return TestClient(create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET), web_origins=origins, **kw))


SITE = "https://chat.example.com"
PREFLIGHT = {"Origin": SITE, "Access-Control-Request-Method": "POST",
             "Access-Control-Request-Headers": "authorization,content-type"}


def test_an_allowed_origin_passes_the_preflight_and_can_read_retry_after():
    http = _app((SITE,))
    pre = http.options("/v1/ask", headers=PREFLIGHT)
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == SITE
    assert "POST" in pre.headers["access-control-allow-methods"]
    assert "authorization" in pre.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in pre.headers
    res = http.post("/v1/ask", json={"message": "hi"}, headers={"Origin": SITE})  # no token
    assert res.status_code == 401
    assert res.headers["access-control-allow-origin"] == SITE
    assert "retry-after" in res.headers["access-control-expose-headers"].lower()


def test_another_origin_gets_no_cors_headers():
    http = _app((SITE,))
    pre = http.options("/v1/ask", headers={**PREFLIGHT, "Origin": "https://evil.example"})
    assert pre.status_code == 400
    assert "access-control-allow-origin" not in pre.headers
    res = http.post("/v1/withdraw", headers={"Origin": "https://evil.example"})
    assert res.status_code == 401
    assert "access-control-allow-origin" not in res.headers


def test_with_no_origins_configured_the_api_sends_no_cors_headers():
    http = _app(())
    res = http.post("/v1/ask", json={"message": "hi"}, headers={"Origin": SITE})
    assert res.status_code == 401
    assert "access-control-allow-origin" not in res.headers


def test_a_429_carries_cors_headers_so_the_browser_can_read_retry_after():
    for module in ("psycopg", "starlette", "jwt"):
        pytest.importorskip(module, reason="the HTTP tests need the `db` and `serve` extras")
    from splinter.twin.ratelimit import IpRateLimiter

    http = _app((SITE,), rate_limiter=IpRateLimiter(per_minute=1, burst=1))
    http.post("/v1/ask", json={"message": "hi"}, headers={"Origin": SITE})  # takes the one token
    res = http.post("/v1/ask", json={"message": "hi"}, headers={"Origin": SITE})
    assert res.status_code == 429
    assert res.headers["access-control-allow-origin"] == SITE
    assert "retry-after" in res.headers["access-control-expose-headers"].lower() and int(res.headers["retry-after"]) >= 1
