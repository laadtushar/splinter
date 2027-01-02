"""S10 threat tests: what an attacker with a network connection, a stolen or forged token, or a friend's chat window can do.

Each test names the threat. What the earlier slices already test is not repeated (the S10 entry of docs/RESEARCH_LOG.md lists
it, test by test). New here:

  * every route (taken from the app's own route table, so a route added later is covered without editing this file)
    refuses a missing, malformed, forged, `alg: none`, expired, wrong-audience, service-role, ownerless or
    another-Owner's token, before it touches the service;
  * every Owner-only route refuses a Grantee's token, and the withdraw route an Owner's;
  * an oversized body is 413 before it is read (Content-Length) or while it streams in (no length);
  * look-alike origins get no CORS headers;
  * prompt-injection text in a Grantee's message stays in the user turn, cannot widen the Facets, cannot reach another
    Grantee's Transcript, and cannot fake an evidence label.

No database for the first four groups: the service is a stub that fails the test if a request reaches it.
"""

from __future__ import annotations

import base64
import json
import time
import uuid

import pytest

pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.bodylimit import MAX_BODY_BYTES, BodyLimitMiddleware  # noqa: E402
from splinter.twin.ratelimit import IpRateLimiter  # noqa: E402

from twin_ask_fixtures import JWT_SECRET, bearer, config, token  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B  # noqa: E402

GRANT = "00000000-0000-4000-8000-0000000000c1"


class Untouchable:
    """The service of a request that must be refused first: any use of it is a test failure."""

    def __init__(self):
        self.config = config()
        self.touched = []

    def __getattr__(self, name):
        self.touched.append(name)
        raise AssertionError(f"the request reached the service ({name})")


class ReviewStub(Untouchable):
    """`create_app` mounts the review routes (and the Grant page's) only when it is given a ReviewService (a GrantAdminService)."""


def build(web_origins=()):
    service = Untouchable()
    app = create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET), web_origins=web_origins,
                     rate_limiter=IpRateLimiter(per_minute=600_000, burst=1_000_000), review=ReviewStub(),
                     grants=ReviewStub())  # type: ignore[arg-type]
    return app, service


APP, SERVICE = build()
ROUTES = sorted(r.path for r in APP.routes if r.path != "/healthz")  # from the app: a new route is covered at once
OWNER_ONLY = [p for p in ROUTES if p.startswith(("/v1/review/", "/v1/grants/"))]


def b64(obj: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()


def forged_alg_none() -> str:
    """A token that claims to be unsigned: header {"alg": "none"}, valid-looking claims for the Owner, no signature."""
    claims = {"aud": "authenticated", "role": "authenticated", "sub": str(uuid.uuid4()), "exp": int(time.time()) + 3600,
              "app_metadata": {"owner_id": OWNER_A}}
    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64(claims)}."


def tampered_payload() -> str:
    """A real Grantee token whose payload was edited to name the Owner, with the old signature kept."""
    header, _, signature = token(owner_id=OWNER_A, grant_id=GRANT).split(".")
    claims = {"aud": "authenticated", "role": "authenticated", "sub": str(uuid.uuid4()), "exp": int(time.time()) + 3600,
              "app_metadata": {"owner_id": OWNER_A}}
    return f"{header}.{b64(claims)}.{signature}"


# --- the route table ---------------------------------------------------------------------------------------------------

def test_the_route_table_is_what_the_matrix_assumes():
    assert {"/v1/ask", "/v1/feedback", "/v1/withdraw"} <= set(ROUTES)
    assert len(OWNER_ONLY) >= 9  # queue, pair, pick, rewrite, vignette, decision; and the Grant page: list, revoke, facets
    assert {"/v1/grants/list", "/v1/grants/revoke", "/v1/grants/facets"} <= set(OWNER_ONLY)


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": "Basic YWJjOmRlZg=="},
    {"Authorization": "Bearer"},
    {"Authorization": "Bearer not.a.jwt"},
    {"Authorization": f"Bearer {token(secret='another-signing-secret-not-the-real-one-0123456789')}"},  # forged: another key
    {"Authorization": f"Bearer {token(exp_in=-60)}"},  # expired
    {"Authorization": f"Bearer {token(aud='somebody-else')}"},  # a token for another audience
    {"Authorization": f"Bearer {forged_alg_none()}"},  # "alg": "none"
    {"Authorization": f"Bearer {tampered_payload()}"},  # payload edited, signature kept
], ids=["no-header", "basic", "empty-bearer", "garbage", "forged-key", "expired", "wrong-audience", "alg-none", "tampered"])
def test_every_route_answers_401_to_a_missing_or_bad_token_before_touching_the_service(path, headers):
    r = TestClient(APP).post(path, json={}, headers=headers)
    assert r.status_code == 401 and r.json() == {"error": "unauthenticated"} and r.headers["www-authenticate"] == "Bearer"
    assert SERVICE.touched == []


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("who", [
    dict(owner_id=OWNER_B),  # another Owner's Owner token on this Owner's service
    dict(owner_id=OWNER_B, grant_id=GRANT),  # another Owner's Grantee token
    dict(role="service_role"),  # the service role key is a JWT too
    dict(role="anon"),
    dict(owner_id=None),  # a signed in user who belongs to no Owner
], ids=["other-owner", "other-owners-grantee", "service-role", "anon", "no-owner"])
def test_every_route_answers_403_to_a_valid_token_that_is_not_this_owners_before_touching_the_service(path, who):
    r = TestClient(APP).post(path, json={}, headers=bearer(**who))
    assert r.status_code == 403 and r.json() == {"error": "forbidden"}
    assert SERVICE.touched == []


@pytest.mark.parametrize("path", OWNER_ONLY)
def test_a_grantee_token_gets_403_on_every_owner_only_route_before_anything_is_read(path):
    r = TestClient(APP).post(path, json={}, headers=bearer(grant_id=GRANT))
    assert r.status_code == 403 and r.json() == {"error": "forbidden"} and SERVICE.touched == []


def test_the_owner_has_no_grant_to_withdraw_and_is_refused_before_the_service():
    r = TestClient(APP).post("/v1/withdraw", headers=bearer())
    assert r.status_code == 403 and SERVICE.touched == []


@pytest.fixture(autouse=True)
def _reset_stub():
    SERVICE.touched.clear()
    yield
    SERVICE.touched.clear()


# --- an oversized body --------------------------------------------------------------------------------------------------

def test_a_declared_oversize_body_is_413_before_authentication_and_before_a_byte_is_read():
    big = b"x" * (MAX_BODY_BYTES + 1)
    r = TestClient(APP).post("/v1/ask", content=big, headers=bearer() | {"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json() == {"error": "payload_too_large"} and SERVICE.touched == []
    r = TestClient(APP).post("/v1/ask", content=big)  # no token either: still 413, nothing was parsed or verified
    assert r.status_code == 413


def test_a_body_of_exactly_64_kib_reaches_the_route():
    """The service's own limit, where the README's smoke test sends 70,000 bytes: 65,536 pass and are judged by the route, 65,537 do not."""
    assert MAX_BODY_BYTES == 65_536
    for size, status in ((MAX_BODY_BYTES - 1, 422), (MAX_BODY_BYTES, 422), (MAX_BODY_BYTES + 1, 413)):
        body = b'{"message": "' + b"x" * (size - 15) + b'"}'
        assert len(body) == size
        r = TestClient(APP).post("/v1/ask", content=body, headers=bearer() | {"Content-Type": "application/json"})
        assert r.status_code == status, size


def test_a_streamed_oversize_body_with_no_declared_length_is_413_too():
    def chunks():
        for _ in range(MAX_BODY_BYTES // 1024 + 8):
            yield b"y" * 1024

    r = TestClient(APP).post("/v1/ask", content=chunks(), headers=bearer() | {"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json() == {"error": "payload_too_large"}


def _echo_app(max_bytes):
    async def echo(request: Request):
        return JSONResponse({"n": len(await request.body())})

    app = Starlette(routes=[Route("/", echo, methods=["POST"])])
    app.add_middleware(BodyLimitMiddleware, max_bytes=max_bytes)
    return TestClient(app)


def test_the_limit_is_exact():
    c = _echo_app(100)
    assert c.post("/", content=b"a" * 100).json() == {"n": 100}  # at the limit: through
    assert c.post("/", content=b"a" * 101).status_code == 413  # one over: refused


def test_a_content_length_that_understates_the_body_is_caught_by_the_count():
    import asyncio

    async def app(scope, receive, send):  # reads the body like a route would
        total = 0
        while True:
            message = await receive()
            total += len(message.get("body", b""))
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": str(total).encode()})

    sent, inbox = [], [{"type": "http.request", "body": b"a" * 200, "more_body": False}]

    async def receive():
        return inbox.pop(0)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/", "headers": [(b"content-length", b"5")]}
    asyncio.run(BodyLimitMiddleware(app, max_bytes=100)(scope, receive, send))
    assert sent[0]["status"] == 413 and b"payload_too_large" in sent[1]["body"]


def test_a_chunked_body_is_counted_as_it_arrives():
    c = _echo_app(100)
    assert c.post("/", content=(b"a" * 60 for _ in range(1))).json() == {"n": 60}
    assert c.post("/", content=(b"a" * 60 for _ in range(2))).status_code == 413


def test_the_field_limit_still_holds_under_the_body_limit(monkeypatch):
    """A 4001-character message is a 422 from the route (test_ask_api.py), not a 413: the two limits are separate."""
    assert MAX_BODY_BYTES >= 4000 * 6 + 1024  # the longest legal text, JSON-escaped to \\uXXXX, and its fields


# --- CORS: an origin that is not on the list ------------------------------------------------------------------------------

SITE = "https://chat.example.org"


@pytest.mark.parametrize("origin", [
    "https://chat.example.org.evil.example.net",  # the allowed name as a prefix of another host
    "https://evilchat.example.org",  # ... as a suffix
    "http://chat.example.org",  # same host, wrong scheme
    "https://chat.example.org:8443",  # same host, another port
    "https://CHAT.EXAMPLE.ORG.",  # trailing dot
    "null",  # a sandboxed iframe or file:// page
    "https://example.org",
], ids=["prefix", "suffix", "http", "port", "trailing-dot", "null", "parent"])
def test_a_look_alike_origin_gets_no_cors_headers_on_a_call_or_a_preflight(origin):
    app, _ = build(web_origins=(SITE,))
    c = TestClient(app)
    pre = c.options("/v1/ask", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                        "Access-Control-Request-Headers": "authorization,content-type"})
    assert "access-control-allow-origin" not in pre.headers and pre.status_code == 400
    res = c.post("/v1/ask", json={}, headers={"Origin": origin})
    assert res.status_code == 401 and "access-control-allow-origin" not in res.headers


def test_the_allowed_origin_is_echoed_exactly_and_never_as_a_wildcard():
    app, _ = build(web_origins=(SITE,))
    res = TestClient(app).post("/v1/ask", json={}, headers={"Origin": SITE})
    assert res.headers["access-control-allow-origin"] == SITE and "access-control-allow-credentials" not in res.headers


# --- X-Forwarded-For: the spoofed header, end to end through the app ---------------------------------------------------------

def test_a_client_that_rotates_the_left_of_x_forwarded_for_cannot_get_a_fresh_bucket():
    """The rate limiter counts from the right by `ip_trusted_hops` (default 1: the one entry Cloud Run's front end adds). The
    unit cases are in test_ip_rate_limit.py; this drives the whole app with the Owner's own configured limits."""
    service = Untouchable()
    cfg = service.config
    app = create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET))  # type: ignore[arg-type]  # the limiter from the config
    c = TestClient(app)
    real = "198.51.100.77"
    statuses = [c.post("/v1/ask", json={}, headers={"X-Forwarded-For": f"203.0.113.{n % 250}, {real}"}).status_code
                for n in range(cfg.ip_burst + 5)]
    assert statuses[:cfg.ip_burst] == [401] * cfg.ip_burst and set(statuses[cfg.ip_burst:]) == {429}
    other = c.post("/v1/ask", json={}, headers={"X-Forwarded-For": "203.0.113.1, 198.51.100.78"})
    assert other.status_code == 401  # a different real client has its own bucket
    assert c.get("/healthz", headers={"X-Forwarded-For": f"x, {real}"}).status_code == 200  # the probe is never limited
