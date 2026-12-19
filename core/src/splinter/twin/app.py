"""The HTTP surface: `POST /v1/ask` and `POST /v1/withdraw`. Starlette, no pydantic.

POST /v1/ask   (Owner or Grantee bearer token)
  Request:  {"conversation_id": uuid|null, "message": str, "as_of": ISO-8601 with offset (optional),
             "relationship": str (optional, Owner chats), "agree": bool (optional, Grantees)}
  Reply:    {"conversation_id", "reply", "evidence_ids": [hex], "blocked", "disclosure_shown"}
  Notice:   a Grantee's first request in a conversation (`conversation_id` null), or one in a conversation
            that has not agreed to the current notice version, gets no reply and no model call:
            {"conversation_id", "reply": null, "evidence_ids": [], "blocked": false, "disclosure_shown": true,
             "notice": {"version", "language", "text"}}. The client shows the notice; on "I agree" it
            repeats the request with that `conversation_id`, the same `message` and `"agree": true`; that
            writes the consent record and the reply comes back in the same response. `agree` without a
            `conversation_id` is 422 (the notice must have been returned first); changing the Owner's
            notice version makes every conversation ask for agreement again.
  Abuse cap: past the Grantee's or the Owner's daily limit the reply is the in-character pause line (200,
            `disclosure_shown` true, no evidence, no model call).
  Budget (S5, `budget.py`): from 80% of the Owner's monthly ceiling generation uses the step-down model; at
            100% a Grantee gets the budget pause line, and any caller whose conversation has spent its own
            ceiling gets the conversation pause line (both 200, no model call). The Owner keeps chatting
            past the monthly ceiling.
  `blocked` is true only for a refusal after the one regeneration (a Pseudonym that could not be swapped).
  Status:   401 no or invalid token; 403 another Owner or a non-user token, `grant_inactive` (a Grantee whose
            Grant is revoked, expired or missing: nothing in `records.*` is read) or `friend_chat_closed`
            (a Grantee, and no frozen test set loaded); 404 unknown or another caller's conversation;
            422 bad body; 502 a model call failed; 503 the Supabase JWKS endpoint is unreachable.

POST /v1/withdraw   (Grantee bearer token, no body)
  The one withdrawal action: Grant revoked, a `withdrawn` consent record, the Grantee's turn text erased
  and feedback deleted (a tombstone keeps counts and time). 200 {"withdrawn": true}; 403 `grant_inactive`
  if the Grant was not active (the Owner's token is 403 too). Records stay.

Every route but /healthz is limited per client IP (`ratelimit.py`): past the bucket, 429 {"error": "rate_limited"}
with `Retry-After` in seconds, before authentication.

CORS: only the origins in SPLINTER_WEB_ORIGINS (`cors.py`) get CORS headers: POST, the `Authorization` and
`Content-Type` request headers, and `Retry-After` readable on a 429. None set means no CORS headers.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .ask import AskService
from .auth import AuthUnavailable, Forbidden, TokenVerifier, Unauthenticated, caller_from_claims
from .caller import GrantCaller
from .cors import middleware_options
from .errors import ConversationNotFound, FriendChatClosed, GrantInactive, UpstreamError
from .ratelimit import IpRateLimiter
from .telemetry import log_event

MAX_MESSAGE_CHARS = 4000


def _error(status: int, code: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status, headers=headers)


def _parse(body: object, relationship_classes: frozenset[str]) -> tuple[str | None, str, datetime | None, str | None, bool]:
    """(conversation_id, message, as_of, relationship, agree) from the request body; ValueError when it is
    malformed. `relationship` is optional and must be one of the Owner's relationship classes."""
    if not isinstance(body, dict):
        raise ValueError("body")
    conversation_id, message, as_of = body.get("conversation_id"), body.get("message"), body.get("as_of")
    if conversation_id is not None:
        conversation_id = str(uuid.UUID(str(conversation_id)))
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE_CHARS:
        raise ValueError("message")
    if as_of is not None:
        as_of = datetime.fromisoformat(str(as_of))
        if as_of.tzinfo is None:
            raise ValueError("as_of needs a UTC offset")
    relationship = body.get("relationship")
    if relationship is not None and relationship not in relationship_classes:
        raise ValueError("relationship")
    agree = body.get("agree", False)
    if not isinstance(agree, bool) or (agree and conversation_id is None):
        raise ValueError("agree")  # agreement answers a notice that a conversation already holds
    return conversation_id, message, as_of, relationship, agree


def create_app(service: AskService, *, verifier: TokenVerifier, rate_limiter: IpRateLimiter | None = None,
               web_origins: tuple[str, ...] = ()) -> Starlette:
    owner_id = service.config.owner_id
    classes = frozenset(service.config.relationship_classes.values())

    async def authenticate(request: Request):
        """The verified caller, or the error response to return."""
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        try:
            if scheme.lower() != "bearer" or not token:
                raise Unauthenticated("no bearer token")
            claims = await run_in_threadpool(verifier.verify, token)  # a JWKS refresh is a blocking fetch
            return caller_from_claims(claims, owner_id), None
        except Unauthenticated:
            return None, _error(401, "unauthenticated", {"WWW-Authenticate": "Bearer"})
        except Forbidden:
            return None, _error(403, "forbidden")
        except AuthUnavailable:
            return None, _error(503, "auth_unavailable", {"Retry-After": "5"})

    async def ask(request: Request) -> JSONResponse:
        caller, failure = await authenticate(request)
        if failure:
            return failure
        try:
            conversation_id, message, as_of, relationship, agree = _parse(await request.json(), classes)
        except ValueError:  # includes bad JSON, a bad UUID and a bad date
            return _error(422, "invalid_request")
        try:
            result = await run_in_threadpool(service.ask, caller, conversation_id, message, as_of, relationship, agree)
        except ConversationNotFound:
            return _error(404, "conversation_not_found")
        except GrantInactive:
            return _error(403, "grant_inactive")
        except FriendChatClosed:
            return _error(403, "friend_chat_closed")
        except UpstreamError:
            return _error(502, "upstream_unavailable")
        body = {"conversation_id": result.conversation_id, "reply": result.reply, "evidence_ids": [i.hex() for i in result.evidence_ids],
                "blocked": result.blocked, "disclosure_shown": result.disclosure_shown}
        if result.notice is not None:
            body |= {"reply": None, "notice": {"version": result.notice.version, "language": result.notice.language,
                                               "text": result.notice.text}}
        return JSONResponse(body)

    async def withdraw(request: Request) -> JSONResponse:
        caller, failure = await authenticate(request)
        if failure:
            return failure
        if not isinstance(caller, GrantCaller):
            return _error(403, "forbidden")  # the Owner has no Grant to withdraw
        try:
            await run_in_threadpool(service.withdraw, caller)
        except GrantInactive:
            return _error(403, "grant_inactive")
        return JSONResponse({"withdrawn": True})

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    app = Starlette(routes=[Route("/v1/ask", ask, methods=["POST"]), Route("/v1/withdraw", withdraw, methods=["POST"]),
                            Route("/healthz", health, methods=["GET"])])

    async def log_latency(request: Request, call_next):
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:  # path and status only: never the body, which holds the message
            log_event("http_request", method=request.method, path=request.url.path, status=status,
                      latency_ms=round((time.perf_counter() - t0) * 1000, 1))

    app.add_middleware(BaseHTTPMiddleware, dispatch=log_latency)
    cfg = service.config
    limiter = rate_limiter or IpRateLimiter(per_minute=cfg.ip_requests_per_minute, burst=cfg.ip_burst, trusted_hops=cfg.ip_trusted_hops)
    app.add_middleware(BaseHTTPMiddleware, dispatch=limiter.middleware)  # outside auth and the body read: a 429 costs neither
    if web_origins:  # added last, so outermost: a preflight is answered first, and a 429 still carries CORS headers
        app.add_middleware(CORSMiddleware, **middleware_options(web_origins))  # (else the browser could not read it)
    return app
