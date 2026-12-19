"""The HTTP surface: `POST /v1/ask` (spec S1). Starlette, no pydantic: the body is four fields.

Request:  {"conversation_id": uuid|null, "message": str, "as_of": ISO-8601 with offset (optional)}
Response: {"conversation_id", "reply", "evidence_ids": [hex], "blocked": false}
Status:   401 no or invalid token; 403 Grantee token, another Owner, or a non-user token;
          404 unknown or another Owner's conversation; 422 bad body; 502 a model call failed;
          503 the Supabase JWKS endpoint is unreachable, so the token cannot be checked.
`disclosure_shown` joins the response in S4.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .ask import AskService
from .auth import AuthUnavailable, Forbidden, TokenVerifier, Unauthenticated, owner_caller
from .errors import ConversationNotFound, UpstreamError
from .telemetry import log_event

MAX_MESSAGE_CHARS = 4000


def _error(status: int, code: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status, headers=headers)


def _parse(body: object, relationship_classes: frozenset[str]) -> tuple[str | None, str, datetime | None, str | None]:
    """(conversation_id, message, as_of, relationship) from the request body; ValueError when it is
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
    return conversation_id, message, as_of, relationship


def create_app(service: AskService, *, verifier: TokenVerifier) -> Starlette:
    owner_id = service.config.owner_id
    classes = frozenset(service.config.relationship_classes.values())

    async def ask(request: Request) -> JSONResponse:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        try:
            if scheme.lower() != "bearer" or not token:
                raise Unauthenticated("no bearer token")
            claims = await run_in_threadpool(verifier.verify, token)  # a JWKS refresh is a blocking fetch
            caller = owner_caller(claims, owner_id)
        except Unauthenticated:
            return _error(401, "unauthenticated", {"WWW-Authenticate": "Bearer"})
        except Forbidden:
            return _error(403, "forbidden")
        except AuthUnavailable:
            return _error(503, "auth_unavailable", {"Retry-After": "5"})
        try:
            conversation_id, message, as_of, relationship = _parse(await request.json(), classes)
        except ValueError:  # includes bad JSON, a bad UUID and a bad date
            return _error(422, "invalid_request")
        try:
            result = await run_in_threadpool(service.ask, caller, conversation_id, message, as_of, relationship)
        except ConversationNotFound:
            return _error(404, "conversation_not_found")
        except UpstreamError:
            return _error(502, "upstream_unavailable")
        return JSONResponse({"conversation_id": result.conversation_id, "reply": result.reply,
                             "evidence_ids": [i.hex() for i in result.evidence_ids], "blocked": result.blocked})

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    app = Starlette(routes=[Route("/v1/ask", ask, methods=["POST"]), Route("/healthz", health, methods=["GET"])])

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
    return app
