"""The HTTP surface: `POST /v1/ask`, `POST /v1/feedback` and `POST /v1/withdraw`. Starlette, no pydantic.

POST /v1/ask   (Owner or Grantee bearer token)
  Request:  {"conversation_id": uuid|null, "message": str, "as_of": ISO-8601 with offset (optional, Owner only: 422 for a Grantee),
             "relationship": str (optional, Owner chats), "agree": bool (optional, Grantees)}
  Reply:    {"conversation_id", "reply", "evidence_ids": [hex], "blocked", "disclosure_shown", "turn_id"}
            `turn_id` is the written turn, what `/v1/feedback` rates; null for the notice and for the pause line.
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

POST /v1/feedback   (Owner or Grantee bearer token)
  Request:  {"turn_id": uuid, "thumb": "up"|"down", "reason": "not_like_owner"|"wrong_fact"|"off"|null (optional)}
  A thumb on one of the caller's own turns; no model call. One thumb per rater and turn: a second replaces the
  first (the reason is replaced with it). A `reason` is optional and allowed only with "down" (else 422). The event
  carries kind 'thumb', the rater's role, the Owner config's consent scope version and the notice version (a
  Grantee's: the one its conversation agreed to; the Owner's: the config's), and `exclude_from_training` true when
  the turn's claim check failed. The Owner rates its own conversations only (a Grantee's turn is 404 to it).
  200 {"recorded": true}; 401; 403 `grant_inactive` (a Grantee whose Grant is not active: nothing is written);
  404 unknown, erased or another caller's turn; 422 bad body, or a paused turn (the pause line is not a reply).

POST /v1/withdraw   (Grantee bearer token, no body)
  The one withdrawal action: Grant revoked, a `withdrawn` consent record, the Grantee's turn text erased
  and feedback deleted (a tombstone keeps counts and time). 200 {"withdrawn": true}; 403 `grant_inactive`
  if the Grant was not active (the Owner's token is 403 too). Records stay.

The Owner's review queue (S7, `review.py`; only when the service is built with a `ReviewService`). All POST with a JSON
body, Owner bearer token only: a Grantee's token is 403 `forbidden`, before anything is read. The whole queue is
locked (403 `review_closed`) until a frozen test set is loaded. A turn whose evidence touches the frozen set is 404.
  POST /v1/review/queue     {"limit": 1..100 (optional, default 50)}
      200 {"turns": [{turn_id, conversation_id, created_at, caller ("owner"|"grantee"), user_message, reply, guard_outcome,
                      pair (null|"pending"|"generating"|"ready"|"unavailable"), done, rewrite_tag, picked}],
           "leak_flags": [{turn_id, index, kind, record_ids [hex], outcome, created_at}],   (one per flag, never text)
           "pairs": [{turn_id, status, sampling_probability, picked, candidates: [{id, position, text}]}]}
      Candidates are listed (with text) only for a ready pair, in the order the Owner reviews them; nothing says which
      one a Grantee saw. A Grantee-facing response never carries a second candidate.
  POST /v1/review/pair      {"turn_id"}  the pair of a sampled turn; generates the second candidate on the first call
      (the other model arm, from the turn's stored prompt; its cost counts toward the monthly ceiling).
      200 one `pairs` entry; 404 unknown, erased or frozen turn; 422 `turn_not_ratable` (the pause line) or `not_sampled`;
      409 `budget_paused` (spend at the ceiling), `pair_pending` (another request is generating it) or `pair_unavailable`
      (the alternative had to be discarded); 502 the model call failed.
  POST /v1/review/pick      {"turn_id", "position": 0|1}   records pick_position and chosen_candidate_id.
      200 {"recorded": true}; 409 `pair_not_ready`, `already_reviewed`.
  POST /v1/review/rewrite   {"turn_id", "text", "tag": "style"|"fact"|"judgement", "event_date" (ISO with offset, optional,
                             `fact` only: the date the correction applies from, default now), "facet_id" (optional, `fact` only)}
      200 {"edit_distance", "edit_class", "record_id": hex|null}. The distance and class are computed on the server. A `fact`
      rewrite writes one Owner-correction Record, embedded and indexed (retrieval returns it for an As-of date after
      `event_date`); a `style` or `judgement` rewrite writes none. The turn's reply_text, the Transcript a Grantee sees, is
      never changed. 422 `no_change`, `contains_name` (a `fact` text with a name from the Owner's name list) or
      `invalid_request`; 409 `already_reviewed` (one rewrite per turn).
  POST /v1/review/vignette  {}   200 {"vignette": {id, scenario, options: {a, b}} | null, "remaining": n}; 404
      `vignettes_unavailable` when SPLINTER_VIGNETTE_BANK is not set. The bank is the exemplar bank: start-up refuses one
      holding a held-out test vignette (`vignettes.bank_from_env`).
  POST /v1/review/decision  {"vignette_id", "choice": "a"|"b", "reason": str (optional)}   200 {"answered_at"}; stored as
      kind `decision`, dated; 422 `unknown_vignette`; 409 `already_reviewed`; 404 `vignettes_unavailable`.

The Owner's Grant page (S4, `grantadmin.py`; only when the service is built with a `GrantAdminService`). All POST with a JSON
body, Owner bearer token only: a Grantee's token is 403 `forbidden`, before anything is read. Creating a Grant is not here:
it needs the Pseudonym key and the Supabase admin key, which the server never holds (the laptop CLI
`python -m splinter.twin.grants create` does it). No response carries an email, an email hash or a Pseudonym.
  POST /v1/grants/list     {}
      200 {"grants": [{grant_id, display_name, status ("invited"|"active"|"revoked"), created_at, revoked_at|null, facet_ids [str]}],
           "available_facets": [str]}   (the non-Vault Facets the Owner's Records use: what a Grant may name; Facet ids are the labels)
  POST /v1/grants/revoke   {"grant_id"}   The CLI's revoke: status revoked, revoked_at set, the Grantee's next /v1/ask is 403
      `grant_inactive`. It erases no Transcript (that is the Grantee's own /v1/withdraw).
      200 {"revoked": true, "grant_id"}; 404 `grant_not_found` (unknown, or another Owner's); 409 `already_revoked`.
  POST /v1/grants/facets   {"grant_id", "facet_ids": [str]}   Replaces the Grant's Facets (narrow, or widen back); takes effect on the
      Grantee's next query. The set must be non-empty, never name the Vault, and be among the Owner's non-Vault Facets or the Grant's own.
      200 {"grant_id", "facet_ids"}; 404 `grant_not_found`; 409 `grant_revoked`; 422 `empty_facets`, `vault_facet`, `unknown_facet`,
      `rating_only` (a stranger's Grant takes no Facet), or `invalid_request` (a malformed body).

The rating sessions (`rating.py`, laadtushar/splinter#146; only when the service is built with a `RatingService`). All POST
with a JSON body, Grantee bearer token only: the Owner's token is 403 `forbidden`; a Grant that is not active is 403
`grant_inactive`. A stranger's rating-only Grant (`access.grant.kind = 'stranger'`) may call these and `/v1/withdraw` only:
the database shows it nothing else, so `/v1/ask` and `/v1/feedback` answer 403 `grant_inactive` and the Owner's routes 403
`forbidden`. No response names an arm, a real side or a score.
  POST /v1/rating/next        {}
      200 {"state": "notice", "notice": {"version", "language", "text"}} (a rater who has not agreed to it) |
      {"state": "not_assigned"} | {"state": "covariates"} | {"state": "done", "done", "total"} |
      {"state": "closed"} (the ratings are released and this rater has not finished, agreed to the notice or not) |
      {"state": "seen", "done", "total", "item": {"id", "session", "prompt", "left", "right"}} (a saved topic trial whose
       recognition question is unanswered) | {"state": "closing", "done", "total"} (every item saved, the last question left) |
      {"state": "item", "done", "total", "session_started", "sessions", "item": {"id", "kind": "trial"|"pool", "session": 1..4,
       "prompt", then "question": "real"|"style"|"writing", "left", "right" for a trial, "options": [{"option_id", "text"}] for a
       pool}}
      The item is the next unrated one in the file's order, every ranking pool first. `session_started` is true once a rating
      of that item's session is saved; `sessions` is the number of sittings of this rater's trials.
  POST /v1/rating/agree       {"version"}   a rater's "I agree": writes the consent record; 200 as `next`. Another version
      than the current notice's records nothing and returns the notice.
  POST /v1/rating/covariates  {"texting_frequency": 1..7, "ai_familiarity": 1..7}   once, before the first item; 200 as `next`.
  POST /v1/rating/answer      {"id", "choice": "left"|"right", "confidence": 1..5} or, for a pool, {"id", "ranking": [option ids,
      the most likely real answer first]}; 200 as `next`. A saved rating cannot be changed: 409 `already_rated`; also 409
      `covariates_first`, `notice_first` (a rater who has not agreed), `out_of_order` (not the next item), `already_answered` (covariates); 404 `not_assigned` or `not_found`
      (no such item of this rater, so another rater's too); 422 `invalid` or `invalid_request`; and 409 `seen_first` while the last
      topic trial's recognition question is unanswered. Once the ratings are released (`rating_site release`) this route,
      `covariates`, `seen` and `closing` answer 409 `rating_closed`, and `next` and `agree` answer `closed` to a rater who had not
      finished (`agree` records nothing then).
  POST /v1/rating/seen        {"id", "seen": "yes"|"no"|"unsure"}   once per saved topic trial (Amendment 2g); 200 as `next`.
  POST /v1/rating/closing     {"looked_up": true|false, "remembered": "never"|"few"|"half"|"most"}   once, after every item;
      200 as `next`; 409 `out_of_order` before that. `remembered` (Amendment 2k item 5: how often the rater remembered the real
      reply) is a Grantee's: without it a Grantee gets 422 `invalid`, and so does a stranger who sends it.

Every body goes through `_json`: nesting past 16 levels, or a NUL or lone surrogate in any string, is 422 `invalid_request`.

A body over 64 KiB (`bodylimit.py`) is 413 {"error": "payload_too_large"}, refused on its Content-Length before any byte is
read, or as it streams in when no length is given; it never reaches a route.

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
from .bodylimit import BodyLimitMiddleware
from .caller import GrantCaller, OwnerCaller
from .cors import middleware_options
from .errors import (ConversationNotFound, FriendChatClosed, GrantAdminConflict, GrantAdminInvalid, GrantInactive, GrantNotFound, OwnerOnly,
                     RatingRefused, ReviewClosed, ReviewConflict, ReviewInvalid, TurnNotFound, TurnNotRatable, UpstreamError, VignettesUnavailable)
from .grantadmin import GrantAdminService, parse_grant_id
from .rating import RatingService, parse_agreement, parse_answer, parse_closing, parse_covariates, parse_seen
from .ratelimit import IpRateLimiter
from .review import DEFAULT_LIMIT, ReviewService
from .telemetry import log_event

MAX_MESSAGE_CHARS = 4000
MAX_JSON_DEPTH = 16  # no route's body is deeper than 3


def _error(status: int, code: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status, headers=headers)


async def _json(request: Request) -> object:
    """The request's JSON, for every route. ValueError for bad JSON, for nesting past `MAX_JSON_DEPTH`, and for a string
    that neither Postgres nor the model API takes (a NUL, a lone surrogate): those are a 422, not a 500."""
    try:
        body = await request.json()
    except RecursionError:
        raise ValueError("nesting") from None
    stack = [(body, 0)]
    while stack:
        value, depth = stack.pop()
        if isinstance(value, str):
            if "\x00" in value:
                raise ValueError("NUL")
            value.encode("utf-8")  # a lone surrogate raises UnicodeEncodeError, a ValueError
        elif isinstance(value, (dict, list)):
            if depth == MAX_JSON_DEPTH:
                raise ValueError("nesting")
            inner = [*value, *value.values()] if isinstance(value, dict) else value
            stack += [(v, depth + 1) for v in inner]
    return body


def _parse(body: object, relationship_classes: frozenset[str]) -> tuple[str | None, str, datetime | None, str | None, bool]:
    """(conversation_id, message, as_of, relationship, agree) from the request body; ValueError when it is
    malformed. `relationship` is optional and must be one of the Owner's relationship classes."""
    if not isinstance(body, dict):
        raise ValueError("body")
    conversation_id, message, as_of = body.get("conversation_id"), body.get("message"), body.get("as_of")
    if conversation_id is not None:
        if not isinstance(conversation_id, str):
            raise ValueError("conversation_id")
        conversation_id = str(uuid.UUID(conversation_id))
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE_CHARS:
        raise ValueError("message")
    if as_of is not None:
        if not isinstance(as_of, str):
            raise ValueError("as_of")
        as_of = datetime.fromisoformat(as_of)
        if as_of.tzinfo is None:
            raise ValueError("as_of needs a UTC offset")
    relationship = body.get("relationship")
    if relationship is not None and (not isinstance(relationship, str) or relationship not in relationship_classes):
        raise ValueError("relationship")
    agree = body.get("agree", False)
    if not isinstance(agree, bool) or (agree and conversation_id is None):
        raise ValueError("agree")  # agreement answers a notice that a conversation already holds
    return conversation_id, message, as_of, relationship, agree


THUMBS = frozenset({"up", "down"})
THUMB_REASONS = frozenset({"not_like_owner", "wrong_fact", "off"})


def _parse_feedback(body: object) -> tuple[str, str, str | None]:
    """(turn_id, thumb, reason) from the request body; ValueError when it is malformed."""
    if not isinstance(body, dict):
        raise ValueError("body")
    turn_id, thumb, reason = body.get("turn_id"), body.get("thumb"), body.get("reason")
    if not isinstance(turn_id, str):
        raise ValueError("turn_id")
    turn_id = str(uuid.UUID(turn_id))
    if not isinstance(thumb, str) or not (reason is None or isinstance(reason, str)):
        raise ValueError("thumb")
    if thumb not in THUMBS or (reason is not None and (reason not in THUMB_REASONS or thumb != "down")):
        raise ValueError("thumb")
    return turn_id, thumb, reason


def _uuid(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str):
        raise ValueError(key)
    return str(uuid.UUID(value))


def _review_body(body: object) -> dict:
    if not isinstance(body, dict):
        raise ValueError("body")
    return body


def create_app(service: AskService, *, verifier: TokenVerifier, rate_limiter: IpRateLimiter | None = None,
               web_origins: tuple[str, ...] = (), review: ReviewService | None = None,
               grants: GrantAdminService | None = None, rating: RatingService | None = None) -> Starlette:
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
            conversation_id, message, as_of, relationship, agree = _parse(await _json(request), classes)
        except ValueError:  # includes bad JSON, a bad UUID and a bad date
            return _error(422, "invalid_request")
        if as_of is not None and isinstance(caller, GrantCaller):
            return _error(422, "invalid_request")  # a Grantee's chat is dated now: a chosen date would put it in another window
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
                "blocked": result.blocked, "disclosure_shown": result.disclosure_shown, "turn_id": result.turn_id}
        if result.notice is not None:
            body |= {"reply": None, "notice": {"version": result.notice.version, "language": result.notice.language,
                                               "text": result.notice.text}}
        return JSONResponse(body)

    async def feedback(request: Request) -> JSONResponse:
        caller, failure = await authenticate(request)
        if failure:
            return failure
        try:
            turn_id, thumb, reason = _parse_feedback(await _json(request))
        except ValueError:  # includes bad JSON and a bad UUID
            return _error(422, "invalid_request")
        try:
            await run_in_threadpool(service.thumb, caller, turn_id, thumb, reason)
        except GrantInactive:
            return _error(403, "grant_inactive")
        except TurnNotFound:
            return _error(404, "turn_not_found")
        except TurnNotRatable:
            return _error(422, "turn_not_ratable")
        return JSONResponse({"recorded": True})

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

    def rating_route(handler):
        """A rater's route: authenticate as `/v1/feedback` does, Grantee only as `/v1/withdraw` is, then the service in a worker thread."""

        async def route(request: Request) -> JSONResponse:
            caller, failure = await authenticate(request)
            if failure:
                return failure
            if not isinstance(caller, GrantCaller):
                return _error(403, "forbidden")  # the Owner does not rate: nothing is read
            try:
                call = handler(caller, await _json(request))
            except ValueError:  # includes bad JSON
                return _error(422, "invalid_request")
            try:
                return JSONResponse(await run_in_threadpool(call))
            except GrantInactive:
                return _error(403, "grant_inactive")
            except RatingRefused as e:
                return _error(e.status, e.code)

        return route

    def rating_next_call(caller, body):
        return lambda: rating.next(caller)

    def rating_agree_call(caller, body):
        version = parse_agreement(body)
        return lambda: rating.agree(caller, version)

    def rating_covariates_call(caller, body):
        texting, familiarity = parse_covariates(body)
        return lambda: rating.covariates(caller, texting, familiarity)

    def rating_answer_call(caller, body):
        answer = parse_answer(body)
        return lambda: rating.answer(caller, *answer)

    def rating_seen_call(caller, body):
        item_id, seen = parse_seen(body)
        return lambda: rating.seen(caller, item_id, seen)

    def rating_closing_call(caller, body):
        looked_up, remembered = parse_closing(body)
        return lambda: rating.closing(caller, looked_up, remembered)

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    def review_route(handler):
        """An Owner-only route (the review queue, the Grant page): authenticate, parse, call the service in a worker thread, map its errors."""

        async def route(request: Request) -> JSONResponse:
            caller, failure = await authenticate(request)
            if failure:
                return failure
            if not isinstance(caller, OwnerCaller):
                return _error(403, "forbidden")  # a Grantee's token: nothing is read
            try:
                body = _review_body(await _json(request))
                call = handler(caller, body)
            except (ValueError, TypeError, KeyError):  # includes bad JSON, a bad UUID, a bad date
                return _error(422, "invalid_request")
            try:
                return JSONResponse(await run_in_threadpool(call))
            except OwnerOnly:
                return _error(403, "forbidden")
            except ReviewClosed:
                return _error(403, "review_closed")
            except (TurnNotFound,):
                return _error(404, "turn_not_found")
            except GrantNotFound:
                return _error(404, "grant_not_found")
            except GrantAdminInvalid as e:
                return _error(422, e.code)
            except GrantAdminConflict as e:
                return _error(409, e.code)
            except VignettesUnavailable:
                return _error(404, "vignettes_unavailable")
            except TurnNotRatable:
                return _error(422, "turn_not_ratable")
            except ReviewInvalid as e:
                return _error(422, e.code if e.code != "invalid" else "invalid_request")
            except ReviewConflict as e:
                return _error(409, e.code)
            except UpstreamError:
                return _error(502, "upstream_unavailable")

        return route

    def as_of_parse(value) -> datetime | None:
        if value is None:
            return None
        parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            raise ValueError("event_date needs a UTC offset")
        return parsed

    def queue_call(caller, body):
        limit = body.get("limit", DEFAULT_LIMIT)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 100:
            raise ValueError("limit")
        return lambda: review.queue(caller, limit)

    def pair_call(caller, body):
        turn_id = _uuid(body, "turn_id")
        return lambda: review.pair(caller, turn_id)

    def pick_call(caller, body):
        turn_id, position = _uuid(body, "turn_id"), body.get("position")
        if position not in (0, 1) or isinstance(position, bool):
            raise ValueError("position")
        return lambda: review.pick(caller, turn_id, position) or {"recorded": True}

    def rewrite_call(caller, body):
        turn_id, text, tag = _uuid(body, "turn_id"), body.get("text"), body.get("tag")
        facet = body.get("facet_id")
        if not isinstance(text, str) or not isinstance(tag, str) or not (facet is None or isinstance(facet, str)):
            raise ValueError("rewrite")
        when = as_of_parse(body.get("event_date"))
        if tag != "fact" and (when is not None or facet is not None):
            raise ValueError("event_date and facet_id belong to a fact rewrite")
        return lambda: review.rewrite(caller, turn_id, text, tag, event_date=when, facet_id=facet)

    def vignette_call(caller, body):
        return lambda: review.next_vignette(caller)

    def decision_call(caller, body):
        vignette_id, choice, reason = body.get("vignette_id"), body.get("choice"), body.get("reason")
        if not isinstance(vignette_id, str) or not isinstance(choice, str) or not (reason is None or isinstance(reason, str)):
            raise ValueError("decision")
        return lambda: review.decide(caller, vignette_id, choice, reason)

    def grants_list_call(caller, body):
        return lambda: grants.list(caller)

    def grants_revoke_call(caller, body):
        grant_id = parse_grant_id(body)
        return lambda: grants.revoke(caller, grant_id)

    def grants_facets_call(caller, body):
        grant_id, facets = parse_grant_id(body), body.get("facet_ids")
        if not isinstance(facets, list) or not all(isinstance(f, str) for f in facets):
            raise ValueError("facet_ids")
        return lambda: grants.set_facets(caller, grant_id, facets)

    routes = [Route("/v1/ask", ask, methods=["POST"]), Route("/v1/feedback", feedback, methods=["POST"]),
              Route("/v1/withdraw", withdraw, methods=["POST"]), Route("/healthz", health, methods=["GET"])]
    if review is not None:
        routes += [Route(f"/v1/review/{name}", review_route(call), methods=["POST"]) for name, call in
                   (("queue", queue_call), ("pair", pair_call), ("pick", pick_call), ("rewrite", rewrite_call),
                    ("vignette", vignette_call), ("decision", decision_call))]
    if grants is not None:
        routes += [Route(f"/v1/grants/{name}", review_route(call), methods=["POST"]) for name, call in
                   (("list", grants_list_call), ("revoke", grants_revoke_call), ("facets", grants_facets_call))]
    if rating is not None:
        routes += [Route(f"/v1/rating/{name}", rating_route(call), methods=["POST"]) for name, call in
                   (("next", rating_next_call), ("agree", rating_agree_call), ("covariates", rating_covariates_call), ("answer", rating_answer_call),
                    ("seen", rating_seen_call), ("closing", rating_closing_call))]
    app = Starlette(routes=routes)
    app.add_middleware(BodyLimitMiddleware)  # innermost: it counts what the routes would read, and a 413 still passes the limiter and CORS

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
