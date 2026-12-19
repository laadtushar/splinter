"""Verify the Supabase JWT and say who is calling (spec §6 step 1).

HS256 with the project's JWT secret (env, never in the repo). The claims are forwarded to Postgres
unchanged so RLS decides what rows are visible; this module only decides which door the caller
may use. An Owner token has `app_metadata.owner_id` and no `grant_id`; a Grantee token has both.
"""

from __future__ import annotations

from typing import Any

import jwt

from .caller import OwnerCaller

AUDIENCE = "authenticated"  # Supabase's audience for signed-in users


class Unauthenticated(Exception):
    """Missing, malformed, expired or wrongly signed token: 401."""


class Forbidden(Exception):
    """A valid token that may not use this endpoint (a Grantee, another Owner, a service key): 403."""


def verify_token(token: str, secret: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, secret, algorithms=["HS256"], audience=AUDIENCE, options={"require": ["exp", "aud"]})
    except jwt.PyJWTError:
        raise Unauthenticated("invalid token") from None


def owner_caller(claims: dict[str, Any], service_owner_id: str) -> OwnerCaller:
    if claims.get("role") != "authenticated":
        raise Forbidden("not a user token")
    meta = claims.get("app_metadata") or {}
    if meta.get("grant_id"):
        raise Forbidden("Grantee tokens may not use this endpoint")  # S4 opens it to GrantCaller
    owner = str(meta.get("owner_id") or "")
    if not owner or owner != service_owner_id:
        raise Forbidden("token is not this service's Owner")
    return OwnerCaller(owner, claims)
