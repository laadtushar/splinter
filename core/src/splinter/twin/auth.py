"""Verify the Supabase JWT and say who is calling (spec §6 step 1).

Two kinds of Supabase signing key, chosen per token by its header `alg`:

* Asymmetric (ES256/RS256), the default for new Supabase projects: the public keys come from the
  project's JWKS endpoint (`<SUPABASE_URL>/auth/v1/.well-known/jwks.json`), cached in process and
  re-fetched once when a token names a `kid` the cache lacks (key rotation). `iss` must be the
  project's Auth URL.
* Legacy HS256 with the project's shared JWT secret, accepted only when that secret is configured
  (projects not yet migrated, and old tokens during a migration).

An HS256 token is never checked against a JWKS key and an asymmetric token never against the secret,
so a public key cannot be used as an HMAC secret (algorithm confusion). The claims are forwarded to
Postgres unchanged so RLS decides what rows are visible; this module only decides which door the
caller may use. An Owner token has `app_metadata.owner_id` and no `grant_id`; a Grantee token has both.
"""

from __future__ import annotations

import uuid
from typing import Any

import jwt

from .caller import Caller, GrantCaller, OwnerCaller

AUDIENCE = "authenticated"  # Supabase's audience for signed-in users
ASYMMETRIC_ALGS = ("ES256", "RS256")  # what Supabase signing keys use
JWKS_CACHE_SECONDS = 600  # Supabase's edge caches the JWKS for 10 minutes; a new standby key is published before it signs


class Unauthenticated(Exception):
    """Missing, malformed, expired or wrongly signed token: 401."""


class Forbidden(Exception):
    """A valid token that may not use this endpoint (a Grantee, another Owner, a service key): 403."""


class AuthUnavailable(Exception):
    """The JWKS endpoint could not be reached, so no asymmetric token can be checked: 503."""


class TokenVerifier:
    """Checks a bearer token's signature, `exp`, `aud` (and `iss` for asymmetric keys); returns its claims."""

    def __init__(self, *, supabase_url: str | None = None, legacy_secret: str | None = None,
                 jwks_client: jwt.PyJWKClient | None = None):
        if not supabase_url and not legacy_secret:
            raise ValueError("configure SUPABASE_URL (signing keys), SUPABASE_JWT_SECRET (legacy), or both")
        if jwks_client is not None and not supabase_url:
            raise ValueError("a JWKS client needs supabase_url, which fixes the expected issuer")
        self._secret = legacy_secret or None
        self._issuer = f"{supabase_url.rstrip('/')}/auth/v1" if supabase_url else None
        self._jwks = jwks_client or (
            jwt.PyJWKClient(f"{self._issuer}/.well-known/jwks.json", cache_keys=False, lifespan=JWKS_CACHE_SECONDS, timeout=5)
            if self._issuer else None)

    def verify(self, token: str) -> dict[str, Any]:
        try:
            alg = jwt.get_unverified_header(token).get("alg")
        except jwt.PyJWTError:
            raise Unauthenticated("malformed token") from None
        if alg == "HS256" and self._secret:
            key, algs, issuer = self._secret, ["HS256"], None
        elif alg in ASYMMETRIC_ALGS and self._jwks is not None:
            try:
                key = self._jwks.get_signing_key_from_jwt(token).key
            except jwt.PyJWKClientConnectionError:
                raise AuthUnavailable("JWKS unreachable") from None
            except jwt.PyJWTError:  # unknown kid after one refresh, or a malformed key set
                raise Unauthenticated("unknown signing key") from None
            algs, issuer = [alg], self._issuer
        else:
            raise Unauthenticated("algorithm not accepted")
        require = ["exp", "aud"] + (["iss"] if issuer else [])
        try:
            return jwt.decode(token, key, algorithms=algs, audience=AUDIENCE, issuer=issuer, options={"require": require})
        except jwt.PyJWTError:
            raise Unauthenticated("invalid token") from None


def caller_from_claims(claims: dict[str, Any], service_owner_id: str) -> Caller:
    """The Owner (no `grant_id`) or a Grantee (`grant_id`) of this service's Owner. Whether a Grantee's
    Grant is still active is not decided here: the token only names it (`GrantInactive`, 403, later)."""
    if claims.get("role") != "authenticated":
        raise Forbidden("not a user token")
    meta = claims.get("app_metadata") or {}
    owner = str(meta.get("owner_id") or "")
    if not owner or owner != service_owner_id:
        raise Forbidden("token is not this service's Owner")
    grant = str(meta.get("grant_id") or "")
    if grant:
        try:
            grant = str(uuid.UUID(grant))
        except ValueError:
            raise Forbidden("grant_id is not a UUID") from None
        return GrantCaller(owner, grant, claims)
    return OwnerCaller(owner, claims)
