"""Who is calling the Twin core (spec §3, §6 step 1): the Owner or a Grantee.

`OwnerCaller` and `GrantCaller` have the same three members, so `RecordStore.retrieve(caller, ...)` and
the turn log take either one: they read `owner_id`, `grant_id` and `jwt_claims()`, nothing else. Both
carry the verified claims, which are forwarded to Postgres so row-level security sees the caller.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Caller(Protocol):
    @property
    def owner_id(self) -> str: ...

    @property
    def grant_id(self) -> str | None: ...

    def jwt_claims(self) -> Mapping[str, Any]:
        """The verified claims, forwarded to Postgres as `request.jwt.claims` so RLS applies."""


@dataclass(frozen=True)
class OwnerCaller:
    """The Owner's verified Supabase JWT: `app_metadata.owner_id`, no `grant_id`."""

    owner_id: str
    claims: Mapping[str, Any]

    @property
    def grant_id(self) -> None:
        return None

    def jwt_claims(self) -> Mapping[str, Any]:
        return self.claims


@dataclass(frozen=True)
class GrantCaller:
    """A Grantee's verified Supabase JWT: `app_metadata.owner_id` and `app_metadata.grant_id`. Holding one
    proves nothing about the Grant's state: the core reads the Grant row as this caller before any
    other read, and a revoked, expired or missing Grant is `GrantInactive`."""

    owner_id: str
    grant_id: str
    claims: Mapping[str, Any]

    def jwt_claims(self) -> Mapping[str, Any]:
        return self.claims
