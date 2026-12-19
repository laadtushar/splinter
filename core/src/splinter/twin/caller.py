"""Who is calling the Twin core (spec §3, §6 step 1).

Only the Owner exists in S1. A Grantee caller (`GrantCaller`, S4) is a second dataclass with the
same three members, so `RecordStore.retrieve(caller, ...)` and the turn log take either one
without changing their signatures: they read `owner_id` and `jwt_claims()`, nothing else.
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
