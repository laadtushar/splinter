"""The Owner's Grant page in Postgres (spec #65 S4): list, revoke and narrow a Grant, as the Owner's own JWT.

Every statement runs through `as_caller`, so row-level security sees the Owner (`owner_all` on `access.grant`), and the
writes are the `security invoker` functions of `20261220000100_owner_grant_admin.sql`: no admin connection, no
Pseudonym key. Creating a Grant is not here: it stays in the Owner's CLI (`twin/grants.py`, `store/grants.py`), which
holds those two secrets. The revoke is the same update as `PostgresGrantAdmin.revoke`.

It returns ids, names the Owner typed, statuses, dates and Facet ids. The SQL functions do not return the email hash or
the Pseudonym, so no code path here can.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from ..twin.caller import Caller
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


@dataclass(frozen=True)
class OwnerGrantView:
    id: str
    display_name: str
    status: str
    created_at: datetime
    revoked_at: datetime | None
    facet_ids: tuple[str, ...]


class PostgresOwnerGrants:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def _own(self, caller: Caller) -> None:
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")

    def list(self, caller: Caller) -> tuple[list[OwnerGrantView], list[str]]:
        """(the Owner's Grants oldest first, the Facets a Grant may name)."""
        self._own(caller)
        with as_caller(self.conn, caller):
            grants = self.conn.execute("select id, display_name, status, created_at, revoked_at, facet_ids from access.owner_grants()").fetchall()
            facets = self.conn.execute("select facet_id from access.owner_facets()").fetchall()
        return [OwnerGrantView(str(r[0]), r[1], r[2], r[3], r[4], tuple(r[5])) for r in grants], [r[0] for r in facets]

    def revoke(self, caller: Caller, grant_id: str) -> str:
        """'revoked', 'already_revoked' or 'not_found' (unknown, or another Owner's: RLS shows none)."""
        self._own(caller)
        with as_caller(self.conn, caller):
            (code,) = self.conn.execute("select access.owner_revoke_grant(%s)", [grant_id]).fetchone()
        return code

    def set_facets(self, caller: Caller, grant_id: str, facet_ids: list[str]) -> str:
        """'ok', 'not_found', 'revoked', 'rating_only', 'empty', 'vault' or 'unknown_facet'; nothing changes unless 'ok'."""
        self._own(caller)
        with as_caller(self.conn, caller):
            (code,) = self.conn.execute("select access.owner_set_grant_facets(%s, %s)", [grant_id, facet_ids]).fetchone()
        return code
