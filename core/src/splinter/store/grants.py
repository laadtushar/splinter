"""Grant administration for the Owner's CLI (`splinter.twin.grants`): create, list, revoke, find.

Runs on the Owner's machine over the Owner's own admin connection, never in the served app: the served
app reads a Grant only as the Grantee (`store/access.py`). It is in `store/` because only this package
opens database connections. It prints and returns ids and counts, never an email or a Pseudonym.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from .facets import RESERVED_VAULT_FACET

if TYPE_CHECKING:
    from psycopg import Connection



class GrantExists(Exception):
    """A Grant for this email already exists for the Owner."""


@dataclass(frozen=True)
class GrantRow:
    id: str
    status: str
    facet_count: int
    created_at: datetime
    revoked_at: datetime | None
    kind: str  # 'grantee' | 'stranger' (rating only)


class PostgresGrantAdmin:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def facets_in_use(self) -> list[str]:
        """Every Facet the Owner's Records use, except the reserved Vault name: what a Grant may name."""
        rows = self.conn.execute("select distinct facet_id from records.record where owner_id = %s and lower(facet_id) <> %s order by 1",
                                 [self.owner_id, RESERVED_VAULT_FACET]).fetchall()
        return [r[0] for r in rows]

    def insert(self, *, email_hash: str, pseudonym: str, display_name: str, facet_ids: list[str], kind: str = "grantee") -> str:
        """The new Grant's id (status `invited`). The caller's transaction decides whether it stays."""
        row = self.conn.execute(
            "insert into access.grant (owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, kind) "
            "values (%s, %s, %s, %s, %s, %s) on conflict (owner_id, grantee_email_hash) do nothing returning id",
            [self.owner_id, email_hash, pseudonym, display_name, facet_ids, kind]).fetchone()
        if row is None:
            raise GrantExists
        return str(row[0])

    def list(self) -> list[GrantRow]:
        rows = self.conn.execute("select id, status, cardinality(facet_ids), created_at, revoked_at, kind from access.grant "
                                 "where owner_id = %s order by created_at, id", [self.owner_id]).fetchall()
        return [GrantRow(str(r[0]), r[1], r[2], r[3], r[4], r[5]) for r in rows]

    def open_grant(self, email_hash: str) -> str | None:
        """The id of the Owner's active or invited Grant for this email, or None."""
        row = self.conn.execute("select id from access.grant where owner_id = %s and grantee_email_hash = %s and status <> 'revoked'",
                                [self.owner_id, email_hash]).fetchone()
        return None if row is None else str(row[0])

    def revoke(self, grant_id: str) -> bool:
        """False when the Owner has no such Grant or it is already revoked."""
        done = self.conn.execute("update access.grant set status = 'revoked', revoked_at = now() "
                                 "where id = %s and owner_id = %s and status <> 'revoked'", [grant_id, self.owner_id])
        return done.rowcount == 1
