"""Grants, consent and withdrawal, as the caller (spec §4.2, §6 steps 1 to 3, §8).

Every statement runs through `as_caller`: the Grantee's own JWT, so row-level security sees the
Grantee and nobody else. Like Records and turns, nothing outside `splinter/store` opens a connection.
The two writes that need more than a Grantee's own-row rights (withdrawal, the turn counts) are
narrow `security definer` SQL functions in `20261219000700_friend_gate.sql` that take their
identity from the JWT, not from arguments.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from ..twin.caller import Caller, GrantCaller
from ..twin.seams import GranteeLabel, GrantRecord
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


class PostgresAccessStore:
    """The `GrantStore` seam over `access.*`, plus the consent writes."""

    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def get(self, caller: GrantCaller) -> GrantRecord | None:
        """The caller's own Grant row whatever its status, or None when RLS shows none (no such Grant,
        or one of another Owner). This is the first statement of a Grantee's turn and reads nothing in
        `records.*`; the caller decides what a non-`active` status means."""
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")
        with as_caller(self.conn, caller):
            row = self.conn.execute(
                "select id, owner_id, facet_ids, status, grantee_pseudonym, grantee_display_name from access.grant "
                "where id = %s and owner_id = %s", [caller.grant_id, self.owner_id]).fetchone()
        if row is None:
            return None
        return GrantRecord(str(row[0]), str(row[1]), frozenset(row[2]), row[3], GranteeLabel(row[4], row[5]))

    def agree(self, caller: GrantCaller, conversation_id: str, *, scope_version: str, notice_version: str, language: str,
              purpose: str) -> None:
        """One `agreed` consent record and the conversation's notice fields, in one transaction."""
        with as_caller(self.conn, caller):
            self.conn.execute(
                "insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, "
                "event, conversation_id) values (%s, %s, 'twin_chat', %s, %s, %s, %s, 'agreed', %s)",
                [self.owner_id, caller.grant_id, scope_version, notice_version, language, purpose, conversation_id])
            done = self.conn.execute(
                "update twin.conversation set notice_version = %s, language = %s, agreed_at = now() "
                "where id = %s and owner_id = %s and grant_id = %s",
                [notice_version, language, conversation_id, self.owner_id, caller.grant_id])
            if done.rowcount != 1:
                raise LookupError("conversation")  # rolls the consent record back with it

    def withdraw(self, caller: GrantCaller, *, scope_version: str, notice_version: str, language: str, purpose: str) -> bool:
        """The one withdrawal action (`access.withdraw_grant`). False when the Grant was not active."""
        with as_caller(self.conn, caller):
            (done,) = self.conn.execute("select access.withdraw_grant(%s, %s, %s, %s)",
                                        [scope_version, notice_version, language, purpose]).fetchone()
        return bool(done)

    def turns_today(self, caller: Caller, day_start: datetime) -> tuple[int, int]:
        """(this caller's own turns, all turns of this Owner) since `day_start`: finished and failed ones, paused and replayed not."""
        with as_caller(self.conn, caller):
            row = self.conn.execute("select grant_turns, owner_turns from twin.turns_today(%s)", [day_start]).fetchone()
        return row[0], row[1]
