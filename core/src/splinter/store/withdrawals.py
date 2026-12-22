"""Read-only source for the withdrawal counts (`splinter.eval.data_counts`): one row per rater whose data a withdrawal erased, as
their Grant's kind and the tombstone's counts, read as the Owner so row-level security applies. No Grant id, name or date is read
out. A withdrawal's tombstone is what `access.withdraw_grant` already keeps; nothing new is retained.

It is in `store/` because only this package opens database connections.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..twin.caller import Caller
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


def read_withdrawals(conn: Connection, owner_id: str, caller: Caller) -> list[tuple[str, int, int, int]]:
    if caller.owner_id != owner_id or caller.grant_id is not None:
        raise PermissionError("the withdrawals are counted as the Owner")
    with as_caller(conn, caller):
        rows = conn.execute(
            "select g.kind, sum(t.conversations), sum(t.turns), sum(t.feedback) from access.erasure_tombstone t "
            "join access.grant g on g.id = t.grant_id and g.owner_id = t.owner_id where t.owner_id = %s group by g.id, g.kind", [owner_id]).fetchall()
    return [(r[0], int(r[1]), int(r[2]), int(r[3])) for r in rows]
