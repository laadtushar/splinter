"""The leak flags of the live chat turns, for the paper's counts (`splinter.eval.data_counts`). As the Owner, so RLS applies.
Only a flag's kind and outcome leave the database: no text and no Record id."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..twin.caller import Caller
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


def read_leak_flags(conn: Connection, owner_id: str, caller: Caller) -> list[tuple[str | None, list[tuple[str, str]]]]:
    """One (Grant id or None, [(kind, outcome)]) per un-erased turn with a generated reply that is not an eval replay."""
    if caller.owner_id != owner_id or caller.grant_id is not None:
        raise PermissionError("the leak flags are counted as the Owner")
    with as_caller(conn, caller):
        rows = conn.execute(
            "select t.grant_id, (select coalesce(jsonb_agg(jsonb_build_array(f ->> 'kind', f ->> 'outcome')), '[]') "
            "from jsonb_array_elements(t.leak_flags) f) from twin.twin_turn t "
            "where t.owner_id = %s and t.erased_at is null and not t.replay and t.guard_outcome <> 'paused'", [owner_id]).fetchall()
    return [(None if r[0] is None else str(r[0]), [(k, o) for k, o in r[1]]) for r in rows]
