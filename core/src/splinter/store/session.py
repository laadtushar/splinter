"""Run SQL as the caller (spec §6 step 1, `ask_uses_caller_jwt`).

Supabase's PostgREST sets the role and `request.jwt.claims` per request; the Twin core does the
same on its own connection so row-level security sees the caller, not the core. Both are
transaction-local (`set local`, `set_config(..., true)`), so a pooled or reused connection never
carries one caller's identity into the next request.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from psycopg import sql

from ..twin.caller import Caller

if TYPE_CHECKING:
    from psycopg import Connection

CALLER_ROLE = "authenticated"


@contextmanager
def as_caller(conn: Connection, caller: Caller) -> Iterator[Connection]:
    with conn.transaction():
        conn.execute(sql.SQL("set local role {}").format(sql.Identifier(CALLER_ROLE)))
        conn.execute("select set_config('request.jwt.claims', %s, true)", [json.dumps(dict(caller.jwt_claims()))])
        conn.execute("select set_config('search_path', 'public, extensions', true)")  # `<=>` and pg_trgm operators
        yield conn
