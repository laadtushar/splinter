"""Database size check (spec #65 §12 item 2: "Measure the size after the import, and act at 70%").

`python -m splinter.store.dbsize [--limit-mb 500] [--threshold 0.70]` prints one JSON object of numbers:
the whole database (`pg_database_size`), the three Twin schemas (`records`, `access`, `twin`: the sum of
`pg_total_relation_size` over their tables, which counts each table's indexes and TOAST), the limit, the
fraction used and whether it is at or over the threshold. It reads sizes from the catalogue and never a row, so
the output holds no text. Exit 0 under the threshold, 2 at or over it (or on a bad argument or no database).

The limit is Supabase Free's 500 MB, counted as 500 x 1024 x 1024 bytes. It is a flag, not an Owner setting:
it belongs to the hosting plan, not to the Owner, so a plan change is one flag in the workflow or the runbook.
Connection: `SPLINTER_ADMIN_DATABASE_URL`, else `DATABASE_URL`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from psycopg import Connection

SCHEMAS = ("records", "access", "twin")
MB = 1024 * 1024
DEFAULT_LIMIT_MB = 500.0  # Supabase Free
DEFAULT_THRESHOLD = 0.70  # spec #65 §12 item 2


def database_sizes(conn: Connection) -> dict:
    """Bytes only: the database total and each Twin schema's tables, indexes and TOAST."""
    total = conn.execute("select pg_database_size(current_database())").fetchone()[0]
    rows = conn.execute(
        "select n.nspname, coalesce(sum(pg_total_relation_size(c.oid)), 0)::bigint from pg_namespace n"
        " left join pg_class c on c.relnamespace = n.oid and c.relkind in ('r', 'm', 'p')"
        " where n.nspname = any(%s) group by n.nspname", [list(SCHEMAS)]).fetchall()
    by = dict(rows)
    return {"database_bytes": int(total), "schema_bytes": {s: int(by.get(s, 0)) for s in SCHEMAS}}


def report(conn: Connection, *, limit_mb: float = DEFAULT_LIMIT_MB, threshold: float = DEFAULT_THRESHOLD) -> dict:
    if limit_mb <= 0 or not 0 < threshold <= 1:
        raise ValueError("limit_mb must be positive and threshold in (0, 1]")
    out = database_sizes(conn)
    limit = int(limit_mb * MB)
    used = out["database_bytes"] / limit
    return out | {"limit_bytes": limit, "used_fraction": round(used, 4), "threshold": threshold, "over_threshold": used >= threshold}


def main(argv: Sequence[str] | None = None) -> int:
    """python -m splinter.store.dbsize [--limit-mb N] [--threshold F]. Exit 2 at or over the threshold."""
    import argparse
    import json
    import os
    import sys

    ap = argparse.ArgumentParser(prog="splinter.store.dbsize", description="report database size against the plan limit; numbers only")
    ap.add_argument("--limit-mb", type=float, default=DEFAULT_LIMIT_MB, help="the plan's database limit in MB (default 500, Supabase Free)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="exit 2 at or above this fraction of the limit (default 0.70)")
    args = ap.parse_args(argv)
    url = os.environ.get("SPLINTER_ADMIN_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not url:
        print("error: set SPLINTER_ADMIN_DATABASE_URL (or DATABASE_URL)", file=sys.stderr)
        return 2
    import psycopg

    try:
        with psycopg.connect(url, autocommit=True) as conn:
            out = report(conn, limit_mb=args.limit_mb, threshold=args.threshold)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return 2 if out["over_threshold"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
