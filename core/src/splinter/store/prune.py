"""Take out of one Owner's store what the private files no longer hold: `python -m splinter.store.prune --records records.jsonl --owner-id <uuid>`.

`splinter.store.load` only adds. Without this step a person who took their consent back, or a message that moved to the Vault, would leave
the files and still be found and quoted by the live Twin. Give every file whose Records are in the store (one `--records` each; the
`--facet` of the load does not matter). Without `--delete` it only counts. A kind of source that is in the store and in no file means a
file was forgotten, so that is refused; `--drop-kind` says it is meant. What the store writes itself (the Owner's corrections) stays.
Units cut again carry no vector until `python -m splinter.store.embedding` runs. Reads `SPLINTER_ADMIN_DATABASE_URL`. Prints counts only."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ..eval.freeze_input import RecordsError
from .load import records_of
from .postgres import PostgresRecordStore


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.store.prune", description="delete stored Records that the private files no longer hold")
    ap.add_argument("--records", type=Path, required=True, action="append", help="the ingestion CLI's --out file (private); one for each file loaded")
    ap.add_argument("--owner-id", required=True)
    ap.add_argument("--drop-kind", action="append", default=[], help="a source_kind that is in no file on purpose: all of it goes")
    ap.add_argument("--delete", action="store_true", help="delete them; without it, only count")
    args = ap.parse_args(argv)
    try:
        records = [r for path in args.records for r in records_of(path)]
    except (RecordsError, OSError) as e:
        print(f"error: {e if isinstance(e, RecordsError) else 'the records file cannot be read'}", file=sys.stderr)
        return 2
    url = os.environ.get("SPLINTER_ADMIN_DATABASE_URL")
    if not url:
        print("error: set SPLINTER_ADMIN_DATABASE_URL", file=sys.stderr)
        return 2
    import psycopg  # the `db` extra

    keep, kinds = {r.content_hash for r in records}, {r.source_kind for r in records} | set(args.drop_kind)
    with psycopg.connect(url, autocommit=True) as conn, conn.transaction():
        stored = conn.execute("select id, source_kind from records.record where owner_id = %s and not owner_correction", [args.owner_id]).fetchall()
        gone = {bytes(i): kind for i, kind in stored if bytes(i) not in keep}
        forgotten = sorted(set(gone.values()) - kinds)
        if forgotten:
            print(f"error: no file holds a Record of kind {', '.join(forgotten)}, but the store does: give that file too, or name the kind with --drop-kind",
                  file=sys.stderr)
            return 2
        if args.delete:
            PostgresRecordStore(conn, args.owner_id).remove_records(list(gone))
    print(json.dumps({"stored": len(stored), "not_in_the_files": len(gone), "by_kind": dict(Counter(gone.values())), "deleted": args.delete}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
