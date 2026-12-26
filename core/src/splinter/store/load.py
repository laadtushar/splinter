"""Load ingested Records into one Owner's store: `python -m splinter.store.load --records records.jsonl --owner-id <uuid>`.

The input is what `python -m splinter.ingestion` writes with `--out` (pseudonymised, mode 600); the Vault file has another shape
and is refused. Reads `SPLINTER_ADMIN_DATABASE_URL` (the Owner's own admin connection). Loading twice changes nothing: a
Record's id is its content hash. It adds Records and carries over a changed consent (`quotable`, `trainable`); what the file no longer
holds stays until `python -m splinter.store.prune --delete`. A file that holds a stored conversation under another name is refused and nothing is
loaded (`freeze_input.refuse_doubled`). Work calls need a Facet of their own (`facets.KEPT_APART`). New units carry no vector until `python -m splinter.store.embedding` runs. Prints counts only."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from ..eval.freeze_input import RecordsError, load_ingested, refuse_doubled
from ..privacy.process import RecordOut
from .facets import DEFAULT_FACET, KEPT_APART
from .postgres import PostgresRecordStore


def records_of(path: Path) -> list[RecordOut]:
    rows = load_ingested(path)
    if any("trainable" not in r for r in rows):
        raise RecordsError("every line needs trainable (the ingestion CLI's --out file)")
    return [RecordOut(r["source_kind"], datetime.fromisoformat(r["event_date"]), r["author"], r["thread"], r["text"],
                      bool(r["quotable"]), bool(r["trainable"]), bytes.fromhex(r["content_hash"])) for r in rows]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.store.load", description="load ingested Records into one Owner's store")
    ap.add_argument("--records", type=Path, required=True, help="the ingestion CLI's --out file (private)")
    ap.add_argument("--owner-id", required=True)
    ap.add_argument("--facet", default=DEFAULT_FACET, help=f"the Facet new Records join (default: {DEFAULT_FACET})")
    args = ap.parse_args(argv)
    try:
        records = records_of(args.records)
        apart = sorted({r.source_kind for r in records} & KEPT_APART)
        if apart and args.facet == DEFAULT_FACET:
            raise RecordsError(f"Records of kind {', '.join(apart)} never join {DEFAULT_FACET!r}, which every new Grant holds: load them from "
                               "a file of their own with --facet work")
    except (RecordsError, OSError) as e:
        print(f"error: {e if isinstance(e, RecordsError) else 'the records file cannot be read'}", file=sys.stderr)
        return 2
    url = os.environ.get("SPLINTER_ADMIN_DATABASE_URL")
    if not url:
        print("error: set SPLINTER_ADMIN_DATABASE_URL", file=sys.stderr)
        return 2
    import psycopg  # the `db` extra

    try:
        with psycopg.connect(url, autocommit=True) as conn, conn.transaction():
            new = PostgresRecordStore(conn, args.owner_id).write_records(records, facet_id=args.facet)
            refuse_doubled(conn.execute("select thread, event_date, author, text from records.record where owner_id = %s", [args.owner_id]))
    except RecordsError as e:  # raised inside the transaction, so nothing was loaded
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"records": len(records), "new": new, "facet": args.facet}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
