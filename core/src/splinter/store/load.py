"""Load ingested Records into one Owner's store: `python -m splinter.store.load --records records.jsonl --owner-id <uuid> (--frozen manifest.json --expect-sha256 <sha> | --before-freeze)`.

The input is what `python -m splinter.ingestion` writes with `--out` (pseudonymised, mode 600); the Vault file has another shape
and is refused. Reads `SPLINTER_ADMIN_DATABASE_URL` (the Owner's own admin connection). Loading twice changes nothing: a
Record's id is its content hash. It adds Records and carries over a changed consent (`quotable`, `trainable`); what the file no longer
holds stays until `python -m splinter.store.prune --delete`. A file that holds a stored conversation under another name is refused and nothing is
loaded (`freeze_input.refuse_doubled`). After the freeze it needs the manifest, and refuses a file that lacks a stored sealed test item of a
kind it holds (`sealed`): give each kind of source whole. Work calls need a Facet of their own (`facets.KEPT_APART`). New units carry no vector until `python -m splinter.store.embedding` runs. Prints counts only."""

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
from .sealed import FreezeError, add_frozen_args, frozen_from, refuse_missing, sealed_ids, withdrawn_items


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
    add_frozen_args(ap)
    args = ap.parse_args(argv)
    try:
        frozen = frozen_from(args)
        records = records_of(args.records)
        apart = sorted({r.source_kind for r in records} & KEPT_APART)
        if apart and args.facet == DEFAULT_FACET:
            raise RecordsError(f"Records of kind {', '.join(apart)} never join {DEFAULT_FACET!r}, which every new Grant holds: load them from "
                               "a file of their own with --facet work")
    except (RecordsError, FreezeError, OSError) as e:
        print(f"error: {e if not isinstance(e, OSError) else 'the records file cannot be read'}", file=sys.stderr)
        return 2
    url = os.environ.get("SPLINTER_ADMIN_DATABASE_URL")
    if not url:
        print("error: set SPLINTER_ADMIN_DATABASE_URL", file=sys.stderr)
        return 2
    import psycopg  # the `db` extra

    try:
        with psycopg.connect(url, autocommit=True) as conn, conn.transaction():
            if frozen is not None:  # a load only adds, so a sealed item under a new id would sit beside the old one: look in the file
                sealed = conn.execute("select id from records.record where owner_id = %s and source_kind = any(%s) and id = any(%s)",
                                      [args.owner_id, sorted({r.source_kind for r in records}), [bytes.fromhex(i) for i in sealed_ids(frozen)]])
                refuse_missing({bytes(i).hex() for (i,) in sealed}, (r.content_hash.hex() for r in records), "this file", allowed=withdrawn_items())
            new = PostgresRecordStore(conn, args.owner_id).write_records(records, facet_id=args.facet)
            refuse_doubled(conn.execute("select thread, event_date, author, text from records.record where owner_id = %s", [args.owner_id]))
    except (RecordsError, FreezeError) as e:  # raised inside the transaction, so nothing was loaded
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"records": len(records), "new": new, "facet": args.facet}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
