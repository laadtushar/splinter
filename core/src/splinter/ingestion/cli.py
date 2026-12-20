"""Command line: parse one export, pseudonymise it and write Records as JSON lines.

    python -m splinter.ingestion --source gmail --input All-mail.mbox \\
        --owner-address me@example.com [--owner-address other@example.com] \\
        --exclude exclusions.txt --out records.jsonl --key-file pseudonym.key [--vault-out vault.jsonl]

Raw text is read, passed through Privacy (`process`) and only then written, so the output holds
Pseudonyms, never an address, phone number or contact name. Owner Records that the sensitive-topic
word list matches go to `--vault-out` (or are counted and dropped when it is not given), never to
`--out`. The pseudonym key must be the Owner's own, the same on every run (`--key-file`, or the
SPLINTER_PSEUDONYM_KEY_FILE environment variable).

`--source gmail` Records carry `counterparts`, the Pseudonyms of the people the mail was written
to. `--source elicitation` reads a folder holding `elicitation.jsonl` (the Owner's own answers to
questionnaires and interviews); its Records are the Owner's alone, so it takes no `--owner-address`
or `--exclude` and its Records carry no `counterparts`.

    python -m splinter.ingestion --source elicitation --input answers/ --out records.jsonl \\
        --key-file pseudonym.key [--vault-out vault.jsonl]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

from ..privacy.detect import Contact, Detector
from ..privacy.process import RecordOut, VaultItem, process
from ..privacy.pseudonyms import Pseudonymiser, normalise_name
from .ingest import UnknownFormat, ingest
from .parsers.elicitation import ElicitationParser
from .parsers.gmail import GmailMboxParser, load_exclusions, recipient_contacts

SOURCES = ("gmail", "elicitation")


def _row(x: RecordOut | VaultItem, extra: dict) -> str:
    d = dataclasses.asdict(x) | extra
    d["event_date"] = x.event_date.isoformat()
    d["content_hash"] = x.content_hash.hex()
    return json.dumps(d, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.ingestion", description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=SOURCES)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--owner-address", action="append", default=[], dest="owners", metavar="ADDRESS",
                    help="the Owner's own address (required for gmail)")
    ap.add_argument("--exclude", type=Path, help="file of domains and addresses whose mail is never imported (required for gmail)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--vault-out", type=Path)
    ap.add_argument("--key-file", type=Path, default=os.environ.get("SPLINTER_PSEUDONYM_KEY_FILE"))
    args = ap.parse_args(argv)

    gmail = args.source == "gmail"
    if gmail and not args.owners:
        ap.error("--owner-address is required for --source gmail")
    if gmail and args.exclude is None:
        ap.error("--exclude is required for --source gmail (an empty file means no exclusions)")
    if not gmail and (args.owners or args.exclude is not None):
        ap.error(f"--owner-address and --exclude apply only to --source gmail, not {args.source}")
    if args.key_file is None:
        ap.error("--key-file (or SPLINTER_PSEUDONYM_KEY_FILE) is required")
    pseudonyms = Pseudonymiser(Path(args.key_file).read_bytes())
    owners = frozenset(a.strip().lower() for a in args.owners)
    parser = GmailMboxParser(exclusions=load_exclusions(args.exclude)) if gmail else ElicitationParser()

    raw = []
    try:
        report = ingest(args.input, owner_handles=owners, tz=ZoneInfo("UTC"), seen_hashes=set(), write=raw.append,
                        parsers=[parser])
    except UnknownFormat as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    contacts = ([Contact(addr, aliases) for addr, aliases in sorted(recipient_contacts(args.input, owners).items())]
                if gmail else [])
    detector = Detector(contacts)
    identity = {c.handle: c.identity for c in contacts}
    written = vaulted = 0
    vault_fh = args.vault_out.open("w", encoding="utf-8") if args.vault_out else None
    try:
        with args.out.open("w", encoding="utf-8") as out:
            for r in raw:
                people = [pseudonyms.for_identity(identity.get(a, "contact:" + normalise_name(a))) for a in r.counterparts]
                extra = {"counterparts": people}

                def write(x: RecordOut, extra=extra) -> None:
                    out.write(_row(x, extra) + "\n")

                def vault(x: VaultItem, extra=extra) -> None:
                    if vault_fh:
                        vault_fh.write(_row(x, extra) + "\n")

                rep = process([r], detector=detector, pseudonyms=pseudonyms, consent={}, write=write, vault=vault)
                written += rep.records_written
                vaulted += rep.vault_items
    finally:
        if vault_fh:
            vault_fh.close()
    print(f"{parser.source_kind}: parsed {report.parsed}, duplicate {report.duplicate}, failed {report.failed}; "
          f"written {written}, vault {vaulted}", file=sys.stderr)
    return 0 if not report.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
