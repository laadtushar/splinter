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

Chat and document sources (issue #48). `--source whatsapp|instagram|linkedin|documents` each pass the parser what it
needs: `--owner-handle` (repeatable; the Owner's own name as the export writes it, required except for documents, where
it only labels the author), and `--tz` (an IANA zone, required for whatsapp and instagram, whose times are zone-bound;
LinkedIn and document dates carry their own zone, so `--tz` is refused for them).

    python -m splinter.ingestion --source instagram --input inbox/ --owner-handle "Owner A" --tz Europe/London \\
        --exclude chat-exclusions.json --out records.jsonl --key-file pseudonym.key --coverage coverage.json

`--input` is one chat (a WhatsApp .txt or .zip, an Instagram thread folder) or a folder of them; the LinkedIn export
folder and the documents folder (with `documents.json`) are one input each. Consent gate: the chat sources require
`--exclude`, a JSON file naming the chats left out (`chat_exclusions.py` for the format; an empty file means none, and a
missing flag is refused). An excluded WhatsApp or Instagram chat is never opened; an excluded LinkedIn conversation is
dropped before Privacy sees it; both are only counted. An entry that matches no chat is an error, so a misspelt name
cannot import the chat it was meant to leave out. `documents` takes no `--exclude` (the Owner's own writing).
Counterparts in the chats that stay are kept as `--counterpart-consent` says, which a chat source must give (`none`,
`context-only`: kept, pseudonymised, never quotable or trained on, or `full`). `--out`, `--vault-out` and `--coverage` are
refused inside the public repo. Thread labels are replaced by Pseudonyms before Privacy runs, so no chat or file name is
written.

`--coverage OUT.json` (the report is always printed to stdout) writes, per source_kind, counts and the months between
the first and last event, with no text, name, handle, thread or exclusion reason; mode 600, and a path inside the public
repo is refused. Google Takeout mail is the same gmail path: `--source gmail --input "All mail Including Spam and
Trash.mbox"`; spam and trash labels are skipped by the parser. No other Takeout product has a parser.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

from ..feedback.export import PublicRepoError
from ..privacy.detect import Contact, Detector
from ..privacy.process import RecordOut, VaultItem, process
from ..privacy.pseudonyms import Pseudonymiser, normalise_name
from .chat_exclusions import CHAT_SOURCES, ChatExclusions, ExclusionError, load_chat_exclusions
from .coverage import Coverage, check_path, write_report
from .ingest import ImportReport, UnknownFormat, ingest
from .model import RawRecord
from .parsers.documents import DocumentsParser
from .parsers.elicitation import ElicitationParser
from .parsers.gmail import GmailMboxParser, load_exclusions, recipient_contacts
from .parsers.instagram import InstagramParser
from .parsers.linkedin import LinkedInParser
from .parsers.whatsapp import WhatsAppParser

SOURCES = ("gmail", "elicitation", "whatsapp", "instagram", "linkedin", "documents")
ZONE_SOURCES = ("whatsapp", "instagram")
HANDLE_SOURCES = ("whatsapp", "instagram", "linkedin", "documents")


def _row(x: RecordOut | VaultItem, extra: dict) -> str:
    d = dataclasses.asdict(x) | extra
    d["event_date"] = x.event_date.isoformat()
    d["content_hash"] = x.content_hash.hex()
    return json.dumps(d, ensure_ascii=False)


def _units(source: str, parser, path: Path) -> list[tuple[str | None, Path]]:
    """The chats in `--input`: itself when the parser recognises it, else its children that it recognises."""
    if source == "linkedin" or parser.detect(path):
        name = path.parent.name if path.is_file() and source == "instagram" else path.stem if source == "whatsapp" else path.name
        return [(name, path)]
    if path.is_dir() and source in ZONE_SOURCES:
        return [(c.stem if source == "whatsapp" else c.name, c) for c in sorted(path.iterdir()) if parser.detect(c)]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.ingestion", description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=SOURCES)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--owner-address", action="append", default=[], dest="owners", metavar="ADDRESS",
                    help="the Owner's own address (required for gmail)")
    ap.add_argument("--owner-handle", action="append", default=[], dest="handles", metavar="NAME",
                    help="the Owner's own name as the export writes it (whatsapp, instagram, linkedin; optional for documents)")
    ap.add_argument("--tz", help="IANA zone of the export's times (whatsapp, instagram)")
    ap.add_argument("--exclude", type=Path, help="gmail: file of domains and addresses never imported; whatsapp, instagram, "
                    "linkedin: JSON file of chats left out (required; an empty file means none)")
    ap.add_argument("--counterpart-consent", choices=("none", "context-only", "full"), default=None,
                    help="what the chats that stay allow of the other people's messages (required for chat sources: consent is stated, never assumed)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--vault-out", type=Path)
    ap.add_argument("--coverage", type=Path, help="write the aggregate date-coverage report here (mode 600, outside the public repo)")
    ap.add_argument("--key-file", type=Path, default=os.environ.get("SPLINTER_PSEUDONYM_KEY_FILE"))
    args = ap.parse_args(argv)

    source = args.source
    gmail, chat = source == "gmail", source in CHAT_SOURCES
    if gmail and not args.owners:
        ap.error("--owner-address is required for --source gmail")
    if not gmail and args.owners:
        ap.error(f"--owner-address applies only to --source gmail, not {source}")
    if source not in HANDLE_SOURCES and args.handles:
        ap.error(f"--owner-handle applies only to whatsapp, instagram, linkedin and documents, not {source}")
    if chat and not args.handles:
        ap.error(f"--owner-handle is required for --source {source}")
    if source not in ZONE_SOURCES and args.tz is not None:
        ap.error(f"--tz applies only to whatsapp and instagram, not {source}")
    if source in ZONE_SOURCES and args.tz is None:
        ap.error(f"--tz is required for --source {source}")
    if gmail and args.exclude is None:
        ap.error("--exclude is required for --source gmail (an empty file means no exclusions)")
    if chat and args.exclude is None:
        ap.error(f"--exclude is required for --source {source} (a JSON file of the chats left out; an empty file means none)")
    if not (gmail or chat) and args.exclude is not None:
        ap.error(f"--exclude applies only to gmail, whatsapp, instagram and linkedin, not {source}")
    if chat and args.counterpart_consent is None:
        ap.error(f"--counterpart-consent is required for --source {source} (none, context-only or full: what the Counterparts agreed to)")
    if not chat and args.counterpart_consent is not None:
        ap.error(f"--counterpart-consent applies only to whatsapp, instagram and linkedin, not {source}")
    if args.key_file is None:
        ap.error("--key-file (or SPLINTER_PSEUDONYM_KEY_FILE) is required")
    try:
        tz = ZoneInfo(args.tz) if args.tz else ZoneInfo("UTC")
    except (KeyError, ValueError, OSError):
        ap.error(f"--tz {args.tz!r} is not an IANA time zone")
    for flag, path in (("--out", args.out), ("--vault-out", args.vault_out), ("--coverage", args.coverage)):
        if path is None:
            continue
        try:
            check_path(path)
        except PublicRepoError as exc:
            ap.error(f"{flag}: {exc}")
    chat_exclusions: ChatExclusions | None = None
    if chat:
        try:
            chat_exclusions = load_chat_exclusions(args.exclude, source)
        except ExclusionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    pseudonyms = Pseudonymiser(Path(args.key_file).read_bytes())
    owners = frozenset(a.strip().lower() for a in args.owners) if gmail else frozenset(h.strip() for h in args.handles)
    parser = {"gmail": lambda: GmailMboxParser(exclusions=load_exclusions(args.exclude) if gmail else None),
              "elicitation": ElicitationParser, "whatsapp": WhatsAppParser, "instagram": InstagramParser,
              "linkedin": LinkedInParser, "documents": DocumentsParser}[source]()
    cov = Coverage(parser.source_kind)

    def is_excluded(r: RawRecord) -> bool:
        if chat_exclusions is None or source == "whatsapp":
            return False
        if source == "linkedin" and r.source_kind != "linkedin_message":
            return False
        hit = chat_exclusions.matches(r.thread_ref.rsplit("/", 1)[-1])
        cov.records_excluded += hit
        return hit

    raw: list[RawRecord] = []
    report = ImportReport(source_kind=parser.source_kind)
    seen: set[bytes] = set()
    try:
        if chat:
            units = _units(source, parser, args.input)
            if not units:
                raise UnknownFormat(f"no {source} chat found in {args.input.name}")
            cov.chats = len(units)
            for key, unit in units:
                if source != "linkedin" and chat_exclusions.matches(key):
                    cov.chats_excluded += 1
                    continue
                part = ingest(unit, owner_handles=owners, tz=tz, seen_hashes=seen, write=raw.append, is_excluded=is_excluded,
                              parsers=[parser])
                for f in ("parsed", "duplicate", "excluded", "failed"):
                    setattr(report, f, getattr(report, f) + getattr(part, f))
        else:
            report = ingest(args.input, owner_handles=owners, tz=tz, seen_hashes=seen, write=raw.append, parsers=[parser])
    except UnknownFormat as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if chat_exclusions is not None and chat_exclusions.unmatched():
        print(f"error: {chat_exclusions.unmatched()} exclusion(s) for {source} match no chat in the input; nothing written "
              "(a misspelt name would import the chat it was meant to leave out)", file=sys.stderr)
        return 2

    if source == "linkedin":
        cov.chats = len({r.thread_ref for r in raw if r.source_kind == "linkedin_message"})  # conversations kept
    if chat:
        # A chat's own name can carry a person's name and Privacy only finds names it knows, so the thread label is replaced
        # by a keyed Pseudonym; a counterpart's messages are kept as `--counterpart-consent` allows.
        raw = [dataclasses.replace(r, thread_ref=pseudonyms.for_identity(f"thread:{source}:{r.thread_ref}")) for r in raw]
    elif source == "documents":
        raw = [dataclasses.replace(r, thread_ref=pseudonyms.for_identity(f"thread:{source}:{r.thread_ref}")) for r in raw]
    counterparts = sorted({r.author_handle for r in raw if r.author_role == "counterpart"}) if chat else []
    contacts = ([Contact(addr, aliases) for addr, aliases in sorted(recipient_contacts(args.input, owners).items())]
                if gmail else [Contact(h) for h in counterparts])
    consent = {c.identity: args.counterpart_consent for c in contacts} if chat else {}
    detector = Detector(contacts)
    identity = {c.handle: c.identity for c in contacts}
    written = vaulted = 0
    vault_fh = args.vault_out.open("w", encoding="utf-8") if args.vault_out else None
    try:
        with args.out.open("w", encoding="utf-8") as out:
            for r in raw:
                cov.parsed(r.source_kind, r.event_date)
                people = [pseudonyms.for_identity(identity.get(a, "contact:" + normalise_name(a))) for a in r.counterparts]
                extra = {"counterparts": people}

                def write(x: RecordOut, extra=extra) -> None:
                    out.write(_row(x, extra) + "\n")

                def vault(x: VaultItem, extra=extra) -> None:
                    if vault_fh:
                        vault_fh.write(_row(x, extra) + "\n")

                rep = process([r], detector=detector, pseudonyms=pseudonyms, consent=consent, write=write, vault=vault)
                written += rep.records_written
                vaulted += rep.vault_items
                cov.outcome(r.source_kind, written=rep.records_written, vault=rep.vault_items,
                            consent=rep.dropped_by_consent, rule=rep.dropped_by_rule)
    finally:
        if vault_fh:
            vault_fh.close()
    print(f"{parser.source_kind}: parsed {report.parsed}, duplicate {report.duplicate}, failed {report.failed}; "
          f"written {written}, vault {vaulted}", file=sys.stderr)
    print("\n".join(cov.lines()))
    if args.coverage is not None:
        write_report(args.coverage, cov)
    return 0 if not report.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
