"""Take the Owner's own words out of a Gmail export, on the computer that holds it. The mailbox itself never leaves it.

A Google Takeout mailbox is many GB, and most of it is other people's mail and attachments. This writes the small part the
import may use, in two runs, so that mail the Owner excludes is never copied anywhere:

  python gmail_sent.pyz "All mail Including Spam and Trash.mbox"
      writes recipients.csv: whom the Owner wrote to (address, names, number of messages, first and last day, and the Owner's
      own address used). No message text. From it the Owner decides which addresses and domains are never imported.
  python gmail_sent.pyz "All mail Including Spam and Trash.mbox" --never gmail.txt
      writes sent-01.mbox.zip, sent-02.mbox.zip and so on, each under 10 MB: for every message the import would take, the
      headers it needs and the Owner's own words. No subject, attachment, quoted text or received mail, and nothing to
      anyone in gmail.txt (one address or domain per line, `#` for a comment). counts.json beside them says how many messages were
      written and how many the list left out, which the study reports.

The Owner's addresses are the senders of the messages Gmail labelled "Sent"; `--me ADDRESS` (repeatable) names them instead.
Without a mailbox argument the one .mbox file in the current folder is read. The files go to a new folder `splinter-gmail`
beside the mailbox (`--out`), are never overwritten, and nothing is sent anywhere.

It uses the parser's own rules (`parsers.gmail`), so the parts import to the same Records as the whole mailbox would.
Standard library only: the whole program is one file, made with

  python -m zipapp core/src -m splinter.ingestion.gmail_sent:main -o gmail_sent.pyz

and runs with any Python from 3.12 on, nothing installed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path

from ..private_files import PublicRepoError, write_private
from .parsers.gmail import OWN_WORDS, Mailbox, addresses, aliases, gmail_labels, load_exclusions, own_words, sent_at, wanted

RECIPIENTS = "recipients.csv"
COUNTS = "counts.json"
COLUMNS = ("address", "names", "messages", "first", "last", "sent_from")
KEPT_HEADERS = {b"from", b"to", b"cc", b"bcc", b"delivered-to", b"resent-to", b"date", b"message-id", b"in-reply-to", b"references", b"x-gm-thrid"}
PART_BYTES = 9_000_000  # before zipping: a Drive connector downloads files of up to 10 MB


class ExtractError(Exception):
    """The extract cannot be made; the message names no address."""


@dataclass
class Person:
    names: tuple[str, ...] = ()
    messages: int = 0
    days: list[str] = field(default_factory=list)
    sent_from: set[str] = field(default_factory=set)


def heads(box: Mailbox) -> Iterator[tuple[int, Message]]:
    """(key, headers) of every message whose headers can be read."""
    for key in box.keys:
        try:
            yield key, box.head(key)
        except Exception:  # a malformed message: the import would report it as an error too
            continue


def own_addresses(box: Mailbox) -> Counter[str]:
    """The sender addresses of the messages labelled "Sent", with how many each sent."""
    return Counter(sender[0][1] for _, head in heads(box) if "sent" in gmail_labels(head) and (sender := addresses(head, "From")))


def people(box: Mailbox, owners: frozenset[str]) -> dict[str, Person]:
    """address -> what the Owner needs to decide about it, over the messages the import would take."""
    out: dict[str, Person] = {}
    for _, head in heads(box):
        try:
            to, day = wanted(head, owners, frozenset()), sent_at(head).date().isoformat()
            sender = addresses(head, "From")[0][1] if to else ""
        except Exception:
            continue
        for address in dict.fromkeys(a for _, a in to or ()):
            p = out.setdefault(address, Person())
            p.messages += 1
            p.days.append(day)
            p.sent_from.add(sender)
        for name, address in to or ():
            out[address].names = aliases(name, out[address].names)
    return out


def recipients_csv(found: dict[str, Person]) -> bytes:
    out = io.StringIO(newline="")
    w = csv.writer(out)
    w.writerow(COLUMNS)
    domain = lambda a: a.rpartition("@")[2]  # noqa: E731
    for a, p in sorted(found.items(), key=lambda x: (domain(x[0]), -x[1].messages, x[0])):
        w.writerow([a, " | ".join(p.names), p.messages, min(p.days), max(p.days), " | ".join(sorted(p.sent_from))])
    return out.getvalue().encode("utf-8-sig")  # so that Excel reads the names right


def read_recipients(path: Path) -> dict[str, tuple[str, ...]]:
    """address -> names, as `parsers.gmail.recipient_contacts` gives them for a whole mailbox. The import hides the names of
    everyone in the list, also of people whose mail is left out: a message to a friend may name them."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {r["address"]: tuple(n for n in r["names"].split(" | ") if n) for r in csv.DictReader(fh)}


def reduced(head: bytes, words: str) -> bytes:
    """One mbox entry: the headers of `KEPT_HEADERS` as they were, and `words` as the only text."""
    keep, lines = False, []
    for line in head.split(b"\n"):
        if line[:1] not in (b" ", b"\t"):  # else it continues the header above
            keep = line.partition(b":")[0].strip().lower() in KEPT_HEADERS
        if keep:
            lines.append(line + b"\n")
    own = f"{OWN_WORDS}: 1\nMIME-Version: 1.0\nContent-Type: text/plain; charset=utf-8\nContent-Transfer-Encoding: base64\n\n"
    return (b"From splinter Thu Jan  1 00:00:00 1970\n" + b"".join(lines) + own.encode() + base64.encodebytes(words.encode("utf-8")) + b"\n")


def extract(box: Mailbox, owners: frozenset[str], never: frozenset[str]) -> tuple[list[bytes], Counter[str]]:
    """(the parts, each an mbox; what became of the Owner's messages)."""
    parts, part, counts = [], bytearray(), Counter(written=0, left_out_by_the_list=0)
    for key, head in heads(box):
        try:
            if wanted(head, owners, frozenset()) is None:
                continue
            if wanted(head, owners, never) is None:
                counts["left_out_by_the_list"] += 1
                continue
            words = own_words(box.message(key))
            if not words:
                counts["no_words_of_their_own"] += 1
                continue
            entry = reduced(box.head_bytes(key), words)
        except Exception:
            counts["unreadable"] += 1
            continue
        if part and len(part) + len(entry) > PART_BYTES:
            parts.append(bytes(part))
            part = bytearray()
        part += entry
        counts["written"] += 1
    return [*parts, *([bytes(part)] if part else [])], counts


def zipped(name: str, data: bytes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)  # ZipInfo's fixed date: one input, one file
    return out.getvalue()


def _mailbox_here() -> Path:
    found = sorted(Path.cwd().glob("*.mbox"))
    if len(found) != 1:
        raise ExtractError(f"{len(found)} .mbox files in this folder: give the path of the mailbox")
    return found[0]


def run(args: argparse.Namespace) -> None:
    path = args.mailbox or _mailbox_here()
    if not path.is_file():
        raise ExtractError("the mailbox file is not there: check the path")
    never = None
    if args.never is not None:
        try:
            never = load_exclusions(args.never)
        except OSError as e:
            raise ExtractError(f"--never: the file cannot be read ({type(e).__name__})") from None
        if not never:
            raise ExtractError("--never: the file names nobody")
    out = args.out or path.resolve().parent / "splinter-gmail"
    print(f"Reading {path.name} ({path.stat().st_size / 1e9:.1f} GB). A large mailbox takes some minutes.", flush=True)
    with Mailbox(path) as box:
        owners = frozenset(a.strip().lower() for a in args.me) or frozenset(own_addresses(box))
        if not owners:
            raise ExtractError('no message is labelled "Sent" (a Gmail account in another language names it differently): give your own '
                               "address with --me")
        print(f"Your addresses: {', '.join(sorted(owners))}")
        if never is None:
            found = people(box, owners)
            if not found:
                raise ExtractError("no message from these addresses to another person")
            write_private(out / RECIPIENTS, recipients_csv(found))
            print(f"Wrote {out / RECIPIENTS}: {len(found)} addresses. It holds no message text. No mail was copied.")
            return
        parts, counts = extract(box, owners, never)
    if not parts:
        raise ExtractError("nothing is left to write")
    for n, part in enumerate(parts, start=1):
        write_private(out / f"sent-{n:02d}.mbox.zip", zipped(f"sent-{n:02d}.mbox", part))
    write_private(out / COUNTS, (json.dumps(counts, sort_keys=True) + "\n").encode("utf-8"))
    print(f"Wrote {len(parts)} file(s) and {COUNTS} to {out}. Messages: " + ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in sorted(counts.items())) + ".")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gmail_sent", description="Take your own words out of a Gmail export (.mbox), on this computer.")
    ap.add_argument("mailbox", type=Path, nargs="?", help="the .mbox file (default: the one in this folder)")
    ap.add_argument("--never", type=Path, help="addresses and domains never imported, one per line; without it only recipients.csv is written")
    ap.add_argument("--me", action="append", default=[], metavar="ADDRESS", help="your own address (repeatable); default: the senders of the "
                                                                                 'messages labelled "Sent"')
    ap.add_argument("--out", type=Path, help="the folder to write to (default: splinter-gmail beside the mailbox)")
    try:
        run(ap.parse_args(argv))
    except FileExistsError as e:
        print(f"error: {Path(e.filename).name} is there already: move it away, or choose another folder with --out", file=sys.stderr)
        return 2
    except (ExtractError, PublicRepoError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
