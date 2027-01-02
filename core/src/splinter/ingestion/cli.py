"""Command line: parse one export, pseudonymise it and write Records as JSON lines.

    python -m splinter.ingestion --source gmail --input All-mail.mbox \\
        --owner-address me@example.com [--owner-address other@example.com] \\
        --exclude exclusions.txt --out records.jsonl --key-file pseudonym.key --judge none --region IN --region GB \\
        [--vault-out vault.jsonl]

Raw text is read, passed through Privacy (`process`) and only then written, so the output holds
Pseudonyms, never an address, phone number or contact name. Sensitive Owner Records go to `--vault-out`
(or are counted and dropped when it is not given), never to `--out`; a Counterpart's are dropped. The
pseudonym key must be the Owner's own, the same on every run (`--key-file`, or the
SPLINTER_PSEUDONYM_KEY_FILE environment variable).

Whose local phone numbers and street addresses Privacy looks for is stated on every run too: `--region CC`, an ISO
two-letter country code, repeatable (where the Owner and the people they write to live). Numbers written with a country
code and UK-style, Indian, US and Spanish addresses are covered per region (`privacy/address.py`). A region with no
address pattern stops the run before anything is read, because its street addresses would stay readable;
`--addresses-stay-readable` imports all the same and warns.

Who decides what is sensitive is stated on every run, with no default (issue #103): `--judge none` uses the
word list in `privacy/sensitive.py`; `--judge claude --judge-max-cost-usd USD` uses the context judge of
docs/RESEARCH_LOG.md 2026-12-06 (`privacy/judge.py`, Claude Opus 5.5, its prompt unchanged), which then
decides alone, as that log's second decision says; `--judge panel --judge-max-cost-usd USD` labels as the
earlier sources were labelled, and is the mode the Owner chose for the December exports (log, 2026-12-22):
Claude Opus 5.5 and Claude Fable 5.2 each read every thread whole, and Claude Sonnet 5.5 labels only the
messages where their kinds differ; if all three differ the message gets every kind named, so it goes to the
Vault. The cap covers all three models together. The judge reads each thread whole and is sent exactly what
Privacy would hand it: text of the Owner and of consented Counterparts (`--counterpart-consent context-only`
or `full`; with `none` only the Owner's), after credentials are dropped and names, phones, emails and
addresses are replaced, the speaker given as "owner" or a Pseudonym; never a thread, chat or file name.
Every thread is judged before anything is written. A judge failure (an API error, a truncated or malformed
answer) or a request that could take the spend past the cap (its worst case is counted before it is sent)
stops the run with exit code 3, writes no file and prints the counts judged so far; an error's own text is
never printed. `--judge-replies FILE` (JSON Lines, mode 600, refused inside the public repo) saves each reply as it
arrives, as a hash of the request, its cost and the message numbers and kinds it named, with no message text; the
same command again reuses them, sends only what is missing, and counts the file's spend towards the cap. Use one
file for one import. `--judge-labels FILE` (JSON Lines, mode 600, refused inside the public repo; `judge_labels.py`) is for
a newer export of chats already imported: each import with a judge writes there how every message was labelled, as a hash and
the kinds named, with no message text, and the next one, given the same file, keeps those labels and judges only the other
messages, with the messages around them as context. Give it from the first import on, and keep a WhatsApp or call file's name,
because the name is part of the hash. `--out` is written whole from the newer export, so a run is refused before anything is
sent when messages of the last import are not in it as they were (an export that starts later, another phone's format, a changed
names list, a message edited or deleted since); `--max-changed N` accepts up to N, and what then has no label is judged.
The key is the Anthropic SDK's own environment variable, never read or printed here.
`--judge-workers N` sends N requests at once. `--judge-estimate` (with claude or panel) stops before the judge,
prints an estimated cost per model and in total under stated assumptions, sends nothing, writes no file, needs
no API key and no cap, and exits 0. The coverage report then also holds the judge's counts:
messages and threads judged, messages flagged, requests, spend and cap, the prompt's sha256 and, per
source_kind, messages judged and flagged. With the panel it names the three models and also counts the
disputed and the undecided messages.

`--source gmail` Records carry `counterparts`, the Pseudonyms of the people the mail was written
to. `--source elicitation` reads a folder holding `elicitation.jsonl` (the Owner's own answers to
questionnaires and interviews); its Records are the Owner's alone, so it takes no `--owner-address`
or `--exclude` and its Records carry no `counterparts`.

    python -m splinter.ingestion --source elicitation --input answers/ --out records.jsonl \\
        --key-file pseudonym.key --judge none --region IN [--vault-out vault.jsonl]

Chat and document sources (issue #48). `--source whatsapp|instagram|linkedin|calls|documents` each pass the parser what it
needs: `--owner-handle` (repeatable; the Owner's own name as the export writes it, required except for documents, where
it only labels the author), and `--tz` (an IANA zone, required for whatsapp, instagram and calls, whose times are zone-bound;
LinkedIn and document dates carry their own zone, so `--tz` is refused for them).

    python -m splinter.ingestion --source instagram --input inbox/ --owner-handle "Owner A" --tz Europe/London \\
        --exclude chat-exclusions.json --counterpart-consent context-only --out records.jsonl --key-file pseudonym.key \\
        --judge claude --judge-max-cost-usd 10 --vault-out vault.jsonl --coverage coverage.json --region GB

`--input` is one chat (a WhatsApp .txt or .zip, an Instagram thread folder, a Google Meet transcript) or a folder of them; the LinkedIn export
folder and the documents folder (with `documents.json`) are one input each. Consent gate: the chat sources require
`--exclude`, a JSON file naming the chats left out (`chat_exclusions.py` for the format; an empty file means none, and a
missing flag is refused). An excluded WhatsApp chat, Instagram chat or call is never opened; an excluded LinkedIn conversation is
dropped before Privacy sees it; both are only counted. An entry that matches no chat is an error, so a misspelt name
cannot import the chat it was meant to leave out. `documents` takes no `--exclude` (the Owner's own writing).
Counterparts in the chats that stay are kept as `--counterpart-consent` says, which a chat source must give (`none`,
`context-only`: kept, pseudonymised, never quotable or trained on, or `full`). `--out`, `--vault-out` and `--coverage` are
refused inside the public repo. Thread labels are replaced by Pseudonyms before Privacy runs, so no chat or file name is
written.

`--names REVIEW` (repeatable, every source) is a names list the Owner ticked (`privacy/names.py`): people who are only talked
about. Without it Privacy knows by name only the people of the conversations themselves, and any other name stays unless the
judge drops the message. A list with nothing ticked is refused, so an unreviewed one is not taken for a reviewed one.

`--language-pack DIR` (every source) is the folder the Owner's config names under `[prompts] pack` (`twin.prompts.LanguagePack`), for
somebody who does not write English or romanised Hindi: `--judge none` then reads its word lists, and a message with a password is
found by its words. The pack's sha256 is printed, to compare with the config's.

Two runs write a list for a person and stop: no Records, no judge, nothing sent, so they take no `--out`, `--judge` or
`--region`. The source, input, exclusion and consent flags are those of the import, and what the import would not read
(an excluded chat, a message with a credential, a Counterpart's messages with `--counterpart-consent none`) is not read.

    python -m splinter.ingestion --source whatsapp --input chats/ --owner-handle "Owner A" --tz Europe/London \\
        --exclude chat-exclusions.json --counterpart-consent context-only --propose-names names.md

`--propose-names FILE` runs a name model over the messages and writes the tick list `--names` reads (needs the `names`
extra; the model is downloaded once). An existing FILE is refused, so ticks are not lost. `--codes-out FILE` (with
`--key-file` and any `--names` of the import) writes which code each person of the conversations and ticked lists is
given: one JSON line each with handle, spellings and code. Both files are mode 600 and refused inside the public repo;
only counts are printed.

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
from typing import Any
from zoneinfo import ZoneInfo

from ..privacy.address import ADDRESS_REGIONS
from ..privacy.detect import Contact, Detector, region_code
from ..privacy.judge import (ASSUMED_DISPUTED_RATE, CHARS_PER_TOKEN, MODEL as JUDGE_MODEL, OUTPUT_TOKENS_PER_MESSAGE,
                             OUTPUT_TOKENS_PER_REQUEST, PANEL_MODELS, CappedClient, CostCapReached, Judge, Turn,
                             claude_judge, estimate_usd, panel_judge, prompt_sha256)
from ..privacy.names import Finder, gliner_finder, propose_names, read_review, with_ticked, write_review
from ..privacy.process import ConsentStatus, RecordOut, VaultItem, process
from ..privacy.pseudonyms import Pseudonymiser, normalise_name
from ..privacy.sensitive import Kind, WordLists, looks_like_credential
from ..private_files import PublicRepoError, write_private
from ..twin.prompts import BundledPromptTemplates, LanguagePack
from .chat_exclusions import CHAT_SOURCES, ChatExclusions, ExclusionError, load_chat_exclusions
from .coverage import Coverage, check_path, write_report
from .ingest import ImportReport, UnknownFormat, ingest
from .judge_labels import Label, LabelsError, read_labels, windows, write_labels
from .model import RawRecord
from .parsers.documents import DocumentsParser
from .parsers.elicitation import ElicitationParser
from .parsers.gmail import GmailMboxParser, load_exclusions, recipient_contacts
from .parsers.instagram import InstagramParser
from .parsers.calls import CallTranscriptParser
from .parsers.linkedin import LinkedInParser
from .parsers.whatsapp import WhatsAppParser

SOURCES = ("gmail", "elicitation", "whatsapp", "instagram", "linkedin", "calls", "documents")
ZONE_SOURCES = ("whatsapp", "instagram", "calls")
FILE_SOURCES = ("whatsapp", "calls")  # one file is one conversation, named by the file
HANDLE_SOURCES = ("whatsapp", "instagram", "linkedin", "calls", "documents")


def _row(x: RecordOut | VaultItem, extra: dict) -> str:
    d = dataclasses.asdict(x) | extra
    d["event_date"] = x.event_date.isoformat()
    d["content_hash"] = x.content_hash.hex()
    return json.dumps(d, ensure_ascii=False)


def _units(source: str, parser, path: Path) -> list[tuple[str | None, Path]]:
    """The chats in `--input`: itself when the parser recognises it, else its children that it recognises."""
    if source == "linkedin" or parser.detect(path):
        name = path.parent.name if path.is_file() and source == "instagram" else path.stem if source in FILE_SOURCES else path.name
        return [(name, path)]
    if path.is_dir() and source in ZONE_SOURCES:
        return [(c.stem if source in FILE_SOURCES else c.name, c) for c in sorted(path.iterdir()) if parser.detect(c)]
    return []


def _client() -> Any:
    import anthropic  # imported only for a judged run

    return anthropic.Anthropic()  # the key comes from the SDK's default environment variable; never read or printed here


def _noop(_: object) -> None:
    pass


def _kept_turns(raw: list[RawRecord], *, detector: Detector, pseudonyms: Pseudonymiser,
                consent: dict[str, ConsentStatus], words: WordLists) -> tuple[dict[int, Turn], list[list[int]], dict[int, str]]:
    """What a judge is sent: the turn of every record Privacy keeps, by its index in `raw`, each thread's
    indices in order, and the content hash of each kept record.

    Each record first goes through `process` with a judge that only records the (speaker, text) turn it is handed, so
    the judge is sent exactly what `process` would send it: consented, credential-free, pseudonymised text, the
    speaker "owner" or a Pseudonym."""
    turns: dict[int, Turn] = {}
    hashes: dict[int, str] = {}
    for i, r in enumerate(raw):
        def keep(x: RecordOut, i=i) -> None:
            hashes[i] = x.content_hash.hex()

        def capture(t, i=i):
            turns[i] = t[0]
            return [()]

        process([r], detector=detector, pseudonyms=pseudonyms, consent=consent, write=keep, vault=_noop, judge=capture, words=words)
    threads: dict[str, list[int]] = {}
    for i in turns:
        threads.setdefault(raw[i].thread_ref, []).append(i)
    return turns, list(threads.values()), hashes


def _to_judge(turns: dict[int, Turn], idx: list[int], known: dict[int, Label]) -> list[tuple[list[Turn], list[tuple[int, int]]]]:
    """What of one thread still has no label: slices of it, each with the (place in the slice, index in `raw`) of its
    messages without one. A slice's other messages are there as context."""
    wanted = [n for n, i in enumerate(idx) if i not in known]
    return [([turns[i] for i in idx[a:b]], [(n - a, idx[n]) for n in new]) for a, b, new in windows(wanted, len(idx))]


def _judge_all(raw: list[RawRecord], *, turns: dict[int, Turn], threads: list[list[int]], known: dict[int, Label],
               judge: Judge, cov: Coverage, stats: dict) -> dict[int, tuple[Kind, ...]]:
    """The verdict for every record Privacy keeps, by its index in `raw`, before anything is written: its label in `known`,
    or else the judge's.

    Turns are judged a whole thread at a time, as `process` does, or in slices where some have a label. Raises on any
    judge failure or on the spend cap; the caller writes nothing then."""
    stats["messages_pending"] = len(turns) - len(known)
    verdicts: dict[int, tuple[Kind, ...]] = {i: x.kinds for i, x in known.items()}
    for i, kinds in verdicts.items():
        cov.judged(raw[i].source_kind, flagged=bool(kinds))
    for idx in threads:
        parts = _to_judge(turns, idx, known)
        for part, wanted in parts:
            found = judge(part)
            if len(found) != len(part):
                raise ValueError(f"judge returned {len(found)} verdicts for {len(part)} messages")
            for n, i in wanted:
                verdicts[i] = tuple(found[n])
                cov.judged(raw[i].source_kind, flagged=bool(found[n]))
                stats["messages_flagged"] += bool(found[n])
            stats["messages_judged"] += len(wanted)
            stats["messages_pending"] -= len(wanted)
        stats["threads_judged"] += bool(parts)
    return verdicts


def _verdict(verdicts: dict[int, tuple[Kind, ...]], i: int) -> Judge:
    def judge(turns):
        if len(turns) != 1 or i not in verdicts:
            raise RuntimeError("a kept record has no judge verdict")  # cannot happen: the same `process` chose both
        return [verdicts[i]]
    return judge


def _judge_line(stats: dict) -> str:
    models, panel = stats.get("model"), ""
    if stats["mode"] == "panel":
        models = ", ".join(stats["models"])
        panel = (f"; {stats['disputed']} disputed, {stats['undecided']} undecided; "
                 f"prompt sha256 {stats['prompt_sha256']}")
    reused = f", {stats['replies_reused']} saved replies reused" if "replies_reused" in stats else ""
    return (f"judge {stats['mode']} ({models}): {stats['messages_judged']} messages in {stats['threads_judged']} "
            f"threads judged, {stats['messages_flagged']} flagged, {stats['messages_pending']} not judged; "
            f"{stats['calls']} requests, ${stats['spent_usd']:.4f} of ${stats['max_cost_usd']:.2f}{reused}{panel}")


def _estimate_line(mode: str, turns: dict[int, Turn], threads: list[list[int]], known: dict[int, Label]) -> str:
    panel = mode == "panel"
    parts = [p for p in (_to_judge(turns, idx, known) for idx in threads) if p]
    usd, worst = estimate_usd((part for thread in parts for part, _ in thread), panel=panel)
    third = (f", {PANEL_MODELS[2]} labelling an assumed {ASSUMED_DISPUTED_RATE:.0%} of messages, one a request"
             if panel else "")
    return (f"judge estimate ({mode}), nothing sent or written: "
            + ", ".join(f"{m} ${v:.2f}" for m, v in usd.items())
            + f", total ${sum(usd.values()):.2f} for {len(turns) - len(known)} messages in {len(parts)} threads. Assumes 1 token "
            f"per {CHARS_PER_TOKEN} characters, {OUTPUT_TOKENS_PER_REQUEST} output tokens a request plus "
            f"{OUTPUT_TOKENS_PER_MESSAGE} a message labelled{third}, no caching; an estimate, not a bound. The cap also "
            f"holds back each request's worst case (up to ${worst:.2f}, times --judge-workers), so set it that much higher.")


def _propose_names(raw: list[RawRecord], path: Path, *, finder: Finder | None, words: WordLists) -> bool:
    """Write the tick list from the messages the import would keep; False, after saying why, when the model cannot run."""
    try:
        found = propose_names([r.body for r in raw if not looks_like_credential(r.body, words)], finder or gliner_finder())
    except ImportError:
        print("error: --propose-names needs the name model, which is not installed: in core/, run "
              "`uv pip install -e '.[names]'`; nothing written", file=sys.stderr)
        return False
    except Exception as exc:  # a model's error text can quote the message it was reading
        print(f"error: the name model failed ({type(exc).__name__}); nothing written", file=sys.stderr)
        return False
    write_review(found, path)
    print(f"{len(found)} proposed names written to {path}", file=sys.stderr)
    return True


def _write_codes(contacts: list[Contact], pseudonyms: Pseudonymiser, path: Path) -> None:
    """One row per person, by identity as `process` codes them. To a file only: it undoes the pseudonyms."""
    people: dict[str, dict] = {}
    for c in contacts:
        row = people.setdefault(c.identity, {"handle": c.handle, "spellings": [], "code": pseudonyms.for_identity(c.identity)})
        row["spellings"] += [a for a in c.aliases if a not in row["spellings"]]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in people.values())
    write_private(path, data.encode("utf-8"), replace=True)
    print(f"{len(people)} codes written to {path}", file=sys.stderr)


def main(argv: list[str] | None = None, *, client: Any = None, finder: Finder | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.ingestion", description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=SOURCES)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--owner-address", action="append", default=[], dest="owners", metavar="ADDRESS",
                    help="the Owner's own address (required for gmail)")
    ap.add_argument("--owner-handle", action="append", default=[], dest="handles", metavar="NAME",
                    help="the Owner's own name as the export writes it (whatsapp, instagram, linkedin, calls; optional for documents)")
    ap.add_argument("--owner-profile", action="append", default=[], metavar="PAGE",
                    help="the page name in a link to the Owner's own LinkedIn or Instagram profile (linkedin.com/in/PAGE); "
                         "repeatable. Every other profile link is hidden like a name")
    ap.add_argument("--tz", help="IANA zone of the export's times (whatsapp, instagram, calls)")
    ap.add_argument("--exclude", type=Path, help="gmail: file of domains and addresses never imported; whatsapp, instagram, "
                    "linkedin, calls: JSON file of chats left out (required; an empty file means none)")
    ap.add_argument("--counterpart-consent", choices=("none", "context-only", "full"), default=None,
                    help="what the chats that stay allow of the other people's messages (required for chat sources: consent is stated, never assumed)")
    ap.add_argument("--names", type=Path, action="append", default=[], metavar="REVIEW",
                    help="a ticked names list (privacy.names.write_review); repeatable. Hides people who are only talked about: "
                         "without it, only the people of the conversations themselves are known by name")
    ap.add_argument("--region", action="append", default=[], dest="regions", type=region_code, metavar="CC",
                    help="ISO country code whose local phone numbers and street addresses are hidden; repeatable, stated on "
                    f"every run. Address patterns exist for {', '.join(ADDRESS_REGIONS)}")
    ap.add_argument("--addresses-stay-readable", action="store_true",
                    help="import although a --region has no street-address pattern, and only warn")
    stop = ap.add_mutually_exclusive_group()
    stop.add_argument("--propose-names", type=Path, metavar="FILE", help="write the names a model finds, to tick for --names, "
                      "and stop (no --out; needs the `names` extra)")
    stop.add_argument("--codes-out", type=Path, metavar="FILE", help="write which code each person is given (handle, "
                      "spellings, code; mode 600) and stop (no --out)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--vault-out", type=Path)
    ap.add_argument("--coverage", type=Path, help="write the aggregate date-coverage report here (mode 600, outside the public repo)")
    ap.add_argument("--key-file", type=Path, default=os.environ.get("SPLINTER_PSEUDONYM_KEY_FILE"))
    ap.add_argument("--judge", choices=("claude", "panel", "none"),
                    help="who decides which Owner Records are sensitive: claude (the context judge reads each thread; sends "
                    "consented, credential-free, pseudonymised text to Anthropic), panel (two Claude models read each thread "
                    "and a third settles where they differ) or none (the word list); stated on every run")
    ap.add_argument("--judge-max-cost-usd", type=float, help="spend cap for the judge on this run (required with --judge "
                    "claude or panel); a request that could pass it is not sent and nothing is written")
    ap.add_argument("--language-pack", type=Path, metavar="DIR", help="the language pack the Owner's config names: its words decide with --judge none, "
                    "and its words for \"password\" with any judge; without it the shipped English and romanised Hindi lists are used")
    ap.add_argument("--judge-workers", type=int, default=None, help="judge requests at once (--judge claude or panel; default 1)")
    ap.add_argument("--judge-replies", type=Path, metavar="FILE", help="save each judge reply here (no message text; "
                    "mode 600, outside the public repo), so a stopped run started again sends only what is missing; "
                    "the cap then covers every run that shares the file")
    ap.add_argument("--judge-labels", type=Path, metavar="FILE", help="every message's label from the last import (no message "
                    "text; mode 600, outside the public repo): a message in it is not judged again, and this import's "
                    "labels are written to it. Created when missing")
    ap.add_argument("--max-changed", type=int, default=None, metavar="N", help="with --judge-labels: how many messages of the last "
                    "import may be missing or changed in this export before the run is refused (default 0)")
    ap.add_argument("--judge-estimate", action="store_true", help="print the judge's estimated cost and stop (--judge "
                    "claude or panel): sends nothing, writes nothing, needs no API key")
    args = ap.parse_args(argv)

    source = args.source
    gmail, chat = source == "gmail", source in CHAT_SOURCES
    listing = args.propose_names or args.codes_out
    if listing:
        if args.out or args.vault_out or args.coverage or args.judge not in (None, "none"):
            ap.error("--propose-names and --codes-out write only their list: no --out, --vault-out, --coverage or judge")
        args.judge = "none"
    else:
        missing = [f for f, v in (("--out", args.out), ("--judge", args.judge), ("--region", args.regions)) if not v]
        if missing:
            ap.error(f"the following arguments are required: {', '.join(missing)}")
    args.regions = tuple(dict.fromkeys(args.regions))
    if gmail and not args.owners:
        ap.error("--owner-address is required for --source gmail")
    if not gmail and args.owners:
        ap.error(f"--owner-address applies only to --source gmail, not {source}")
    if source not in HANDLE_SOURCES and args.handles:
        ap.error(f"--owner-handle applies only to whatsapp, instagram, linkedin, calls and documents, not {source}")
    if chat and not args.handles:
        ap.error(f"--owner-handle is required for --source {source}")
    if source not in ZONE_SOURCES and args.tz is not None:
        ap.error(f"--tz applies only to whatsapp, instagram and calls, not {source}")
    if source in ZONE_SOURCES and args.tz is None:
        ap.error(f"--tz is required for --source {source}")
    if gmail and args.exclude is None:
        ap.error("--exclude is required for --source gmail (an empty file means no exclusions)")
    if chat and args.exclude is None:
        ap.error(f"--exclude is required for --source {source} (a JSON file of the chats left out; an empty file means none)")
    if not (gmail or chat) and args.exclude is not None:
        ap.error(f"--exclude applies only to gmail, whatsapp, instagram, linkedin and calls, not {source}")
    if chat and args.counterpart_consent is None:
        ap.error(f"--counterpart-consent is required for --source {source} (none, context-only or full: what the Counterparts agreed to)")
    if not chat and args.counterpart_consent is not None:
        ap.error(f"--counterpart-consent applies only to whatsapp, instagram, linkedin and calls, not {source}")
    if args.key_file is None and not args.propose_names:
        ap.error("--key-file (or SPLINTER_PSEUDONYM_KEY_FILE) is required")
    if args.judge != "none":
        if not args.judge_estimate and (args.judge_max_cost_usd is None or not args.judge_max_cost_usd > 0):
            ap.error(f"--judge-max-cost-usd (a positive number) is required with --judge {args.judge}: the judge's spend is capped")
        if args.judge_workers is not None and args.judge_workers < 1:
            ap.error("--judge-workers must be at least 1")
    elif args.judge_max_cost_usd is not None or args.judge_workers is not None or args.judge_estimate or args.judge_replies or args.judge_labels:
        ap.error("--judge-max-cost-usd, --judge-workers, --judge-replies, --judge-labels and --judge-estimate apply only with "
                 "--judge claude or panel")
    if args.max_changed is not None and (args.judge_labels is None or args.max_changed < 0):
        ap.error("--max-changed (0 or more) needs --judge-labels")
    words = BundledPromptTemplates.words
    if args.language_pack is not None:
        try:
            pack = LanguagePack(args.language_pack)
        except ValueError as exc:
            ap.error(f"--language-pack: {exc}")
        words = pack.words
        print(f"language pack {pack.language}, sha256 {pack.pack_sha256}", file=sys.stderr)
    try:
        tz = ZoneInfo(args.tz) if args.tz else ZoneInfo("UTC")
    except (KeyError, ValueError, OSError):
        ap.error(f"--tz {args.tz!r} is not an IANA time zone")
    for flag, path in (("--out", args.out), ("--vault-out", args.vault_out), ("--coverage", args.coverage),
                       ("--judge-replies", args.judge_replies), ("--judge-labels", args.judge_labels), ("--propose-names", args.propose_names),
                       ("--codes-out", args.codes_out)):
        if path is None:
            continue
        try:
            check_path(path)
        except PublicRepoError as exc:
            ap.error(f"{flag}: {exc}")
    if args.propose_names and args.propose_names.exists():
        ap.error("--propose-names: the file exists and may be ticked; name a new one")
    bare = [r for r in args.regions if r not in ADDRESS_REGIONS]
    if bare and not listing:
        why = f"no street-address pattern for region {', '.join(bare)}: street addresses there would stay readable"
        if not args.addresses_stay_readable:
            print(f"error: {why} (patterns exist for {', '.join(ADDRESS_REGIONS)}); nothing written. "
                  "--addresses-stay-readable imports all the same", file=sys.stderr)
            return 2
        print(f"warning: {why}", file=sys.stderr)
    chat_exclusions: ChatExclusions | None = None
    if chat:
        try:
            chat_exclusions = load_chat_exclusions(args.exclude, source)
        except ExclusionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    ticked: list[Contact] = []
    for path in args.names:
        try:
            people = read_review(path)
        except (OSError, UnicodeDecodeError) as exc:
            print(f"error: --names: the list could not be read ({type(exc).__name__}); nothing written", file=sys.stderr)
            return 2
        if not people:
            print("error: --names: a list has no ticked name; nothing written", file=sys.stderr)
            return 2
        ticked += people

    labels: dict[str, Label] = {}
    if args.judge_labels is not None and args.judge_labels.exists():
        try:
            labels = read_labels(args.judge_labels, args.judge)
        except LabelsError as exc:
            print(f"error: --judge-labels: {exc}; nothing written", file=sys.stderr)
            return 2

    capped: CappedClient | None = None
    if args.judge != "none" and not args.judge_estimate:
        try:
            capped = CappedClient(client if client is not None else _client(), max_cost_usd=args.judge_max_cost_usd,
                                  replies=args.judge_replies)
        except Exception as exc:  # SDK errors can echo configuration: keep the class name only
            print(f"error: the Claude client could not start ({type(exc).__name__}); nothing written", file=sys.stderr)
            return 2

    pseudonyms = None if args.propose_names else Pseudonymiser(Path(args.key_file).read_bytes())
    owners = frozenset(a.strip().lower() for a in args.owners) if gmail else frozenset(h.strip() for h in args.handles)
    parser = {"gmail": lambda: GmailMboxParser(exclusions=load_exclusions(args.exclude) if gmail else None),
              "elicitation": ElicitationParser, "whatsapp": WhatsAppParser, "instagram": InstagramParser,
              "linkedin": LinkedInParser, "calls": CallTranscriptParser, "documents": DocumentsParser}[source]()
    cov = Coverage(parser.source_kind)

    def is_excluded(r: RawRecord) -> bool:
        if chat_exclusions is None or source in FILE_SOURCES:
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
            if gmail:  # 0 for the parts `gmail_sent` wrote: it left those messages out itself, and its counts file says how many
                cov.records_excluded = parser.left_out
    except UnknownFormat as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if chat_exclusions is not None and chat_exclusions.unmatched():
        print(f"error: {chat_exclusions.unmatched()} exclusion(s) for {source} match no chat in the input; nothing written "
              "(a misspelt name would import the chat it was meant to leave out)", file=sys.stderr)
        return 2

    if chat and raw and not any(r.author_role == "owner" for r in raw):
        print(f"error: none of the {len(raw)} messages is by --owner-handle {', '.join(args.handles)}, so every one would be stored "
              "as somebody else's; nothing written. Write the name as the export does", file=sys.stderr)
        return 2

    if args.propose_names:
        if args.counterpart_consent == "none":  # the import drops their messages, so their words are not read here either
            raw = [r for r in raw if r.author_role == "owner"]
        if not _propose_names(raw, args.propose_names, finder=finder, words=words):
            return 2
        return 0 if not report.failed else 1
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
    contacts = with_ticked(contacts, ticked)
    if args.codes_out:
        _write_codes(contacts, pseudonyms, args.codes_out)
        return 0 if not report.failed else 1
    detector = Detector(contacts, phone_regions=args.regions, own_profiles=args.owner_profile)
    identity = {c.handle: c.identity for c in contacts}
    if args.judge != "none":
        turns, threads, hashes = _kept_turns(raw, detector=detector, pseudonyms=pseudonyms, consent=consent, words=words)
        known = {i: labels[h] for i, h in hashes.items() if h in labels}
        changed = len(labels.keys() - set(hashes.values()))
        if args.judge_labels is not None:
            print(f"labels: {len(known)} messages keep the last import's, {len(turns) - len(known)} have none; "
                  f"{changed} of the last import's messages are missing or changed", file=sys.stderr)
    if args.judge_estimate:
        print(f"{parser.source_kind}: parsed {report.parsed}, duplicate {report.duplicate}, failed {report.failed}",
              file=sys.stderr)
        print(_estimate_line(args.judge, turns, threads, known))
        return 0
    if args.judge != "none" and changed > (args.max_changed or 0):
        print(f"error: {changed} messages of the last import are not in this export as they were, so --out would lose them or "
              f"hold them changed; nothing sent or written. --max-changed {changed} accepts that", file=sys.stderr)
        return 2
    verdicts: dict[int, tuple[Kind, ...]] | None = None
    if capped is not None:
        panel = args.judge == "panel"
        stats = {"mode": args.judge, **({"models": list(PANEL_MODELS)} if panel else {"model": JUDGE_MODEL}),
                 "prompt_sha256": prompt_sha256(), "threads_judged": 0, "messages_judged": 0, "messages_flagged": 0,
                 "messages_pending": 0, "calls": 0, "spent_usd": 0.0, "max_cost_usd": args.judge_max_cost_usd}
        counts = None
        if panel:
            judge, counts = panel_judge(capped, workers=args.judge_workers or 1)
        else:
            judge = claude_judge(capped, model=JUDGE_MODEL, workers=args.judge_workers or 1)

        def tally() -> None:
            stats["calls"], stats["spent_usd"] = capped.calls, capped.spent_usd
            if args.judge_replies is not None:
                stats["replies_reused"] = capped.reused
            if counts is not None:
                stats["disputed"], stats["undecided"] = counts.disputed, counts.undecided

        try:
            verdicts = _judge_all(raw, turns=turns, threads=threads, known=known, judge=judge, cov=cov, stats=stats)
        except Exception as exc:  # fail closed: no verdict is guessed, nothing is written
            tally()
            why = f"spend cap: {exc}" if isinstance(exc, CostCapReached) else f"judge failed ({type(exc).__name__})"
            print(f"error: {why}; nothing written", file=sys.stderr)  # an API error's own text can quote the request
            print(_judge_line(stats), file=sys.stderr)
            return 3
        tally()
        cov.judge = {k: v for k, v in stats.items() if k != "messages_pending"}
        if args.judge_labels is not None:
            cov.judge |= {"labels_kept": len(known), "kept_models": sorted({m for x in known.values() for m in x.models})}
    written = vaulted = 0
    records_out: list[str] = []
    vault_out: list[str] = []
    for i, r in enumerate(raw):
        cov.parsed(r.source_kind, r.event_date)
        people = [pseudonyms.for_identity(identity.get(a, "contact:" + normalise_name(a))) for a in r.counterparts]
        extra = {"counterparts": people}

        def write(x: RecordOut, extra=extra) -> None:
            records_out.append(_row(x, extra) + "\n")

        def vault(x: VaultItem, extra=extra) -> None:
            vault_out.append(_row(x, extra) + "\n")

        rep = process([r], detector=detector, pseudonyms=pseudonyms, consent=consent, write=write, vault=vault,
                      judge=None if verdicts is None else _verdict(verdicts, i), words=words)
        written += rep.records_written
        vaulted += rep.vault_items
        cov.outcome(r.source_kind, written=rep.records_written, vault=rep.vault_items,
                    consent=rep.dropped_by_consent, rule=rep.dropped_by_rule)
    if args.judge_labels is not None:
        new = Label((), args.judge, PANEL_MODELS if args.judge == "panel" else (JUDGE_MODEL,))
        write_labels(args.judge_labels, ((hashes[i], known.get(i) or dataclasses.replace(new, kinds=v)) for i, v in verdicts.items()))
    # Written only now, each in one step, so a run that fails leaves each old file whole. The Vault first: a new Records
    # file is never beside an old Vault that lacks what this run held back.
    if args.vault_out:
        write_private(args.vault_out, "".join(vault_out).encode("utf-8"), replace=True)
    write_private(args.out, "".join(records_out).encode("utf-8"), replace=True)
    print(f"{parser.source_kind}: parsed {report.parsed}, duplicate {report.duplicate}, failed {report.failed}; "
          f"written {written}, vault {vaulted}", file=sys.stderr)
    print("\n".join(cov.lines()))
    if args.coverage is not None:
        write_report(args.coverage, cov)
    return 0 if not report.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
