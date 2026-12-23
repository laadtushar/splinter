"""Step 0 of freeze day: turn the ingestion output into the two files the S9 chain reads (spec #65 S9).

The ingestion CLI (`python -m splinter.ingestion`) writes Records as JSON Lines of `RecordOut` fields (source_kind,
event_date, author, thread, text, quotable, trainable, content_hash). Neither S9 reader takes that shape as it is:

* the freeze builder and the dev set (`testset`, `devset`, `replay items`) read **candidates**: `content_hash`,
  `event_date`, `channel`, `relationship_class`, `style_pool`, `quotable`, `vault_kinds`, `text`, `thread`, `order`
  and `author` (the freeze builder samples style items among the Owner's own Records and finds each reply's prompt by
  it, as `replay items` does);
* `retrieval_select` reads the **corpus**: `retrieval_bench.Record` lines, `id` (= content_hash), `thread`, `author`,
  `text`, `order`, plus `event_date` and `ts` so the dev run can cut the corpus at T.

  python -m splinter.eval.freeze_input --records <ingestion records.jsonl> --owner-id <uuid> \
      --candidates-out <private dir>/records.jsonl --corpus-out <private dir>/corpus.jsonl

Rules, all deterministic and stated here so the freeze addendum can cite them:

* `relationship_class`: first, the Owner's own writing (Amendment 1f, decision 2): an Owner-authored Record of an
  Owner-only kind (a document, a LinkedIn post or comment; `strata.is_own_writing`) gets `own_writing`, the registered
  class "the Owner's own writing", which the config cannot name (no Pseudonym maps to it). Otherwise the Owner's config
  (`[relationship_classes]`, Pseudonym -> class): the class of the Record's thread if that is a Pseudonym of the map,
  else of its author if that is, else, for the Owner's own message, the one class that every other author of its thread is
  in (the live Twin's rule for whose conversation a thread is, `RecordStore.style_threads`). The importer labels a
  WhatsApp, Instagram or LinkedIn thread with a Pseudonym of the thread, not of the person, so this last rule is what
  classes the Owner's replies. A thread whose other people are in two classes, or partly in none, is not guessed: name
  its label in the config. A Record with none of these gets `unclassified` and is counted in the printed summary;
  it still joins a stratum of its own.
* `channel` is the Record's `source_kind`.
* `style_pool` is derived from the channel by a fixed rule (Amendment 1f, decision 3; `strata.style_pool_of`): the
  channel type the live Twin's style pool groups the channel into (`twin.stylepool.CHANNEL_KINDS`, shared, not
  copied): `casual_chat`, `professional`, or `no_pool` for a channel that never enters a pool. It approximates the
  per-conversation pool the live Twin picks; its limits are in `eval/strata.py`.
* `author` is kept: the freeze builder makes style items of the Owner's own Records only, and finds each reply's
  prompt by it (Amendment 1f, decision 1).
* `vault_kinds` is empty: Vault items are written to `--vault-out` by ingestion and never reach `records.jsonl`.
* `order` is the Record's rank in its thread by (event_date, content_hash): the order the store cuts exchange units in
  (`PostgresRecordStore._rebuild_units`), so the manifest's `context_ids` name the units the index really holds.
* `ts` is the event_date's epoch seconds, as the store's units use it.

One conversation, one name: the conversation's name is part of every `content_hash`, so a chat imported by two programs
that name conversations differently has no id in common and would enter the test set and the store twice. `refuse_doubled`
stops that here and in `splinter.store.load`. It compares whole conversations, because a short reply such as "ok" can
honestly appear in two chats in the same minute.

Both outputs hold Record text, so they go outside the public repo (`refuse_public_repo`) and are never overwritten.
Standard library only, besides the Owner's config.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from itertools import combinations
from pathlib import Path

from ..feedback.export import PublicRepoError, refuse_public_repo
from .strata import OWN_WRITING, OWNER, is_own_writing, style_pool_of

UNCLASSIFIED = "unclassified"
REQUIRED = ("content_hash", "event_date", "source_kind", "author", "thread", "text", "quotable")
SHARED_MIN = 3  # fewer equal messages than this can be a coincidence, such as one greeting sent to two people


class RecordsError(ValueError):
    """A malformed ingestion line; names the line number only, never its content."""


def refuse_doubled(messages: Iterable[tuple[str, datetime, str, str]]) -> None:
    """`messages` are (thread, event_date, author, text). RecordsError when two threads share at least `SHARED_MIN`
    messages and more than half of the shorter one, so a longer, fresh export of a stored chat is caught too."""
    size, where = Counter(), defaultdict(Counter)
    for thread, when, author, text in messages:
        size[thread] += 1
        where[when.timestamp(), author, text][thread] += 1
    shared = Counter()
    for threads in where.values():
        for a, b in combinations(sorted(threads), 2):
            shared[a, b] += min(threads[a], threads[b])
    doubled = [n for (a, b), n in shared.items() if n >= SHARED_MIN and 2 * n > min(size[a], size[b])]
    if doubled:
        raise RecordsError(f"{len(doubled)} conversation(s) are there twice under two names (the largest shares {max(doubled)} messages). "
                           "Two import programs name conversations differently: import the chat again with the one that made the first copy")


def load_ingested(path: Path) -> list[dict]:
    rows, seen = [], set()
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            r = json.loads(raw)
        except ValueError:
            raise RecordsError(f"records line {no}: not JSON") from None
        if not isinstance(r, dict) or any(k not in r for k in REQUIRED):
            raise RecordsError(f"records line {no}: need {', '.join(REQUIRED)} (the ingestion CLI's output)")
        try:
            when = datetime.fromisoformat(r["event_date"])
            bytes.fromhex(r["content_hash"])
        except (TypeError, ValueError):
            raise RecordsError(f"records line {no}: event_date or content_hash is malformed") from None
        if when.tzinfo is None:
            raise RecordsError(f"records line {no}: event_date needs a time zone (a replay's As-of date must have one)")
        if r["content_hash"] in seen:
            raise RecordsError(f"records line {no}: duplicate content_hash")
        seen.add(r["content_hash"])
        rows.append(r)
    if not rows:
        raise RecordsError("no Records")
    refuse_doubled((r["thread"], datetime.fromisoformat(r["event_date"]), r["author"], r["text"]) for r in rows)
    return rows


def thread_classes(by_thread: Mapping[str, Sequence[Mapping]], classes: Mapping[str, str]) -> dict[str, str]:
    """Thread -> the one class every author in it other than the Owner is in. A thread with no other author, with an
    author in no class, or with authors of two classes is left out."""
    out = {}
    for thread, rows in by_thread.items():
        found = {classes.get(r["author"]) for r in rows if r["author"] != OWNER}
        if len(found) == 1 and (cls := found.pop()) is not None:
            out[thread] = cls
    return out


def relationship_of_row(row: Mapping, classes: Mapping[str, str], by_people: Mapping[str, str]) -> str:
    """`by_people` is `thread_classes` of the same rows."""
    if is_own_writing(row["source_kind"], row["author"]):
        return OWN_WRITING
    if row["thread"] in classes:
        return classes[row["thread"]]
    if row["author"] == OWNER:
        return by_people.get(row["thread"], UNCLASSIFIED)
    return classes.get(row["author"], UNCLASSIFIED)


def convert(rows: Sequence[Mapping], classes: Mapping[str, str]) -> tuple[list[dict], list[dict], dict]:
    """(candidate rows, corpus rows, counts). Counts hold no text."""
    by_thread: dict[str, list[Mapping]] = {}
    for r in rows:
        by_thread.setdefault(r["thread"], []).append(r)
    order: dict[str, int] = {}
    for rs in by_thread.values():
        for n, r in enumerate(sorted(rs, key=lambda r: (datetime.fromisoformat(r["event_date"]), r["content_hash"]))):
            order[r["content_hash"]] = n
    by_people = thread_classes(by_thread, classes)
    cands, corpus, per_class, per_pool, owner = [], [], Counter(), Counter(), 0
    for r in rows:
        rel = relationship_of_row(r, classes, by_people)
        style_pool = style_pool_of(r["source_kind"])
        per_class[rel] += 1
        per_pool[style_pool] += 1
        owner += r["author"] == OWNER
        h, when = r["content_hash"], datetime.fromisoformat(r["event_date"])
        cands.append({"content_hash": h, "event_date": r["event_date"], "channel": r["source_kind"], "relationship_class": rel,
                      "style_pool": style_pool, "quotable": bool(r["quotable"]), "vault_kinds": [], "text": r["text"],
                      "thread": r["thread"], "order": order[h], "author": r["author"]})
        corpus.append({"id": h, "thread": r["thread"], "author": r["author"], "text": r["text"], "order": order[h],
                       "event_date": r["event_date"], "ts": when.timestamp()})
    return cands, corpus, {"records": len(rows), "by_relationship_class": dict(sorted(per_class.items())),
                           "unclassified": per_class.get(UNCLASSIFIED, 0), "own_writing": per_class.get(OWN_WRITING, 0),
                           "by_style_pool": dict(sorted(per_pool.items())), "owner_authored": owner, "threads": len(by_thread)}


def _write_new(path: Path, rows: Sequence[dict]) -> None:
    refuse_public_repo(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:  # never overwrites
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.freeze_input",
                                 description="Convert the ingestion CLI's records.jsonl into the S9 candidates and corpus files.")
    ap.add_argument("--records", type=Path, required=True, help="the ingestion CLI's --out file (private)")
    ap.add_argument("--owner-id", required=True, help="the Owner whose config maps Pseudonyms to relationship classes")
    ap.add_argument("--candidates-out", type=Path, required=True, help="the freeze builder's input; outside the public repo, never overwritten")
    ap.add_argument("--corpus-out", type=Path, required=True, help="retrieval_select's --corpus; outside the public repo, never overwritten")
    args = ap.parse_args(argv)
    try:
        from ..twin.config import OwnerConfig

        refuse_public_repo(args.candidates_out.parent)
        refuse_public_repo(args.corpus_out.parent)
        if args.candidates_out.resolve() == args.corpus_out.resolve():
            raise RecordsError("--candidates-out and --corpus-out must be two files")
        cands, corpus, counts = convert(load_ingested(args.records), OwnerConfig.load(args.owner_id).relationship_classes)
        _write_new(args.candidates_out, cands)
        _write_new(args.corpus_out, corpus)
    except (RecordsError, PublicRepoError, FileExistsError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
