"""The style SFT training set (Voice FR-5.1, 5.2; `docs/design/2026-12-05/voice/design.md`).

  python -m splinter.voice.export --out <private dir> --frozen <manifest.json> --expect-sha256 <published sha256> \
      (--owner-id <uuid> --claims-json <owner-claims.json> | --records <records.jsonl> --grants <grants.json>) \
      [--cutoff 2026-03 | 2026-03-01T00:00:00+00:00] [--context-turns 1] [--min-context 0] [--data-version V]

Runs in the PRIVATE data repo only (the CLI refuses an `--out` inside a checkout of the public repo, and never overwrites).
Writes `train.jsonl` (one example per line), `manifest.json`, `overlap.json` and `overlap_flagged_items.txt`.

**Scope** (preregistration Amendment 1 item 4, Amendment 1l; `training-protocol.md` section 0, decision 6; ADR 0001, 0006). A3's
adapter is rated by Grantees and weights cannot honour a per-Grant scope, so the set holds only text that every Grant may see:

* the Vault is out (a Record whose Facet is the reserved Vault name, whatever its case, never enters);
* the Record's Facet must be in the Facets of **every** Grant that is not revoked (a Grant names the Facets a Grantee may read:
  `access.grant.facet_ids`, the rule `grantee_reads_facets` enforces), so a Facet only some Grants hold is out;
* `event_date < T` strictly, so a Record dated exactly T is out;
* a frozen test item and the exchange around it are out (`FrozenTestSet.blocks`: the manifest's record ids and `context_ids`;
  and the exchange units of the corpus given here, rebuilt with `testset.exchange_context`, so a Record ingested after the freeze
  that joined a test item's exchange is out too).

The rule applies to every Record whose text enters an example, the target and each context turn alike. A context turn that
fails it ends the context there (the context is the unbroken run of in-scope turns before the target), so a Vault or post-T
message never reaches a Grantee-rated model as context either.

**The validation split** is the registered one (`training-protocol.md` section 3: "Train < validation window < T ... split by thread
as well as time"). Validation is the last `--validation-weeks` W weeks before T (default 6, refused outside 4 to 8): an example is
`validation` when its target falls in [T - W weeks, T), and `train` otherwise. A session, an exchange unit as `testset.exchange_context`
cuts it (the store's retrieval unit, over every Record of the corpus), that has any member in the window goes wholly to validation, so
a session that crosses the window start never has one side in each split. Each example carries `split` and its target's `date`. (A
context turn can still come from the session before; the sessions of two examples never overlap.)

**An example** is one target, an Owner Record that is trainable (`trainable=true`: the Owner's own non-empty turns; a
Counterpart's Record never is), and up to `--context-turns` (N, default 1: `training-protocol.md` section 4, "one turn of
context") turns before it in the same thread, in time order, ordered by (event_date, content_hash) as the store orders a thread.
The Owner's turns are `assistant`, anyone else's `user`. `loss_turns` lists the message indexes the loss is computed on: only
the target, which is the last message and an Owner turn. An earlier Owner turn in the context is masked, because it is the
target of its own example and would otherwise count twice. Empty and media-only Records are not turns.
The text is the pseudonymised Record text as stored; the pseudonym key is never read. A text the Owner sent several times is the
target of its first example only (`repeated_text`: Amendment 2n, `overlap.repeated`); the copies stay as context.

**The test set's text** (preregistration Amendment 2i, item 5; the rule is `overlap.py`): each training target, both splits, is
compared with the Owner's real reply of every frozen style item, rating top-ups included. A target equal to one and `MIN_WORDS` words
or longer is left out (`same_text_as_test_item`); a near one flags the test item, and so does an earlier Record of the Owner's that
already holds the reply's words, whatever its Facet or Grant, because retrieval can return it (Amendment 2k). A style item whose Record is not in the corpus given
here refuses the export. `overlap.json` holds counts, thresholds and sha256 values; `overlap_flagged_items.txt` the flagged item ids,
one per line. Only the targets are compared: the same words can still stand as another example's context, on which no loss is computed.

**The manifest** (deterministic: no clock, no code version, so one input gives one sha256): `format`, `data_version`,
`n_examples`, `n_tokens_estimate` (about 1.3 tokens per word over every message: `retrieval_bench.approx_tokens`),
`record_ids_sha256` (sha256 of the sorted ids of every Record whose text is in the set, targets and context, joined by "\\n"),
`pseudonyms` (sorted: the authors of the context turns that appear, so a consent withdrawal marks the model stale),
`cutoff_T`, `frozen_manifest_sha256`, `settings`, plus `examples_sha256` (the bytes of `train.jsonl`), `n_records`,
`n_with_context` and `excluded_by_reason` (counts), and `overlap_sha256` (the bytes of `overlap.json`), without which
`load_training_dir` refuses the set. `manifest_hash(manifest)` is the manifest's sha256 the trainer records.
Errors that refuse input name a line number or a count, never Record text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..eval.frozen import FreezeError, VerifiedFreeze, load_verified
from ..eval.retrieval_bench import approx_tokens
from ..eval.strata import OWNER
from ..eval.testset import STYLE_KINDS, Candidate, FrozenTestSet, canonical_bytes, exchange_context, manifest_hash
from ..private_files import PublicRepoError, read_rows, refuse_public_repo, write_private
from ..store.facets import DEFAULT_FACET, RESERVED_VAULT_FACET
from ..store.retrieval import is_empty_media
from . import overlap
from .render import TEMPLATE_SHA256, TEMPLATE_VERSION

FORMAT = "sft_chat_jsonl/1"
TRAIN_FILE = "train.jsonl"
MANIFEST_FILE = "manifest.json"
OVERLAP_FILE = "overlap.json"
FLAGGED_FILE = "overlap_flagged_items.txt"
OVERLAP_FORMAT = "sft_test_overlap/1"
ELICITATION_SOURCE = "elicitation_package"  # the manifest of `voice.elicitation_export`, W1's training set
USER, ASSISTANT = "user", "assistant"
REVOKED = "revoked"

SCOPE_REASONS = ("vault_facet", "facet_not_in_every_grant", "not_before_cutoff", "frozen_item", "frozen_neighbour")
SPLITS = ("train", "validation")
VALIDATION_WEEKS = (4, 8)  # training-protocol section 3: "the most recent 4-8 weeks before T"
TARGET_REASONS = ("not_owner", "not_trainable", "empty_text", "duplicate", "same_text_as_test_item", "too_little_context", "repeated_text")
REASONS = SCOPE_REASONS + TARGET_REASONS


class ExportError(ValueError):
    """An input the export refuses; names a line number or a count, never Record text."""


# --- inputs -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainRecord:
    """A stored Record as the training export sees it (the columns of `records.record`; `content_hash` is the hex id)."""

    content_hash: str
    event_date: datetime
    author: str  # "owner" or a Pseudonym
    thread: str
    text: str
    source_kind: str
    facet_id: str
    trainable: bool


@dataclass(frozen=True)
class GrantScope:
    """A Grant as far as scope goes: its status and the Facets it names (no Grantee, no Pseudonym)."""

    id: str
    status: str
    facet_ids: tuple[str, ...]


@dataclass(frozen=True)
class TrainingSource:
    records: list[TrainRecord]
    grants: list[GrantScope]


def is_vault_facet(facet_id: str) -> bool:
    return facet_id.strip().lower() == RESERVED_VAULT_FACET


@dataclass(frozen=True)
class Scope:
    """The Facets every counted Grant holds, the Vault always removed. When no Grant was counted and the caller allowed that, it is
    the default Facet alone: Records put in another Facet stay apart until a Grant names it."""

    facets: frozenset[str]
    n_grants: int

    def allows(self, facet_id: str) -> bool:
        return not is_vault_facet(facet_id) and facet_id in self.facets


def scope_of(grants: Iterable[GrantScope], *, include_revoked: bool = False, allow_no_grants: bool = False) -> Scope:
    """The intersection of the Facets of every Grant that can still be used (not revoked; a revoked Grantee can no longer chat, so
    cannot rate anything). No Grant counted refuses unless `allow_no_grants`: an empty list is far more likely a missing file than
    a deliberate choice."""
    counted = [g for g in grants if include_revoked or g.status != REVOKED]
    if not counted:
        if not allow_no_grants:
            raise ExportError("no Grant to take the scope from (every Grant is revoked, or none was given); pass --allow-no-grants "
                              f"to train on the Facet {DEFAULT_FACET!r} alone")
        return Scope(frozenset({DEFAULT_FACET}), 0)
    common = frozenset.intersection(*(frozenset(g.facet_ids) for g in counted))
    return Scope(frozenset(f for f in common if not is_vault_facet(f)), len(counted))


# --- the set ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    context_turns: int = 1
    min_context: int = 0
    include_revoked_grants: bool = False
    allow_no_grants: bool = False
    validation_weeks: int = 6

    def __post_init__(self):
        if not VALIDATION_WEEKS[0] <= self.validation_weeks <= VALIDATION_WEEKS[1]:
            raise ExportError(f"validation_weeks must be {VALIDATION_WEEKS[0]} to {VALIDATION_WEEKS[1]}")
        if self.context_turns < 0 or self.min_context < 0 or self.min_context > self.context_turns:
            raise ExportError("need 0 <= min_context <= context_turns")


@dataclass(frozen=True)
class TrainingSet:
    examples: list[dict]
    record_ids: list[str]  # sorted, every Record whose text is in an example
    pseudonyms: list[str]
    excluded: dict[str, int]
    n_records: int
    n_tokens_estimate: int
    n_with_context: int
    scope: Scope
    window_start: datetime


def _sorted_threads(records: Iterable[TrainRecord]) -> dict[str, list[TrainRecord]]:
    threads: dict[str, list[TrainRecord]] = defaultdict(list)
    for r in records:
        threads[r.thread].append(r)
    for rs in threads.values():
        rs.sort(key=lambda r: (r.event_date, r.content_hash))  # the order `PostgresRecordStore._rebuild_units` cuts exchanges in
    return threads


def exchange_neighbours(records: Sequence[TrainRecord]) -> dict[str, list[str]]:
    """For each Record, the other Records of its exchange unit: `testset.exchange_context` over these Records in the store's order."""
    cands = []
    for rs in _sorted_threads(records).values():
        cands += [Candidate(r.content_hash, r.event_date, r.source_kind, "", "", False, (), r.text, r.thread, n, r.author)
                  for n, r in enumerate(rs)]
    return exchange_context(cands)


def frozen_blocked(records: Sequence[TrainRecord], frozen: FrozenTestSet,
                   context: Mapping[str, list[str]] | None = None) -> tuple[set[str], set[str]]:
    """(test items present, their neighbours): `frozen.blocks` over the manifest, plus the exchange units of these Records
    for every test item in them."""
    context = exchange_neighbours(records) if context is None else context
    items = {r.content_hash for r in records if frozen.contains(r.content_hash)}
    neighbours = {r.content_hash for r in records if frozen.blocks(r.content_hash)} - items
    for i in items:
        neighbours |= set(context.get(i, ()))
    return items, neighbours - items


def build_training_set(records: Sequence[TrainRecord], grants: Iterable[GrantScope], frozen: FrozenTestSet, cutoff: datetime,
                       settings: Settings = Settings(), same_as_test: frozenset[str] = frozenset()) -> TrainingSet:
    """Apply the scope and build the examples, in (event_date, id) order. `frozen` must be a loaded frozen test set.
    `same_as_test`: Records that are no target because their text is a test item's (`compare_with_test_set`)."""
    if not isinstance(frozen, FrozenTestSet) or not frozen.ids or not frozen.sha256:
        raise ExportError("the export needs a loaded frozen test set (a manifest with items and its sha256)")
    if cutoff.tzinfo is None:
        raise ExportError("the cutoff T must be timezone-aware")
    scope = scope_of(grants, include_revoked=settings.include_revoked_grants, allow_no_grants=settings.allow_no_grants)
    records = list(records)
    sessions = exchange_neighbours(records)
    items, neighbours = frozen_blocked(records, frozen, sessions)
    window_start = cutoff - timedelta(weeks=settings.validation_weeks)
    dates = {r.content_hash: r.event_date for r in records}

    def refusal(r: TrainRecord) -> str | None:
        if is_vault_facet(r.facet_id):
            return "vault_facet"
        if not scope.allows(r.facet_id):
            return "facet_not_in_every_grant"
        if not r.event_date < cutoff:
            return "not_before_cutoff"
        if r.content_hash in items:
            return "frozen_item"
        if r.content_hash in neighbours:
            return "frozen_neighbour"
        return None

    excluded = dict.fromkeys(REASONS, 0)
    why = {r.content_hash: refusal(r) for r in records}
    seen: set[str] = set()
    examples: list[dict] = []
    used: set[str] = set()
    pseudonyms: set[str] = set()
    tokens = 0
    for thread in _sorted_threads(records).values():
        turns = [r for r in thread if not is_empty_media(r.text)]  # only what can be said counts as a turn
        at_turn = {r.content_hash: n for n, r in enumerate(turns)}
        for r in thread:
            reason = why[r.content_hash]
            if reason is None:
                if r.author != OWNER:
                    reason = "not_owner"
                elif not r.trainable:
                    reason = "not_trainable"
                elif is_empty_media(r.text):
                    reason = "empty_text"
                elif r.content_hash in seen:
                    reason = "duplicate"
                elif r.content_hash in same_as_test:
                    reason = "same_text_as_test_item"
                    seen.add(r.content_hash)
            if reason is None:
                context: list[TrainRecord] = []
                at = at_turn[r.content_hash]
                for prev in reversed(turns[max(0, at - settings.context_turns):at]):
                    if len(context) >= settings.context_turns or why[prev.content_hash] is not None:
                        break  # an out-of-scope turn ends the context: nothing beyond it is used
                    context.append(prev)
                context.reverse()
                if len(context) < settings.min_context:
                    reason = "too_little_context"
            if reason is not None:
                excluded[reason] += 1
                continue
            seen.add(r.content_hash)
            msgs = [{"role": ASSISTANT if c.author == OWNER else USER, "content": c.text} for c in context]
            msgs.append({"role": ASSISTANT, "content": r.text})
            examples.append({"id": r.content_hash, "context_ids": [c.content_hash for c in context],
                             "messages": msgs, "loss_turns": [len(msgs) - 1], "_date": r.event_date,
                             "split": SPLITS[1] if any(window_start <= dates[m] < cutoff for m in (r.content_hash, *sessions.get(r.content_hash, ())))
                             else SPLITS[0]})
    examples.sort(key=lambda e: (e["_date"], e["id"]))
    # the texts that left for the test set come first, so that no other copy of them takes their place
    again = overlap.repeated([*((r.content_hash, r.text) for r in records if r.content_hash in same_as_test),
                              *((e["id"], e["messages"][-1]["content"]) for e in examples)])
    excluded["repeated_text"] = sum(e["id"] in again for e in examples)
    examples = [e for e in examples if e["id"] not in again]
    authors = {r.content_hash: r.author for r in records}
    for e in examples:
        used.update([e["id"], *e["context_ids"]])
        pseudonyms.update({authors[c] for c in e["context_ids"]} - {OWNER})
        tokens += sum(approx_tokens(m["content"]) for m in e["messages"])
        e["date"] = e.pop("_date").astimezone(timezone.utc).isoformat()
    return TrainingSet(examples, sorted(used), sorted(pseudonyms), excluded, len(used), tokens,
                       sum(bool(e["context_ids"]) for e in examples), scope, window_start)


def check_example(ex: object, no: int, what: str = "example") -> None:
    """The shape the trainer relies on: roles user/assistant, non-empty text, the last message the Owner's target, and loss only on
    assistant turns (the Owner's). Names the row number only."""
    ok = isinstance(ex, Mapping) and isinstance(ex.get("messages"), list) and ex["messages"] and isinstance(ex.get("loss_turns"), list)
    if ok:
        msgs, loss = ex["messages"], ex["loss_turns"]
        ok = ex.get("split") in SPLITS and (all(isinstance(m, Mapping) and m.get("role") in (USER, ASSISTANT) and isinstance(m.get("content"), str) and m["content"].strip()
                  for m in msgs)
              and msgs[-1]["role"] == ASSISTANT and loss == [len(msgs) - 1])
    if not ok:
        raise ExportError(f"{what} row {no}: not a training example (messages of user/assistant text, last one the Owner's, "
                          "loss_turns naming only that one)")


# --- the test set's text ----------------------------------------------------------------------------------------------

def style_test_items(manifest: Mapping, records: Sequence[TrainRecord]) -> list[overlap.TestItem]:
    """The Owner's real reply of every frozen style item, rating top-ups included, under the id `replay.build_items` gives it."""
    by_id = {r.content_hash: r for r in records}
    out, missing = [], 0
    for n, it in enumerate(manifest["items"]):
        if it.get("kind") not in STYLE_KINDS:
            continue
        for rid in it["record_ids"]:
            if rid not in by_id:
                missing += 1
                continue
            relationship = (it.get("strata") or {}).get("relationship_class") or "unknown"
            out.append(overlap.TestItem(str(it.get("item_id", f"manifest:{n}")), by_id[rid].text, relationship, it["kind"], by_id[rid].event_date))
    if missing:
        raise ExportError(f"{missing} Record(s) of frozen style items are not in the Records given here: their text cannot be "
                          "compared with the training text")
    return out


def compare_with_test_set(records: Sequence[TrainRecord], grants: Sequence[GrantScope], frozen: FrozenTestSet, cutoff: datetime,
                          settings: Settings, items: Sequence[overlap.TestItem]) -> tuple[TrainingSet, bytes, bytes]:
    """(the training set without the targets that repeat a test item, `overlap.json`'s bytes, the flagged ids file's)."""
    ts = build_training_set(records, grants, frozen, cutoff, settings)
    targets = {e["id"]: e["messages"][-1]["content"] for e in ts.examples}
    found = overlap.compare(targets, items)
    if found.removed:
        ts = build_training_set(records, grants, frozen, cutoff, settings, found.removed)
    copies = overlap.earlier_copies({r.content_hash: (r.event_date, r.text) for r in records if r.author == OWNER}, items)
    flagged = "".join(i + "\n" for i in sorted({*found.flagged, *copies})).encode("utf-8")
    report = {"format": OVERLAP_FORMAT,
              "thresholds": {"min_words": overlap.MIN_WORDS, "char_ngram": overlap.NGRAM, "jaccard": overlap.JACCARD, "inside": overlap.INSIDE},
              "counts": overlap.counts(targets, items, found, copies), "frozen_manifest_sha256": frozen.sha256,
              "train_sha256": hashlib.sha256(train_bytes(ts.examples)).hexdigest(),
              "flagged_ids_sha256": hashlib.sha256(flagged).hexdigest()}
    return ts, (json.dumps(report, sort_keys=True, indent=2) + "\n").encode("utf-8"), flagged


def load_overlap_report(path: Path, manifest: Mapping) -> dict:
    """The export's `overlap.json`, refused unless it is the one the manifest names, made for this train.jsonl and frozen manifest."""
    try:
        data = (path / OVERLAP_FILE).read_bytes()
    except OSError as e:
        raise ExportError(f"{OVERLAP_FILE} cannot be read ({type(e).__name__}): an export without the comparison with the test set "
                          "is not trained on; export again") from None
    if hashlib.sha256(data).hexdigest() != manifest.get("overlap_sha256"):
        raise ExportError(f"{OVERLAP_FILE} does not hash to the manifest's overlap_sha256: refusing to train on it")
    report = json.loads(data)
    if (report.get("format") != OVERLAP_FORMAT or report.get("train_sha256") != manifest.get("examples_sha256")
            or report.get("frozen_manifest_sha256") != manifest.get("frozen_manifest_sha256")):
        raise ExportError(f"{OVERLAP_FILE} is not the report of this train.jsonl and frozen manifest")
    return report


# --- manifest and files -----------------------------------------------------------------------------------------------

def ids_sha256(record_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(record_ids)).encode("utf-8")).hexdigest()


def train_bytes(examples: Sequence[Mapping]) -> bytes:
    return b"".join(canonical_bytes(e) + b"\n" for e in examples)


def build_manifest(ts: TrainingSet, *, frozen_sha256: str, cutoff: datetime, settings: Settings, data_version: str | None = None) -> dict:
    digest = ids_sha256(ts.record_ids)
    return {
        "format": FORMAT,
        "data_version": data_version or f"sft-{digest[:12]}",
        "n_examples": len(ts.examples),
        "n_tokens_estimate": ts.n_tokens_estimate,
        "record_ids_sha256": digest,
        "pseudonyms": ts.pseudonyms,
        "cutoff_T": cutoff.astimezone(timezone.utc).isoformat(),
        "frozen_manifest_sha256": frozen_sha256,
        "template": TEMPLATE_VERSION,
        "template_sha256": TEMPLATE_SHA256,
        "settings": {"context_turns": settings.context_turns, "min_context": settings.min_context, "validation_weeks": settings.validation_weeks,
                     "n_grants": ts.scope.n_grants, "include_revoked_grants": settings.include_revoked_grants,
                     "facets_in_scope": sorted(ts.scope.facets),
                     "loss": "target only", "roles": "owner=assistant, other=user"},
        "validation": {"weeks": settings.validation_weeks, "window_start": ts.window_start.astimezone(timezone.utc).isoformat(),
                       "n_train": sum(e["split"] == SPLITS[0] for e in ts.examples),
                       "n_validation": sum(e["split"] == SPLITS[1] for e in ts.examples)},
        "n_records": ts.n_records,
        "n_with_context": ts.n_with_context,
        "excluded_by_reason": {r: ts.excluded.get(r, 0) for r in REASONS},
        "examples_sha256": hashlib.sha256(train_bytes(ts.examples)).hexdigest(),
    }


def write_training_set(ts: TrainingSet, manifest: dict, report: bytes, flagged: bytes, out_dir: Path) -> None:
    """All files new, mode 600, outside the public repo (`private_files.write_private`)."""
    write_private(out_dir / TRAIN_FILE, train_bytes(ts.examples))
    write_private(out_dir / OVERLAP_FILE, report)
    write_private(out_dir / FLAGGED_FILE, flagged)
    write_private(out_dir / MANIFEST_FILE, (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))


def load_training_dir(path: Path) -> tuple[dict, list[dict], str]:
    """(manifest, examples, the manifest's sha256) of an export directory, refusing a `train.jsonl` that is not the one the manifest
    describes (its sha256 or its count), an example the trainer could not read, or an SFT export without its comparison with the test
    set (`load_overlap_report`; W1's elicitation export and the memorisation audit's canary copy of a checked export have none)."""
    try:
        manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
        data = (path / TRAIN_FILE).read_bytes()
    except (OSError, ValueError) as e:
        raise ExportError(f"the training set cannot be read ({type(e).__name__})") from None
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ExportError(f"manifest.json is not a {FORMAT} manifest")
    if hashlib.sha256(data).hexdigest() != manifest.get("examples_sha256"):
        raise ExportError("train.jsonl does not hash to the manifest's examples_sha256: refusing to train on it")
    examples = []
    for no, row in read_rows(data, "train.jsonl", ExportError):
        examples.append(row)
        check_example(row, no, "train.jsonl")
    if len(examples) != manifest.get("n_examples"):
        raise ExportError(f"train.jsonl has {len(examples)} examples, the manifest says {manifest.get('n_examples')}")
    if manifest.get("source") != ELICITATION_SOURCE and "canary_audit" not in manifest:
        load_overlap_report(path, manifest)
    return manifest, examples, manifest_hash(manifest)


# --- reading Records --------------------------------------------------------------------------------------------------

def load_records(path: Path) -> list[TrainRecord]:
    """Records as JSON Lines of `records.record` columns: content_hash (hex), event_date (ISO 8601 with a zone), author, thread,
    text, source_kind, facet_id, trainable."""
    out = []
    for no, r in read_rows(Path(path), "records", ExportError):
        try:
            when = datetime.fromisoformat(r["event_date"])
            bytes.fromhex(r["content_hash"])
            if when.tzinfo is None or not isinstance(r["trainable"], bool):
                raise ValueError
            out.append(TrainRecord(r["content_hash"], when, str(r["author"]), str(r["thread"]), str(r["text"]), str(r["source_kind"]),
                                   str(r["facet_id"]), r["trainable"]))
        except (KeyError, TypeError, ValueError):
            raise ExportError(f"records line {no}: need content_hash (hex), event_date (ISO 8601 with a zone), author, thread, text, "
                              "source_kind, facet_id and a boolean trainable") from None
    return out


def load_grants(path: Path) -> list[GrantScope]:
    """A JSON list of {id, status, facet_ids}."""
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        return [GrantScope(str(g["id"]), str(g["status"]), tuple(str(f) for f in g["facet_ids"])) for g in rows]
    except (OSError, ValueError, KeyError, TypeError):
        raise ExportError("the grants file is not a JSON list of {id, status, facet_ids}") from None


def parse_cutoff(value: str) -> datetime:
    """`YYYY-MM` (the frozen manifest's `t`: the month's first instant, UTC) or an ISO 8601 instant with a zone."""
    try:
        if len(value) == 7:
            y, m = value.split("-")
            return datetime(int(y), int(m), 1, tzinfo=timezone.utc)
        when = datetime.fromisoformat(value)
    except ValueError:
        raise ExportError("the cutoff must be YYYY-MM or an ISO 8601 instant with a zone") from None
    if when.tzinfo is None:
        raise ExportError("the cutoff must carry a time zone")
    return when


def _source_from_db(owner_id: str, claims_json: str, frozen: FrozenTestSet) -> TrainingSource:
    from ..store.database import Database  # the store package owns every database connection
    from ..store.sealed import refuse_missing_from_store
    from ..twin.caller import OwnerCaller

    claims = json.loads(Path(claims_json).read_text(encoding="utf-8"))
    with Database(os.environ["DATABASE_URL"]).session() as conn:
        caller = OwnerCaller(owner_id, claims)
        refuse_missing_from_store(conn, owner_id, frozen, caller=caller)
        return Database.training_export_reader(conn, owner_id).read(caller)


# --- CLI --------------------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.voice.export",
                                 description="Export the style SFT training set from Records in A3's data scope (private data repo only)")
    ap.add_argument("--out", type=Path, required=True, help="output directory, outside the public repo")
    ap.add_argument("--frozen", type=Path, required=True, help="the frozen test set manifest (private)")
    ap.add_argument("--expect-sha256", required=True, help="the manifest sha256 published in the freeze addendum")
    src = ap.add_argument_group("source: the database, or two files")
    src.add_argument("--owner-id")
    src.add_argument("--claims-json", help="file holding the Owner's verified JWT claims, so row-level security applies (with --owner-id)")
    src.add_argument("--records", type=Path, help="Records as JSON Lines of records.record columns")
    src.add_argument("--grants", type=Path, help="Grants as a JSON list of {id, status, facet_ids}")
    ap.add_argument("--cutoff", help="T: YYYY-MM or an ISO 8601 instant; default: the first instant of the frozen manifest's month t")
    ap.add_argument("--context-turns", type=int, default=1, help="preceding turns of the same thread given as context (default 1)")
    ap.add_argument("--min-context", type=int, default=0, help="drop targets with fewer context turns than this (default 0: keep them)")
    ap.add_argument("--data-version", help="a label for this set; default sft-<first 12 hex of record_ids_sha256>")
    ap.add_argument("--validation-weeks", type=int, default=6, help="W: the last W weeks before T are validation, whole sessions (4 to 8, default 6)")
    ap.add_argument("--include-revoked-grants", action="store_true", help="also intersect the Facets of revoked Grants (narrower, safer)")
    ap.add_argument("--allow-no-grants", action="store_true", help=f"accept that no Grant is counted: the Facet {DEFAULT_FACET!r} alone is then in scope")
    a = ap.parse_args(argv)
    try:
        if bool(a.records) != bool(a.grants) or bool(a.owner_id) == bool(a.records):
            ap.error("give either --owner-id and --claims-json, or --records and --grants")
        if a.owner_id and (not a.claims_json or not os.environ.get("DATABASE_URL")):
            ap.error("--owner-id needs --claims-json and DATABASE_URL")
        refuse_public_repo(a.out)
        if any((a.out / f).exists() for f in (TRAIN_FILE, MANIFEST_FILE, OVERLAP_FILE, FLAGGED_FILE)):
            raise ExportError("the output directory already holds a training set: choose a new directory (nothing is overwritten)")
        verified: VerifiedFreeze = load_verified(a.frozen, a.expect_sha256)
        t = a.cutoff or verified.manifest.get("t")
        if not t:
            ap.error("--cutoff is required when the frozen manifest has no t")
        cutoff = parse_cutoff(str(t))
        settings = Settings(a.context_turns, a.min_context, a.include_revoked_grants, a.allow_no_grants, a.validation_weeks)
        source = TrainingSource(load_records(a.records), load_grants(a.grants)) if a.records else _source_from_db(a.owner_id, a.claims_json, verified.frozen)
        items = style_test_items(verified.manifest, source.records)
        ts, report, flagged = compare_with_test_set(source.records, source.grants, verified.frozen, cutoff, settings, items)
        if not ts.examples:
            raise ExportError(f"no example survives the scope ({len(source.records)} Records read, excluded by reason: "
                              f"{json.dumps(ts.excluded, sort_keys=True)})")
        n_val = sum(e["split"] == SPLITS[1] for e in ts.examples)
        if n_val == 0 or n_val == len(ts.examples):
            raise ExportError(f"{n_val} of {len(ts.examples)} examples fall in the validation window (from {ts.window_start.date()}): "
                              "both splits need examples; check T and --validation-weeks")
        manifest = build_manifest(ts, frozen_sha256=verified.sha256, cutoff=cutoff, settings=settings, data_version=a.data_version)
        manifest["overlap_sha256"] = hashlib.sha256(report).hexdigest()
        write_training_set(ts, manifest, report, flagged, a.out)
    except (PublicRepoError, FreezeError, ExportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(a.out), "n_examples": manifest["n_examples"], "n_records": manifest["n_records"],
                      "n_tokens_estimate": manifest["n_tokens_estimate"], "pseudonyms": len(manifest["pseudonyms"]),
                      "excluded_by_reason": manifest["excluded_by_reason"], "manifest_sha256": manifest_hash(manifest),
                      "overlap": {k: v["n"] for k, v in json.loads(report)["counts"].items()},
                      "overlap_sha256": manifest["overlap_sha256"], "flagged_ids_sha256": json.loads(report)["flagged_ids_sha256"]},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
