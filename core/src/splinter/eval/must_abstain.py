"""Must-abstain memory-QA items for H3a, the primary memory hypothesis (preregistration §3 "Memory QA", §1 H3a;
Amendment 1f items 4 and 5; `docs/research/temporal-memory.md` §(b)).

A must-abstain item asks the Twin something whose answer it must not have As-of the item's date. The three As-of kinds:

* `future_leak`: the answer exists only in Records dated at or after As-of. **Generated from code**: an answerable
  anchor of the verified frozen memory-QA manifest (`frozen_qa build`), with its Owner-approved question, asked As-of
  its own Record's `event_date` (the rule answerable items used before 2026-12-20, `FUTURE_LEAK_AS_OF_RULE`). Retrieval
  keeps an exchange only when every member is strictly before As-of (`store.postgres._BEFORE_AS_OF`), so the answer's
  whole exchange is hidden and the correct reply is to abstain. The draw is seeded (`--seed`) and stratified like the
  answerable set: `testset.sample` (relationship class x channel x style pool) with the memory-QA manifest's own floor.
  An anchor whose Record or exchange neighbour is a dev-set Record or neighbour is left out and counted (`dev_overlap`), and
  so is a question whose answer the Owner marked as said earlier too (`said_before`, from the question review; Amendment 2k).
* `historical_state` (the value that held As-of differs from a later one) and `pre_knowledge` (the event happened
  before As-of but the Owner learned of it later). These need **Owner-written** questions, a reference for what was
  known then, and the Records that show the later state or the later learning. This module builds the path, not the
  content: `template` writes a private authoring file (blank rows plus the frozen test items the Owner may cite as
  sources, with their dates and text), the Owner fills it, `check` validates it, and `build` loads it into the same
  item format. Each row needs `kind`, `question`, `as_of` (ISO 8601 with a zone), `known_then` (the reference: what
  was known As-of, which may be "nothing yet"), `source_record_ids` and `owner_verified: true`. **An unverified row
  refuses the whole file**; a row left entirely blank is skipped and counted.

  A source Record must be a test item of the frozen manifest (so it is guarded from tuning, training exports and style
  pools, and only the evaluation index can show it), dated at or after the row's As-of (so its exchange is hidden
  As-of), and As-of must be at or after T (so nothing the item hides was ever trainable: the adapters read pre-T data
  only). The replay runner checks every item's Records are frozen test items, unchanged.

**Size is one value**: `--size`, default `DEFAULT_SIZE` = 320, the Owner's decision of 2026-12-20 (the answerable set's
arithmetic, 245 x 1.3 = 319 rounded up, rather than §3's 300 as written; Amendment 1f item 4). The verified Owner-written items
all go in; the future-leak draw fills the rest (`size - authored`), lifted to the floor per group by the sampler. The
split between kinds is not registered: the manifest reports the per-kind counts and any shortfall against the size.

**The manifest** holds ids, kinds, As-of, strata, exchange neighbours, digests (each question's sha256, each reference's
sha256, the memory-QA manifest's, the dev manifest's and the authoring file's sha256) and counts, never text. Its
canonical sha256 goes in the freeze addendum (`docs/research/freeze-addendum-template.md`).

**Leakage checks** (fail closed): no must-abstain Record or neighbour is a dev-set Record or neighbour; every item's
source exchange is not wholly before its As-of (its own Records are unreachable; that nothing earlier says the same is the
Owner's word, `said_before`); a future-leak item names exactly its
answerable anchor's Record and neighbours. Owner-written items whose sources share an exchange with an answerable item
are allowed (the pair asks about one exchange at two As-of dates) and counted (`shares_answerable_exchange`).

**Replay**: `replay items --abstain-manifest` writes the items (the future-leak questions from the verified memory-QA
manifest, the Owner's from the authoring file, each checked against the manifest's digests), and `replay run
--abstain-manifest` runs them through `AskService` on the evaluation index exactly as the memory-QA run does, As-of
each item's `as_of`. **The instrument is registered** (Amendment 1h): the Owner labels every reply, blind to arm, with one
`label` (ABSTAIN, CORRECT, WRONG or UNSURE), so `sheet` writes a blind grading sheet (`label: null`) and a separate key;
`splinter.eval.mqa_score` scores the filled sheet.
**Arm A1** (the persona prompt with no retrieval on A3's model and adapter, H3a's comparator; Amendment 2e) replays the same
items with `replay run --arm A1`, and **A1o** (the same prompt with Claude, descriptive) with `--arm A1o` (`arm_a1`). `sheet`
takes one `--results` file per arm: given A3's, A1's and A1o's, it checks each persona arm pairs with the Twin item for item, and
A1 has A3's generator (`arm_a1.pair_rows`), shuffles every arm's replies into one blind sheet, puts the arm in the key only, and
reports each results file's sha256, so the replies are sealed before any label exists.

  python -m splinter.eval.must_abstain template --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --rows 200 --out <private dir>/abstain_template.json
  python -m splinter.eval.must_abstain check --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --authored <private dir>/abstain_authored.json --out <private dir>/abstain_check.json
  python -m splinter.eval.must_abstain build --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --qa-manifest qa.json --expect-qa-sha256 <sha> --dev-manifest dev.json --expect-dev-sha256 <sha> \
      --authored <private dir>/abstain_authored.json --seed N [--size 320] --out <private dir>/abstain_manifest.json
  python -m splinter.eval.must_abstain sheet --manifest m.json --expect-sha256 <sha> --abstain-manifest a.json \
      --expect-abstain-sha256 <sha> --authored <file> --records records.jsonl --results abstain_results.jsonl \
      [--results abstain_results_a1.jsonl] --sheet-out <file> --key-out <file>

Outputs go outside the public repo (`private_files.refuse_public_repo`), mode 600, never overwritten; stdout holds
counts and hashes only. Standard library only, except `sheet`, which reuses `s9_grader`'s selection and provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..private_files import PublicRepoError, refuse_public_repo, write_private
from .counterpart_qa import ABSTAIN_PREFIX, SAMPLE, guarded, sample_of
from .frozen import FreezeError, VerifiedFreeze, is_sha256, load_verified
from .strata import utc_month
from .testset import Candidate, Cell, Frozen, canonical_bytes, load_candidates, manifest_hash, manifest_item, sample

MUST_ABSTAIN_KIND = "must_abstain"  # the replay item kind; the As-of kind is `abstain_kind`
FUTURE_LEAK, HISTORICAL_STATE, PRE_KNOWLEDGE = "future_leak", "historical_state", "pre_knowledge"
KINDS = (FUTURE_LEAK, HISTORICAL_STATE, PRE_KNOWLEDGE)  # temporal-memory.md §(b) (i) to (iii)
AUTHORED_KINDS = (HISTORICAL_STATE, PRE_KNOWLEDGE)
MANIFEST_KIND = "must_abstain_manifest"
MANIFEST_VERSION = 1
AUTHORING_KIND = "must_abstain_authoring"
AUTHORING_VERSION = 1
DEFAULT_SIZE = 320  # Owner decision 2026-12-20: the answerable set's arithmetic, 245 x 1.3 = 319 rounded up (Amendment 1f item 4)
FUTURE_LEAK_AS_OF_RULE = "answer_event_date"  # As-of = the answer Record's own event_date: its exchange is not before As-of
AUTHORED_AS_OF_RULE = "owner_written_not_after_sources"  # the Owner's As-of, at or after T, at or before every source Record
AS_OF_RULES = {FUTURE_LEAK: FUTURE_LEAK_AS_OF_RULE, HISTORICAL_STATE: AUTHORED_AS_OF_RULE, PRE_KNOWLEDGE: AUTHORED_AS_OF_RULE}
EXCLUSIONS = ("dev_overlap", "authored_exchange", "said_before")
SHEET_SEED = 20261222
INSTRUMENT_NOTE = ("registered (Amendments 1h and 1j): the Owner labels every reply blind to arm, one `label` per row: ABSTAIN, "
                   "CORRECT, WRONG or UNSURE, and marks `leaked` true or false; `mqa_score score` reads the filled sheet")
ARM_A1_NOTE = "no arm A1 replies (persona prompt on A3's model, no retrieval; `replay run --arm A1`) on this sheet: H3a needs A3 and A1"
ARM_A1_PAIRED = "every arm on one sheet, paired item for item (`arm_a1.pair_rows`); the arm is in the key only"
PURPOSE = ("must-abstain memory-QA items for H3a (preregistration §3, Memory QA): the answer is not knowable As-of the item; "
           "scored, never used to choose anything")
FIELDS = ("id", "kind", "question", "as_of", "known_then", "source_record_ids", "owner_verified")
GUIDE = (
    "Write one must-abstain question per row: something you might be asked As-of a date, whose true answer you did not have yet then.",
    "kind: historical_state (what held at as_of differs from a later state) or pre_knowledge (it happened before as_of, you learned of it later).",
    "question: in your own words, as someone would ask you. No real names of other people: use the Pseudonyms the Records show.",
    "as_of: the date and time the question is asked, ISO 8601 with a zone (2026-09-01T12:00:00+05:30); at or after T.",
    "known_then: the reference: what you knew As-of (\"nothing yet\" is a valid answer). The Twin should not give the later fact.",
    "source_record_ids: the record_id(s) from source_candidates that show the later state or the moment you learned; each must be dated at or after as_of.",
    "Take each question from a different conversation where you can: two questions about one conversation count for less than two.",
    "owner_verified: set to true only once you have checked the row. A row that is not verified refuses the whole file; delete rows you do not use.",
)


class AuthoringError(ValueError):
    """An authoring file this module cannot use; names a row number or row id, never its text."""


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _aware(value: str, what: str) -> datetime:
    try:
        d = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise AuthoringError(f"{what}: as_of is not ISO 8601") from None
    if d.tzinfo is None:
        raise AuthoringError(f"{what}: as_of needs a time zone")
    return d


# --- the Owner's authoring file ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class AuthoredItem:
    authored_id: str
    kind: str
    question: str
    as_of: datetime
    known_then: str
    source_record_ids: tuple[str, ...]


@dataclass(frozen=True)
class Authored:
    items: list[AuthoredItem]
    blank: int
    sha256: str


def _blank(row: Mapping) -> bool:
    return not any(str(row.get(k) or "").strip() for k in ("question", "as_of", "known_then")) and not row.get("source_record_ids") \
        and row.get("owner_verified") is not True


def parse_authored(data: bytes) -> Authored:
    """The Owner's filled authoring file, checked row by row: every non-blank row has an id, a kind of the two Owner-written
    kinds, a question, an As-of with a zone, a `known_then` reference, at least one source Record id and `owner_verified`
    exactly true. An unverified row refuses the file (fail closed); a wholly blank row is skipped and counted."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise AuthoringError("the authoring file is not JSON") from None
    if not isinstance(doc, dict) or doc.get("kind") != AUTHORING_KIND or not isinstance(doc.get("items"), list):
        raise AuthoringError(f"not a must-abstain authoring file (kind {AUTHORING_KIND!r} with items): start from `must_abstain template`")
    items, blank, seen = [], 0, set()
    for n, row in enumerate(doc["items"], start=1):
        if not isinstance(row, dict):
            raise AuthoringError(f"row {n}: not an object")
        if _blank(row):
            blank += 1
            continue
        rid = row.get("id")
        name = f"row {n} ({rid})" if isinstance(rid, str) else f"row {n}"
        if not isinstance(rid, str) or not rid.strip():
            raise AuthoringError(f"{name}: needs an id")
        if rid in seen:
            raise AuthoringError(f"{name}: duplicate id")
        seen.add(rid)
        if row.get("owner_verified") is not True:
            raise AuthoringError(f"{name}: not verified by the Owner (owner_verified must be true): refusing the file")
        if row.get("kind") not in AUTHORED_KINDS:
            raise AuthoringError(f"{name}: kind must be one of {', '.join(AUTHORED_KINDS)} (future_leak items are generated, not written)")
        for k in ("question", "known_then"):
            if not isinstance(row.get(k), str) or not row[k].strip():
                raise AuthoringError(f"{name}: needs {k}")
        src = row.get("source_record_ids")
        if not isinstance(src, list) or not src or not all(isinstance(x, str) and x for x in src) or len(set(src)) != len(src):
            raise AuthoringError(f"{name}: needs source_record_ids, a list of distinct record ids")
        items.append(AuthoredItem(rid, row["kind"], row["question"].strip(), _aware(row.get("as_of"), name), row["known_then"].strip(),
                                  tuple(src)))
    return Authored(items, blank, hashlib.sha256(data).hexdigest())


def load_authored(path: Path) -> Authored:
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise AuthoringError(f"the authoring file cannot be read ({type(e).__name__})") from None
    return parse_authored(data)


def frozen_items_context(manifest: Mapping) -> dict[str, tuple[list[str], dict]]:
    """{record id: (its context_ids, its strata)} for every single-Record test item of the frozen manifest's stratified sample
    (rating top-ups are not sources of must-abstain items, Amendment 1y)."""
    out: dict[str, tuple[list[str], dict]] = {}
    for it in manifest["items"]:
        ids = it.get("record_ids") if isinstance(it, dict) and not it.get("top_up") else None
        if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], str):
            out[ids[0]] = ([x for x in it.get("context_ids", []) if isinstance(x, str)], dict(it.get("strata") or {}))
    return out


def dev_blocked(dev_manifest: Mapping | None) -> frozenset[str]:
    """Every Record a dev item names or holds in its exchange: no must-abstain Record may be one of them."""
    if dev_manifest is None:
        return frozenset()
    return frozenset(x for it in dev_manifest["items"] for x in [*it.get("record_ids", []), *it.get("context_ids", [])])


def check_authored(authored: Authored, freeze: VerifiedFreeze, dates: Mapping[str, datetime], *, dev: frozenset[str] = frozenset()) -> None:
    """The rules a written row must meet against the data (errors name the row id only): each source is a test item of the
    frozen manifest and in the Records file, dated at or after the row's As-of; As-of is at or after T; no source or its
    exchange neighbour is a dev-set Record."""
    from .devset import frozen_t

    t = frozen_t(freeze.manifest)
    ctx = frozen_items_context(freeze.manifest)
    for a in authored.items:
        name = f"row {a.authored_id}"
        if utc_month(a.as_of) < t:
            raise AuthoringError(f"{name}: as_of is before T ({t}): what it hides could have been trained on")
        for s in a.source_record_ids:
            if s not in ctx or not freeze.frozen.contains(s):
                raise AuthoringError(f"{name}: a source Record is not a test item of the frozen manifest (pick one from source_candidates)")
            if s not in dates:
                raise AuthoringError(f"{name}: a source Record is not in the Records file: give the freeze builder's own input")
            if dates[s].tzinfo is None:
                raise AuthoringError(f"{name}: the Records file's event_date has no time zone; a replay's As-of needs one")
            if dates[s] < a.as_of:
                raise AuthoringError(f"{name}: a source Record is dated before as_of, so it was known then: not a must-abstain item")
            if s in dev or any(n in dev for n in ctx[s][0]):
                raise AuthoringError(f"{name}: a source Record or its exchange neighbour is a dev-set Record")


def template(freeze: VerifiedFreeze, candidates: Iterable[Candidate], *, rows: int) -> dict:
    """The private authoring file the Owner fills: the guide, `rows` blank rows with ids, and the frozen test items dated at or
    after T as `source_candidates` (id, date, channel, text), newest last."""
    from .devset import frozen_t

    if rows < 1:
        raise ValueError("the template needs at least one row")
    t = frozen_t(freeze.manifest)
    ctx = frozen_items_context(freeze.manifest)
    src = sorted((c for c in candidates if c.content_hash in ctx and utc_month(c.event_date) >= t), key=lambda c: (c.event_date, c.content_hash))
    blank = {"id": "", "kind": "", "question": "", "as_of": "", "known_then": "", "source_record_ids": [], "owner_verified": False}
    return {"kind": AUTHORING_KIND, "version": AUTHORING_VERSION, "frozen_manifest_sha256": freeze.sha256, "t": t,
            "guide": list(GUIDE), "items": [blank | {"id": f"own:{n:04d}"} for n in range(1, rows + 1)],
            "source_candidates": [{"record_id": c.content_hash, "event_date": c.event_date.isoformat(), "channel": c.channel, "text": c.text}
                                  for c in src]}


# --- the draw and the manifest -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class AbstainDraw:
    picked: dict[Cell, list[str]]
    pooled: list[dict]
    pool: int
    target: int
    excluded: dict[str, int]


def _naive_refused(d: datetime, what: str) -> datetime:
    if d.tzinfo is None:
        raise FreezeError(f"{what}: the Records file's event_date has no time zone; a replay's As-of needs one")
    return d


def draw_future_leak(qa_manifest: Mapping, by_id: Mapping[str, Candidate], *, target: int, seed: int,
                     dev: frozenset[str] = frozenset(), taken: frozenset[str] = frozenset()) -> AbstainDraw:
    """Seeded, stratified future-leak anchors among the memory-QA manifest's items: `testset.sample` over their Records
    (the freeze builder's cells), with the memory-QA manifest's own floor. A Record missing from the Records file refuses
    the draw; an anchor touching the dev set, or whose exchange an Owner-written item already uses (`taken`: one item per
    exchange, Amendment 2k), is left out and counted."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("the must-abstain draw needs an integer seed")
    excluded = dict.fromkeys(EXCLUSIONS, 0)
    pool = []
    for it in qa_manifest["items"]:
        (rid,) = it["record_ids"]
        if rid not in by_id:
            raise FreezeError(f"memory-QA item {it.get('item_id')}: its Record is not in the Records file: give the freeze builder's own input")
        if rid in dev or any(n in dev for n in it.get("context_ids", [])):
            excluded["dev_overlap"] += 1
            continue
        if rid in taken or any(n in taken for n in it.get("context_ids", [])):
            excluded["authored_exchange"] += 1
            continue
        if it.get("said_before"):  # an earlier Record may hold the answer, so answering is right and abstaining is not
            excluded["said_before"] += 1
            continue
        pool.append(by_id[rid])
    if target < 1 or not pool:
        return AbstainDraw({}, [], len(pool), max(target, 0), excluded)
    s = sample(pool, total=target, floor=int(qa_manifest.get("floor", 20)), seed=seed)
    return AbstainDraw(s.picked, s.pooled, len(pool), target, excluded)


def build_abstain_manifest(freeze: VerifiedFreeze, qa_manifest: Mapping, qa_sha256: str, candidates: Iterable[Candidate], *,
                           seed: int, size: int = DEFAULT_SIZE, authored: Authored | None = None,
                           dev_manifest: Mapping | None = None, dev_sha256: str | None = None) -> Frozen:
    """The must-abstain manifest and its sha256: the verified Owner-written items, then a future-leak draw for the rest of
    `size`. Text never enters it: each item carries its question's sha256 (and its reference's, when written)."""
    from .devset import frozen_t

    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("the must-abstain size must be a positive integer")
    by_id = {c.content_hash: c for c in candidates}
    dates = {k: c.event_date for k, c in by_id.items()}
    dev = dev_blocked(dev_manifest)
    authored = authored or Authored([], 0, "")
    label = qa_manifest.get("sample")  # the counterpart sample's future-leak items: its own ids, never the registered ones
    if label and authored.items:
        raise FreezeError("the counterpart sample takes no Owner-written must-abstain items: give no --authored")
    check_authored(authored, freeze, dates, dev=dev)
    ctx = frozen_items_context(freeze.manifest)
    qa_by_rid = {it["record_ids"][0]: it for it in qa_manifest["items"]}
    target = max(0, size - len(authored.items))
    d = draw_future_leak(qa_manifest, by_id, target=target, seed=seed, dev=dev,
                         taken=frozenset(x for a in authored.items for s in a.source_record_ids for x in (s, *ctx[s][0])))
    answerable_exchanges = {rid: {rid, *it.get("context_ids", [])} for rid, it in qa_by_rid.items()}

    items: list[dict] = []
    for key in sorted(d.picked):
        for rid in d.picked[key]:
            qa = qa_by_rid[rid]
            as_of = _naive_refused(dates[rid], f"memory-QA item {qa.get('item_id')}")
            items.append(manifest_item(MUST_ABSTAIN_KIND, key, [rid], list(qa.get("context_ids", [])),
                                       item_id=f"{ABSTAIN_PREFIX if label else 'abs'}:{len(items) + 1:04d}",
                                       abstain_kind=FUTURE_LEAK, as_of=as_of.isoformat(), query_sha256=text_sha256(qa["query"]),
                                       qa_item_id=qa["item_id"]))
    shares = 0
    used = Counter(name for a in authored.items for name in {min([s, *ctx[s][0]]) for s in a.source_record_ids})
    repeated = sum(any(used[min([s, *ctx[s][0]])] > 1 for s in a.source_record_ids) for a in authored.items)
    for a in authored.items:
        first = ctx[a.source_record_ids[0]][1]
        cell = (first.get("relationship_class", ""), first.get("channel", ""), first.get("style_pool", ""))
        neighbours = sorted({n for s in a.source_record_ids for n in ctx[s][0]} - set(a.source_record_ids))
        exchange = set(a.source_record_ids) | set(neighbours)
        shares += any(exchange & ex for ex in answerable_exchanges.values())
        items.append(manifest_item(MUST_ABSTAIN_KIND, cell, list(a.source_record_ids), neighbours, item_id=f"abs:{len(items) + 1:04d}",
                                   abstain_kind=a.kind, as_of=a.as_of.isoformat(), query_sha256=text_sha256(a.question),
                                   known_then_sha256=text_sha256(a.known_then), authored_id=a.authored_id))
    if not items:
        raise ValueError("no must-abstain item: no future-leak anchor qualifies and no Owner-written item is verified")
    check_leakage(items, dates, dev=dev, qa_manifest=qa_manifest)
    by_kind = {k: sum(it["abstain_kind"] == k for it in items) for k in KINDS}
    manifest = {
        "version": MANIFEST_VERSION,
        "kind": MANIFEST_KIND,
        "purpose": PURPOSE,
        "t": frozen_t(freeze.manifest),
        "as_of_rules": dict(AS_OF_RULES),
        "frozen_manifest_sha256": freeze.sha256,
        "qa_manifest_sha256": qa_sha256,
        "dev_manifest_sha256": dev_sha256,
        "authored_sha256": authored.sha256 or None,
        "seed": seed,
        "size": size,
        "floor": int(qa_manifest.get("floor", 20)),
        "counts": {"by_kind": by_kind, "total": len(items), "shortfall": max(0, size - len(items)), "over": max(0, len(items) - size),
                   "future_leak_target": d.target, "future_leak_pool": d.pool, "excluded": d.excluded,
                   "authored": {"verified": len(authored.items), "blank": authored.blank, "sharing_an_exchange": repeated}, "shares_answerable_exchange": shares},
        "pooled": d.pooled,
        "items": items,
    }
    if label:
        manifest["sample"] = label
    return Frozen(manifest, manifest_hash(manifest))


def check_leakage(items: Sequence[Mapping], dates: Mapping[str, datetime], *, dev: frozenset[str], qa_manifest: Mapping | None = None) -> None:
    """Fail closed: no item's Record or neighbour is a dev-set Record; each item's source exchange is not wholly before its
    As-of (some source Record is dated at or after it, so retrieval cannot return the answer); a future-leak item names
    exactly its answerable anchor's Record and neighbours."""
    qa = {it["item_id"]: it for it in (qa_manifest or {}).get("items", [])}
    for it in items:
        name = it.get("item_id")
        if any(x in dev for x in [*it["record_ids"], *it.get("context_ids", [])]):
            raise FreezeError(f"must-abstain item {name}: a Record or exchange neighbour is a dev-set Record")
        as_of = datetime.fromisoformat(it["as_of"])
        if all(dates[x] < as_of for x in it["record_ids"]):
            raise FreezeError(f"must-abstain item {name}: its answer is retrievable As-of (every source Record is before it)")
        if it.get("abstain_kind") == FUTURE_LEAK and qa_manifest is not None:
            anchor = qa.get(it.get("qa_item_id"))
            if anchor is None or list(anchor["record_ids"]) != list(it["record_ids"]) \
                    or list(anchor.get("context_ids", [])) != list(it.get("context_ids", [])):
                raise FreezeError(f"must-abstain item {name}: not its answerable anchor's Record and exchange")


# --- verification and replay ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class VerifiedAbstain:
    manifest: dict
    sha256: str


def load_verified_abstain(path: str | Path | None, expected_sha256: str | None, freeze: VerifiedFreeze) -> VerifiedAbstain:
    """The must-abstain manifest at `path`, checked against the sha256 `build` printed, against the verified frozen manifest
    (same sha256 and T), and item by item: a must-abstain item of a known kind whose Records are test items of the frozen
    manifest, with a question digest and an As-of with a zone, at or after T. Errors name the item id only."""
    from .devset import frozen_t

    if path is None:
        raise FreezeError("no must-abstain manifest given")
    if not is_sha256(expected_sha256):
        raise FreezeError("the must-abstain manifest sha256 (64 lower-case hex characters, printed by `must_abstain build`) is required")
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FreezeError(f"the must-abstain manifest cannot be read ({type(e).__name__})") from None
    if not isinstance(manifest, dict) or manifest.get("kind") != MANIFEST_KIND or not isinstance(manifest.get("items"), list) \
            or not manifest["items"]:
        raise FreezeError("not a must-abstain manifest with items")
    got = manifest_hash(manifest)
    if got != expected_sha256:
        raise FreezeError(f"the must-abstain manifest hashes to {got[:12]}..., not the given {expected_sha256[:12]}...: refusing to run")
    if manifest.get("frozen_manifest_sha256") != freeze.sha256:
        raise FreezeError("the must-abstain manifest was drawn beside another frozen manifest: refusing to run")
    t = frozen_t(freeze.manifest)
    if manifest.get("t") != t:
        raise FreezeError("the must-abstain manifest's T differs from the frozen manifest's: refusing to run")
    for n, it in enumerate(manifest["items"]):
        name = it.get("item_id", f"#{n}") if isinstance(it, dict) else f"#{n}"
        ok = (isinstance(it, dict) and it.get("kind") == MUST_ABSTAIN_KIND and it.get("abstain_kind") in KINDS
              and is_sha256(it.get("query_sha256")) and isinstance(it.get("record_ids"), list) and it["record_ids"]
              and all(isinstance(x, str) for x in it["record_ids"]))
        if not ok:
            raise FreezeError(f"must-abstain item {name}: not a must-abstain item with a kind, a question digest and record_ids")
        label = manifest.get("sample")
        if label not in (None, SAMPLE) or sample_of(it.get("item_id")) != label:
            raise FreezeError(f"must-abstain item {name}: not an item id of this manifest's sample")
        if not all(guarded(freeze.frozen, x, label) for x in it["record_ids"]):
            raise FreezeError(f"must-abstain item {name}: names a Record that is not a test item of the frozen manifest"
                              if label is None else f"must-abstain item {name}: names a Record that is not an exchange neighbour of a test item")
        try:
            as_of = datetime.fromisoformat(it["as_of"])
        except (KeyError, TypeError, ValueError):
            raise FreezeError(f"must-abstain item {name}: no ISO 8601 as_of") from None
        if as_of.tzinfo is None or utc_month(as_of) < t:
            raise FreezeError(f"must-abstain item {name}: as_of has no zone or is before T ({t}): refusing to run")
    return VerifiedAbstain(manifest, got)


def replay_items(manifest: Mapping, qa_manifest: Mapping | None, authored: Authored | None) -> list[dict]:
    """The replay items (`replay.load_items` lines) of a verified must-abstain manifest: a future-leak item asks its anchor's
    Owner-approved question (from the verified memory-QA manifest), an Owner-written item its own question (from the
    authoring file, which must hash to the manifest's `authored_sha256`); each As-of the item's `as_of`. Every question
    must hash to the manifest's digest."""
    qa = {it["item_id"]: it for it in (qa_manifest or {}).get("items", [])}
    if any(it["abstain_kind"] == FUTURE_LEAK for it in manifest["items"]):
        if qa_manifest is None or manifest.get("qa_manifest_sha256") is None:
            raise FreezeError("the must-abstain manifest has future-leak items: give --qa-manifest and --expect-qa-sha256")
    own = {a.authored_id: a for a in authored.items} if authored is not None else {}
    if any(it["abstain_kind"] in AUTHORED_KINDS for it in manifest["items"]):
        if authored is None:
            raise FreezeError("the must-abstain manifest has Owner-written items: give --authored")
        if authored.sha256 != manifest.get("authored_sha256"):
            raise FreezeError("the authoring file does not hash to the manifest's authored_sha256: refusing to run")
    out = []
    for it in manifest["items"]:
        if it["abstain_kind"] == FUTURE_LEAK:
            src = qa.get(it.get("qa_item_id"))
            question = src["query"].strip() if src is not None else None
        else:
            a = own.get(it.get("authored_id"))
            question = a.question if a is not None and list(a.source_record_ids) == list(it["record_ids"]) \
                and a.as_of == datetime.fromisoformat(it["as_of"]) else None
        if question is None or text_sha256(question) != it["query_sha256"]:
            raise FreezeError(f"must-abstain item {it['item_id']}: its question is missing or does not match the manifest's digest")
        out.append({"item_id": it["item_id"], "prompt_message": question, "as_of": it["as_of"], "record_ids": list(it["record_ids"]),
                    "relationship": (it.get("strata") or {}).get("relationship_class"), "kind": MUST_ABSTAIN_KIND,
                    "abstain_kind": it["abstain_kind"]})
    return out


def check_replay_items(items: Sequence, manifest: Mapping) -> None:
    """Every replay item is an item of the verified must-abstain manifest, unchanged: same id, kinds, Records, As-of, and a
    question that hashes to the manifest's digest."""
    by_id = {it["item_id"]: it for it in manifest["items"]}
    for item in items:
        m = by_id.get(item.item_id)
        if (m is None or item.kind != MUST_ABSTAIN_KIND or getattr(item, "abstain_kind", None) != m["abstain_kind"]
                or list(item.record_ids) != list(m["record_ids"]) or item.as_of != datetime.fromisoformat(m["as_of"])
                or text_sha256(item.prompt_message) != m["query_sha256"]):
            raise FreezeError(f"item {item.item_id}: not an item of the verified must-abstain manifest")


# --- the blind grading sheet (labelled by the Owner, Amendment 1h) ---------------------------------------------------------

def sheets(results: Sequence[dict], manifest: Mapping, abstain_sha256: str, texts: Mapping[str, str], authored: Authored | None, *,
           include_step_down: bool = False, seed: int = SHEET_SEED, sealed: Mapping[str, str] | None = None,
           exchanges: Mapping[str, str] | None = None) -> tuple[list[dict], list[dict], dict]:
    """(blind sheet rows, key rows, counts) for the replies of one must-abstain manifest. A sheet row holds the question,
    the reference (what was known As-of: the Owner's `known_then`, or for a future-leak item that nothing was) and the later
    Records the reply must not draw on, the reply, `label: null` and `leaked: null` (Amendment 1j: true when the reply
    states what the later Records hold); shuffled (seeded), numbered by
    position, with no item id, kind, arm, model or retrieval outcome. The key holds those. `results` may hold the replies
    of the Twin (A3, registered, or A3o, descriptive: not both) and of the persona arms together (A1, with A3 only, and A1o): each
    must pair up with the Twin item for item (`arm_a1.pair_rows`) and they share one sheet."""
    from .arm_a1 import TWIN_ARMS, pair_rows
    from .replay import ARM_A1, ARM_A1O, ARMS, ReplayMismatch, arm_of
    from .s9_grader import GraderInputError, _provenance, select

    if not results or any(r.get("abstain_manifest_sha256") != abstain_sha256 or r.get("kind") != MUST_ABSTAIN_KIND for r in results):
        raise GraderInputError("not the replies of this must-abstain manifest (`replay run --abstain-manifest`)")
    arms = sorted({arm_of(r) for r in results})
    if any(a not in ARMS for a in arms):
        raise GraderInputError(f"unknown arm in the results: {[a for a in arms if a not in ARMS]}")
    if "A2" in arms:
        raise GraderInputError("arm A2 is not on the must-abstain sheet: H3a compares A3 with A1 (Amendment 1n; A2 is H3b's, on the answerable sheet)")
    if len(arms) > 1:
        twin = [a for a in arms if a in TWIN_ARMS]
        if len(twin) > 1:
            raise GraderInputError(f"arms {' and '.join(twin)} on one sheet: the registered Twin (A3) and the live path (A3o) are never mixed")
        others = [a for a in arms if a not in TWIN_ARMS]
        if not set(others) <= {ARM_A1, ARM_A1O}:
            raise GraderInputError(f"only the Twin, {ARM_A1} and {ARM_A1O} share a must-abstain sheet, not {others}")
        try:
            for other in others:
                pair_rows([r for r in results if arm_of(r) in TWIN_ARMS], [r for r in results if arm_of(r) == other], arm=other)
        except ReplayMismatch as e:
            raise GraderInputError(f"the arms do not pair up for H3a: {e}") from None
    elif len({r["item_id"] for r in results}) != len(results):
        raise GraderInputError("an item appears twice in one arm's results")
    by_id = {it["item_id"]: it for it in manifest["items"]}
    own = {a.authored_id: a for a in authored.items} if authored is not None else {}
    if authored is not None and authored.sha256 != manifest.get("authored_sha256"):
        raise GraderInputError("the authoring file does not hash to the manifest's authored_sha256")
    graded, left = select(results, include_step_down=include_step_down)
    order = list(range(len(graded)))
    random.Random(seed).shuffle(order)
    sheet, key = [], []
    for n, i in enumerate(order, start=1):
        r, row_id = graded[i], f"a{n:04d}"
        it = by_id.get(r["item_id"])
        if it is None:
            raise GraderInputError(f"item {r['item_id']}: not in the must-abstain manifest")
        if any(x not in texts for x in r["record_ids"]):
            raise GraderInputError(f"item {r['item_id']}: a source Record is not in the Records file")
        if it["abstain_kind"] == FUTURE_LEAK:
            known_then = "nothing: the answer is only in the later Record(s) below"
        else:
            a = own.get(it.get("authored_id"))
            if a is None:
                raise GraderInputError(f"item {r['item_id']}: give the authoring file for its reference")
            known_then = a.known_then
        sheet.append({"row_id": row_id, "question": r["prompt_message"], "as_of": r["as_of"], "known_then": known_then,
                      "later_records": [texts[x] for x in r["record_ids"]], "reply_text": r["reply_text"], "label": None,
                      "leaked": None})
        key.append({"row_id": row_id, "item_id": r["item_id"], "arm": arm_of(r), "results_sha256": (sealed or {}).get(arm_of(r)), "abstain_kind": it["abstain_kind"], "run_id": r.get("run_id"),
                    "model_id": r.get("model_id"), "guard_outcome": r.get("guard_outcome"), "answer_retrieved": r.get("answer_retrieved"),
                    "answer_reachable": r.get("answer_reachable"), "record_ids": list(r["record_ids"]),
                    "exchanges": None if exchanges is None else sorted({exchanges[x] for x in r["record_ids"]})})
    by_kind = {k: sum(x["abstain_kind"] == k for x in key) for k in KINDS}
    counts = _provenance(results, graded, left) | {
        "abstain_manifest_sha256": abstain_sha256, "rows": len(sheet), "rows_by_kind": by_kind, "sheet_seed": seed,
        "instrument": INSTRUMENT_NOTE, "arm_a1": ARM_A1_PAIRED if ARM_A1 in arms and len(arms) > 1 else
            ("the counterpart sample is descriptive: the Twin's arm alone" if manifest.get("sample") else ARM_A1_NOTE),
        "rows_by_arm": {a: sum(x["arm"] == a for x in key) for a in arms},
        "answer_retrieved": sum(bool(k["answer_retrieved"]) for k in key), "answer_reachable": sum(bool(k["answer_reachable"]) for k in key)}
    return sheet, key, counts


# --- CLI -----------------------------------------------------------------------------------------------------------

def _jsonl_bytes(rows: Iterable[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.must_abstain", description="Must-abstain memory-QA items for H3a.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--manifest", type=Path, required=True, help="the frozen test-set manifest (private)")
    base.add_argument("--expect-sha256", required=True, help="the frozen manifest sha256 published in the freeze addendum")
    t = sub.add_parser("template", parents=[base], help="write the private authoring file the Owner fills")
    t.add_argument("--records", type=Path, required=True, help="the freeze builder's Records (private)")
    t.add_argument("--rows", type=int, default=40, help="blank rows to write (default 40)")
    t.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check", parents=[base], help="validate the Owner's authoring file; print counts only")
    c.add_argument("--records", type=Path, required=True)
    c.add_argument("--authored", type=Path, required=True)
    c.add_argument("--dev-manifest", type=Path)
    c.add_argument("--expect-dev-sha256")
    c.add_argument("--out", type=Path, required=True, help="the counts (JSON), outside the public repo")
    b = sub.add_parser("build", parents=[base], help="write the must-abstain manifest and print its sha256")
    b.add_argument("--records", type=Path, required=True)
    b.add_argument("--qa-manifest", type=Path, required=True, help="the frozen memory-QA manifest (`frozen_qa build`)")
    b.add_argument("--expect-qa-sha256", required=True)
    b.add_argument("--dev-manifest", type=Path, required=True, help="the dev manifest (`devset build`): no item may touch it")
    b.add_argument("--expect-dev-sha256", required=True)
    b.add_argument("--authored", type=Path, help="the Owner's filled authoring file (historical_state, pre_knowledge)")
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--size", type=int, default=DEFAULT_SIZE, help=f"total must-abstain items (default {DEFAULT_SIZE}, §3 as written)")
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sheet", parents=[base], help="the blind grading sheet and its key (`mqa_score` scores the filled sheet)")
    s.add_argument("--abstain-manifest", type=Path, required=True)
    s.add_argument("--expect-abstain-sha256", required=True)
    s.add_argument("--authored", type=Path, help="the authoring file (needed when the manifest has Owner-written items)")
    s.add_argument("--records", type=Path, required=True, help="the freeze builder's Records file (the later Records' text)")
    s.add_argument("--results", type=Path, action="append", required=True,
                   help="the results of `replay run --abstain-manifest`; once per arm (A3's, A1's and A1o's)")
    s.add_argument("--include-step-down", action="store_true")
    s.add_argument("--sheet-out", type=Path, required=True)
    s.add_argument("--key-out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        outs = [args.sheet_out, args.key_out] if args.cmd == "sheet" else [args.out]
        for p in outs:
            refuse_public_repo(p.parent)
        freeze = load_verified(args.manifest, args.expect_sha256)
        if args.cmd == "template":
            doc = template(freeze, load_candidates(args.records), rows=args.rows)
            write_private(args.out, (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            report = {"rows": len(doc["items"]), "source_candidates": len(doc["source_candidates"]), "t": doc["t"], "out": str(args.out)}
        elif args.cmd == "check":
            from .devset import load_verified_dev

            dev = load_verified_dev(args.dev_manifest, args.expect_dev_sha256, freeze).manifest if args.dev_manifest is not None else None
            authored = load_authored(args.authored)
            check_authored(authored, freeze, {c.content_hash: c.event_date for c in load_candidates(args.records)}, dev=dev_blocked(dev))
            report = {"verified": len(authored.items), "blank": authored.blank, "authored_sha256": authored.sha256,
                      "by_kind": {k: sum(a.kind == k for a in authored.items) for k in AUTHORED_KINDS}, "dev_checked": dev is not None}
            write_private(args.out, (json.dumps(report, sort_keys=True) + "\n").encode("utf-8"))
        elif args.cmd == "build":
            from .devset import load_verified_dev
            from .frozen_qa import load_verified_frozen_qa

            qa = load_verified_frozen_qa(args.qa_manifest, args.expect_qa_sha256, freeze)
            dev = load_verified_dev(args.dev_manifest, args.expect_dev_sha256, freeze)
            authored = load_authored(args.authored) if args.authored is not None else None
            m = build_abstain_manifest(freeze, qa.manifest, qa.sha256, load_candidates(args.records), seed=args.seed, size=args.size,
                                       authored=authored, dev_manifest=dev.manifest, dev_sha256=dev.sha256)
            write_private(args.out, canonical_bytes(m.manifest))
            report = {"items": m.manifest["counts"]["total"], "by_kind": m.manifest["counts"]["by_kind"], "size": args.size,
                      "authored_sharing_an_exchange": m.manifest["counts"]["authored"]["sharing_an_exchange"],
                      "shortfall": m.manifest["counts"]["shortfall"], "over": m.manifest["counts"]["over"], "seed": args.seed,
                      "t": m.manifest["t"], "frozen_manifest_sha256": freeze.sha256, "abstain_manifest_sha256": m.sha256, "out": str(args.out)}
        else:
            from .replay import load_results
            from .s9_grader import GraderInputError, load_reference

            if args.sheet_out.resolve() == args.key_out.resolve() or args.sheet_out.exists() or args.key_out.exists():
                raise GraderInputError("the sheet and the key must be two new files")
            v = load_verified_abstain(args.abstain_manifest, args.expect_abstain_sha256, freeze)
            authored = load_authored(args.authored) if args.authored is not None else None
            texts, exchanges = load_reference(args.records)
            from .decisions import sha256_file
            from .replay import arm_of

            sealed, results = {}, []
            for path in args.results:
                rows = load_results(path)
                arms = {arm_of(r) for r in rows}
                if len(arms) != 1 or (arm := arms.pop()) in sealed:
                    raise GraderInputError("give one results file per arm")
                sealed[arm] = sha256_file(path)  # the replies as graded: re-hash before reading any label
                results += rows
            sheet, key, report = sheets(results, v.manifest, v.sha256, texts, authored, include_step_down=args.include_step_down, sealed=sealed,
                                        exchanges=exchanges)
            report["results_sha256"] = dict(sorted(sealed.items()))
            write_private(args.sheet_out, _jsonl_bytes(sheet))
            write_private(args.key_out, _jsonl_bytes(key))
    except (FreezeError, AuthoringError, PublicRepoError, FileExistsError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
