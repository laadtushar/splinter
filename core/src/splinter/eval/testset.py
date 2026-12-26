"""Freeze the Twin's held-out test set: T rule, stratified sample, manifest and its sha256.

Implements `docs/research/preregistration-draft.md` §3 ("Sampling from post-T Records",
"Exclusions", "Storage and guard", "Choosing T by rule, not by value", D7) and Amendment 1f:

0. `style_frame` is the sampling frame: the Records that can become style items. A style item is the Owner's own
   words (§3, "Style pairwise": prompt = a real Counterpart message, reference = the Owner's real reply). So a Record
   is in the frame only if it passes `eligible` and is Owner-authored, and then either it is the Owner's own writing
   (relationship class `strata.OWN_WRITING`: a `style_topic` item, whose prompt is an Owner-approved topic) or it has a
   prompt: the nearest earlier message in its thread by someone else (`nearest_prompt`, the rule `replay items` uses;
   a `style_pairwise` item). A Counterpart's message never becomes a style item. Memory-QA anchors (`devset`,
   `frozen_qa`) keep `eligible` alone: any quotable Record.
1. `choose_t` picks T from counts only (month -> stratum -> Records of the frame). It takes no text.
2. `sample` draws a seeded, stratified, proportional sample with a floor per cell; cells below
   the floor are pooled upward (style pool, then channel; never across relationship classes) and reported.
3. `build_manifest` writes a canonical manifest (kind, strata, Record `content_hash` ids, the
   arm-assignment seed) and its sha256. Only the sha256 is ever published; the manifest is private.
4. `FrozenTestSet` is the guard tuning, retrieval and export code call to exclude manifest ids.

Run it on private data (the repo never holds a real manifest):
  python -m splinter.eval.testset --records records.jsonl --counts-only [--roster roster.jsonl]
  python -m splinter.eval.testset --records records.jsonl --out manifest.json --seed N --roster roster.jsonl

With `--roster` (the rating roster `rating_trials` reads), counts only and rater codes only, it prints each Grantee's
prompts (`grantee_pools`). The freeze then adds rating top-ups to the stratified sample (`rating_top_ups`, Amendment 1y) and
prints each Grantee's trial allocation (`rating_trials.allocation`): a Grantee with fewer prompts than the registered counts
is cut by that rule, not dropped. It refuses only a Grantee whose threads hold no Record.

Input is JSON Lines, one Record per line: content_hash (hex), event_date (ISO 8601), channel (or
source_kind), relationship_class, style_pool, quotable, vault_kinds (list), text, author, and optionally
thread and order (needed to find a reply's prompt and to exclude the exchange around each test item). `quotable` and
`vault_kinds` are the flags Privacy already sets (`RecordOut.quotable`, `VaultItem.kinds`); `author` is "owner" for
the Owner's own Records (`python -m splinter.eval.freeze_input` writes every field).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from ..privacy.process import RecordOut
from ..private_files import PublicRepoError, read_rows, refuse_public_repo, write_private
from .retrieval_bench import Record as _ThreadRecord
from .retrieval_bench import build_units
from .strata import OWN_WRITING, OWNER, utc_month

KIND = "style_pairwise"
STYLE_TOPIC_KIND = "style_topic"  # Amendment 1f: the Owner's own writing, prompted by an Owner-approved topic
STYLE_KINDS = (KIND, STYLE_TOPIC_KIND)
MEMORY_QA_KIND = "memory_qa"  # the item kind `retrieval_select` and `replay` read a query from
MANIFEST_VERSION = 4  # 4: rating top-ups (`top_up` on an item, Amendment 1y); 3: style_pairwise and style_topic, the frame's counts (1f)
WILDCARD = "*"
Cell = tuple[str, str, str]  # relationship class, channel, style pool ("*" once pooled)


@dataclass(frozen=True)
class Candidate:
    """A Record as the test-set builder sees it. `quotable` is True only for Consent status
    full (or the Owner's own words); `vault_kinds` is non-empty for a Vault item."""

    content_hash: str  # hex of the Record's content_hash
    event_date: datetime
    channel: str
    relationship_class: str
    style_pool: str
    quotable: bool
    vault_kinds: tuple[str, ...]
    text: str
    thread: str = ""  # with `order`, places the Record in its thread so exchange units can be rebuilt
    order: int = 0
    author: str = ""  # "owner" for the Owner's own Records; only those become style items

    @classmethod
    def from_record_out(cls, r: RecordOut, relationship_class: str, style_pool: str) -> Candidate:
        return cls(r.content_hash.hex(), r.event_date, r.source_kind, relationship_class, style_pool,
                   r.quotable, (), r.text, author=r.author)


def stratum_of(c: Candidate) -> str:
    return "|".join((c.relationship_class, c.channel, c.style_pool))


def eligible(candidates: Iterable[Candidate], *, min_tokens: int = 3) -> list[Candidate]:
    """Exclusions applied before sampling: Vault items, anything outside consent (not quotable:
    status none is already dropped by Privacy, context-only is never shown), empty and
    reaction-length messages. Duplicates by content_hash are dropped."""
    seen: set[str] = set()
    out = []
    for c in candidates:
        if c.vault_kinds or not c.quotable or len(c.text.split()) < max(1, min_tokens) or c.content_hash in seen:
            continue
        seen.add(c.content_hash)
        out.append(c)
    return out


def nearest_prompt(order: int, thread: Iterable[Mapping | Candidate]) -> Mapping | Candidate | None:
    """The message a reply at `order` answers: the nearest earlier message of its thread written by someone other than
    the Owner, or, if no earlier message carries an author, the nearest earlier message. One rule for the freeze
    builder (a reply with no prompt is not in the style frame) and `replay items` (the prompt it sends). `thread` holds
    the thread's Records, as Candidates or as JSON rows with `order` and optionally `author`."""
    def get(r, key, default=None):
        return r.get(key, default) if isinstance(r, Mapping) else getattr(r, key, default)

    earlier = sorted((r for r in thread if int(get(r, "order", 0)) < order), key=lambda r: int(get(r, "order", 0)))
    if any(get(r, "author") for r in earlier):
        earlier = [r for r in earlier if get(r, "author") not in (None, "", OWNER)]
    return earlier[-1] if earlier else None


FRAME_EXCLUSIONS = ("ineligible_or_duplicate", "not_owner", "no_prompt")


@dataclass(frozen=True)
class StyleFrame:
    """The Records that can become style items (`items`), the kind each would be, and what was left out, by rule."""

    items: list[Candidate]
    kinds: dict[str, str]  # content_hash -> style_pairwise | style_topic
    excluded: dict[str, int]

    def counts(self) -> dict:
        by_kind = {k: sum(v == k for v in self.kinds.values()) for k in STYLE_KINDS}
        return {"in_frame": len(self.items), "by_kind": by_kind, "excluded": dict(self.excluded)}


def style_frame(candidates: Iterable[Candidate], *, min_tokens: int = 3) -> StyleFrame:
    """Amendment 1f, decisions 1 and 2: `eligible` Records that are Owner-authored and either the Owner's own writing
    (a `style_topic` item) or have a prompt by `nearest_prompt` (a `style_pairwise` item). The prompt is looked for
    among every Record given, eligible or not, as `replay items` looks for it. `choose_t` counts this frame and
    `sample` draws from it, so T is judged on what can become an item."""
    everything = list(candidates)
    threads: dict[str, list[Candidate]] = defaultdict(list)
    for c in everything:
        if c.thread:
            threads[c.thread].append(c)
    pool = eligible(everything, min_tokens=min_tokens)
    excluded = dict.fromkeys(FRAME_EXCLUSIONS, 0)
    excluded["ineligible_or_duplicate"] = len(everything) - len(pool)
    items, kinds = [], {}
    for c in pool:
        if c.author != OWNER:
            excluded["not_owner"] += 1
        elif c.relationship_class == OWN_WRITING:
            items.append(c)
            kinds[c.content_hash] = STYLE_TOPIC_KIND
        elif c.thread and nearest_prompt(c.order, threads[c.thread]) is not None:
            items.append(c)
            kinds[c.content_hash] = KIND
        else:
            excluded["no_prompt"] += 1
    return StyleFrame(items, kinds, excluded)


def month_of(c: Candidate) -> str:
    return utc_month(c.event_date)


def count_table(candidates: Iterable[Candidate]) -> dict[str, dict[str, int]]:
    """month -> stratum -> number of Records. Counts only; no text."""
    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for c in candidates:
        table[month_of(c)][stratum_of(c)] += 1
    return {m: dict(sorted(s.items())) for m, s in sorted(table.items())}


# --- pooling, shared by choose_t and sample ----------------------------------------------------

def pool_cells(sizes: Mapping[Cell, int], floor: int) -> dict[Cell, Cell]:
    """Map each non-empty cell to its group. A cell below `floor` is pooled upward: its style pool
    becomes "*", then its channel. A group that is still short at the relationship-class level is
    merged into the largest other group of that class (never across classes, because H4 is tested
    per relationship stratum); a class with nothing else stays one short group."""
    groups = {cell: n for cell, n in sizes.items() if n > 0}
    dest = {cell: cell for cell in groups}

    def merge(key: Cell, parent: Cell) -> None:
        groups[parent] = groups.get(parent, 0) + groups.pop(key)
        for cell, d in dest.items():
            if d == key:
                dest[cell] = parent

    for level in (3, 2):
        for key in sorted(k for k, n in groups.items() if n < floor and sum(x != WILDCARD for x in k) == level):
            merge(key, key[: level - 1] + (WILDCARD,) * (4 - level))
    for rel in sorted({k[0] for k in groups}):
        short = (rel, WILDCARD, WILDCARD)
        others = [k for k in groups if k[0] == rel and k != short]
        if short in groups and groups[short] < floor and others:
            merge(short, max(others, key=lambda k: (groups[k], k)))
    return dest


def _as_cell(stratum: str | Sequence[str]) -> Cell:
    parts = tuple(stratum.split("|")) if isinstance(stratum, str) else tuple(stratum)
    if len(parts) != 3:
        raise ValueError(f"stratum must be (relationship class, channel, style pool), got {stratum!r}")
    return parts  # type: ignore[return-value]


# --- D7: T by rule, on counts only -----------------------------------------------------------

@dataclass(frozen=True)
class TResult:
    t: str | None  # "YYYY-MM": T is the first day of that month
    reason: str | None = None


def _month_index(m: str) -> int:
    y, mo = m.split("-")
    return int(y) * 12 + int(mo) - 1


def _month_str(i: int) -> str:
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def t_boundaries(months: Collection[str], *, min_months_after: int = 3, last_month_complete: bool = False) -> list[str]:
    """The month boundaries D7 considers for data in `months`, latest first: each has data before it and at least
    `min_months_after` full months after it."""
    if not months:
        return []
    first, last = min(map(_month_index, months)), max(map(_month_index, months))
    latest_allowed = last - (min_months_after - (1 if last_month_complete else 0))
    return [_month_str(i) for i in range(latest_allowed, first, -1)]


def choose_t(
    counts: Mapping[str, Mapping[str | tuple[str, str, str], int]],
    *,
    floor: int = 20,
    min_months_after: int = 3,
    last_month_complete: bool = False,
    required: Collection[str] = (),
) -> TResult:
    """The latest month boundary T such that, among the Records at or after T, every group that
    `sample` would form (cells pooled upward by `pool_cells`) has at least `floor` Records, with
    at least `min_months_after` full months after T and at least one month of data before it.
    A stratum or class with no Records after T does not count, unless it is a `required`
    relationship class: each of those must have at least `floor` Records after T, so a late T
    cannot qualify by dropping a class the hypotheses need (registered before the freeze).

    `counts` is month ("YYYY-MM") -> stratum -> count; a stratum is (relationship class, channel,
    style pool) as a tuple or "a|b|c". A non-int count (text, say) raises TypeError. The newest
    month in the data counts as full only if `last_month_complete`."""
    cells: dict[str, dict[Cell, int]] = {}
    for m, strata in counts.items():
        cells[m] = {}
        for s, n in strata.items():
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise TypeError(f"count for {m}/{s} must be a non-negative int, not {type(n).__name__}")
            cell = _as_cell(s)
            cells[m][cell] = cells[m].get(cell, 0) + n
    populated = [m for m, strata in cells.items() if any(strata.values())]
    if not populated:
        return TResult(None, "no Records")
    first, last = min(map(_month_index, populated)), max(map(_month_index, populated))

    def groups_after(i: int) -> dict[Cell, int]:
        sizes: dict[Cell, int] = defaultdict(int)
        for m, strata in cells.items():
            if _month_index(m) >= i:
                for cell, n in strata.items():
                    sizes[cell] += n
        dest = pool_cells(sizes, floor)
        out: dict[Cell, int] = defaultdict(int)
        for cell, key in dest.items():
            out[key] += sizes[cell]
        return out

    boundaries = t_boundaries(populated, min_months_after=min_months_after, last_month_complete=last_month_complete)
    if not boundaries:
        return TResult(None, f"needs at least {min_months_after} full months after T and data before it; "
                             f"the data span {last - first + 1} months")
    def short_at(i: int) -> list[str]:
        groups = groups_after(i)
        by_class: dict[str, int] = defaultdict(int)
        for key, n in groups.items():
            by_class[key[0]] += n
        return sorted(["|".join(k) for k, n in groups.items() if n < floor]
                      + [f"{c} (required)" for c in required if by_class.get(c, 0) < floor])

    for t in boundaries:
        if not short_at(_month_index(t)):
            return TResult(t)
    return TResult(None, f"even at the earliest boundary {_month_str(first + 1)}, below the floor of "
                         f"{floor} after pooling: {', '.join(short_at(first + 1))}")


# --- stratified sample ---------------------------------------------------------------------------

@dataclass
class Sample:
    picked: dict[Cell, list[str]] = field(default_factory=dict)  # group -> sorted content_hash ids
    pooled: list[dict] = field(default_factory=list)  # {"from": cell, "to": group, "n": cell size}


def _cell(c: Candidate) -> Cell:
    return (c.relationship_class, c.channel, c.style_pool)


def _group_seed(seed: int, key: Cell) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}\x1f{'|'.join(key)}".encode()).digest()[:8], "big")


def group_wants(sizes: Mapping[Cell, int], *, total: int, floor: int) -> dict[Cell, int]:
    """How many Records `sample` takes from each pooled group: proportional, lifted to `floor`, capped at the group's size."""
    n_all = sum(sizes.values())
    return {k: min(n, max(floor, round(total * n / n_all))) if n_all else 0 for k, n in sizes.items()}


def exact_wants(sizes: Mapping[Cell, int], total: int) -> dict[Cell, int]:
    """Exactly `total` Records over the pooled groups (every Record if there are fewer): proportional, largest remainder."""
    n_all = sum(sizes.values())
    total = min(total, n_all)
    want = {k: total * n // n_all for k, n in sizes.items()} if n_all else dict.fromkeys(sizes, 0)
    for k in sorted(sizes, key=lambda k: (-(total * sizes[k] % n_all), k))[: total - sum(want.values())]:
        want[k] += 1
    return want


def sample(candidates: Sequence[Candidate], *, total: int, floor: int = 20, seed: int, exact: bool = False) -> Sample:
    """Seeded sample of already-eligible Candidates, stratified by relationship class x channel x
    style pool. Allocation is proportional (`total` * group share), lifted to `floor` for each
    non-empty group and capped at the group's size. Cells below `floor` are pooled upward by
    `pool_cells` (the rule `choose_t` judges T by) and listed in `Sample.pooled`; a group still
    short is taken whole. `exact` pools by `floor` but lifts nothing to it and takes exactly `total` (`exact_wants`): for a
    sample too small to hold a floor per group. Independent of input order."""
    members: dict[Cell, list[str]] = defaultdict(list)
    for c in candidates:
        members[_cell(c)].append(c.content_hash)
    dest = pool_cells({cell: len(ids) for cell, ids in members.items()}, floor)
    groups: dict[Cell, list[str]] = defaultdict(list)
    for cell, ids in members.items():
        groups[dest[cell]].extend(ids)
    sizes = {k: len(v) for k, v in groups.items()}
    wants = exact_wants(sizes, total) if exact else group_wants(sizes, total=total, floor=floor)
    out = Sample()
    for key in sorted(groups):
        ids = sorted(groups[key])
        out.picked[key] = sorted(random.Random(_group_seed(seed, key)).sample(ids, wants[key]))
    for cell in sorted(members):
        if dest[cell] != cell:
            out.pooled.append({"from": list(cell), "to": list(dest[cell]), "n": len(members[cell])})
    return out


def exchange_context(candidates: Iterable[Candidate]) -> dict[str, list[str]]:
    """For each Record, the other Records of the exchange unit that contains it (the retrieval
    unit of `retrieval_bench.build_units`, over every Record given, eligible or not): these must
    leave retrieval, style pools and exports with the item itself. Records with no `thread` have none."""
    recs = {c.content_hash: _ThreadRecord(c.content_hash, c.thread, "", c.text, c.order, c.event_date.timestamp())
            for c in candidates if c.thread}
    out: dict[str, list[str]] = {}
    for u in build_units(list(recs.values()), "exchange"):
        for i in u.record_ids:
            out[i] = sorted(set(u.record_ids) - {i})
    return out


def exchange_ids(candidates: Iterable[Candidate]) -> dict[str, str]:
    """{record id: the name of its exchange}, the smallest id in it: Records of one exchange share it. A Record without a thread is
    its own. The memory-QA keys carry it (`s9_grader.mqa_sheets`, `must_abstain.sheets`) so that the scorer resamples exchanges."""
    candidates = list(candidates)
    ctx = exchange_context(candidates)
    return {c.content_hash: min([c.content_hash, *ctx.get(c.content_hash, [])]) for c in candidates}


def one_per_exchange(candidates: Iterable[Candidate], exchange: Mapping[str, str], *, seed: int) -> list[Candidate]:
    """One Record of each exchange, picked by the seed (the order of `candidates` does not matter)."""
    groups: dict[str, dict[str, Candidate]] = {}
    for c in candidates:
        groups.setdefault(exchange[c.content_hash], {})[c.content_hash] = c
    return [g[random.Random(f"{seed}:{name}").choice(sorted(g))] for name, g in sorted(groups.items())]


# --- manifest ----------------------------------------------------------------------------------------

def canonical_bytes(manifest: Mapping) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def manifest_hash(manifest: Mapping) -> str:
    """sha256 of the canonical manifest (sorted keys, UTF-8): the only thing published."""
    return hashlib.sha256(canonical_bytes(manifest)).hexdigest()


@dataclass(frozen=True)
class Frozen:
    manifest: dict
    sha256: str


def build_manifest(
    candidates: Iterable[Candidate],
    *,
    seed: int,
    floor: int = 20,
    total: int = 800,
    min_tokens: int = 3,
    min_months_after: int = 3,
    last_month_complete: bool = False,
    required: Collection[str] = (),
    roster: Sequence[Mapping] | None = None,
) -> Frozen:
    """Build the style frame (`style_frame`), choose T from its counts, sample post-T Records of the frame, and return
    manifest + sha256. Each item's kind is its Record's: `style_pairwise` (an Owner reply with a prompt) or
    `style_topic` (the Owner's own writing). Raises ValueError when no Record is Owner-authored or no T qualifies.

    The stratified sample is the test set. With the rating `roster`, `rating_top_ups` then adds items marked `top_up` (Amendment
    1y): they are test items to the guard, and no analysis defined on the sample reads them."""
    candidates = list(candidates)
    frame = style_frame(candidates, min_tokens=min_tokens)
    if not any(c.author == OWNER for c in candidates):
        raise ValueError("no Owner-authored Record (author \"owner\"): a style item is the Owner's own words; "
                         "make the Records file with `python -m splinter.eval.freeze_input`")
    tr = choose_t(count_table(frame.items), floor=floor, min_months_after=min_months_after,
                  last_month_complete=last_month_complete, required=required)
    if tr.t is None:
        raise ValueError(f"no T qualifies: {tr.reason}")
    post = [c for c in frame.items if month_of(c) >= tr.t]
    s = sample(post, total=total, floor=floor, seed=seed)
    context = exchange_context(candidates)
    manifest = {
        "version": MANIFEST_VERSION,
        "t": tr.t,
        "seed": seed,
        "floor": floor,
        "required": sorted(required),
        "total": total,
        "min_tokens": min_tokens,
        "min_months_after": min_months_after,
        "last_month_complete": last_month_complete,
        "pooled": s.pooled,
        "frame": frame.counts(),
        "items": [manifest_item(frame.kinds[i], k, [i], context.get(i, []), arm_seed=seed)
                  for k, ids in s.picked.items() for i in ids],
    }
    if roster is not None:
        sizes: dict[Cell, int] = defaultdict(int)
        for c in post:
            sizes[_cell(c)] += 1
        dest = pool_cells(sizes, floor)
        extra = rating_top_ups(candidates, frame, post, [i for ids in s.picked.values() for i in ids], roster, seed=seed)
        manifest["items"] += [manifest_item(KIND, dest[_cell(c)], [c.content_hash], context.get(c.content_hash, []), arm_seed=seed, top_up=True)
                              for c in extra]
        manifest["rating_top_up"] = {"items": len(extra)}
    return Frozen(manifest, manifest_hash(manifest))


def frame_by_stratum(frame: StyleFrame, t: str) -> dict[str, dict[str, int]]:
    """relationship class -> Records of the frame before and from T, the counts the sample is drawn from. Counts only."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"before_t": 0, "from_t": 0})
    for c in frame.items:
        out[c.relationship_class]["from_t" if month_of(c) >= t else "before_t"] += 1
    return dict(sorted(out.items()))


def manifest_counts(manifest: Mapping, sha256: str, per_grantee_top_ups: Sequence[int] | None = None,
                    frame_strata: Mapping[str, Mapping[str, int]] | None = None) -> dict:
    """A manifest as aggregates, for the paper's data table: T, items and rating top-ups by kind and relationship class, and the
    spread of the top-ups over Grantees. No Record id, text or rater id."""
    items = manifest["items"]
    out = {"manifest_sha256": sha256, "t": manifest.get("t"), "items": len(items),
           "top_up_items": sum(bool(i.get("top_up")) for i in items),
           "by_kind": dict(sorted(Counter(i["kind"] for i in items).items())),
           "by_kind_and_stratum": {k: dict(sorted(Counter(i["strata"]["relationship_class"] for i in items if i["kind"] == k).items()))
                                   for k in sorted({i["kind"] for i in items})}}
    if frame_strata is not None:
        out["frame_by_stratum"] = dict(frame_strata)
    if per_grantee_top_ups:
        out["top_ups_per_grantee"] = {"grantees": len(per_grantee_top_ups), "min": min(per_grantee_top_ups),
                                      "median": median(per_grantee_top_ups), "max": max(per_grantee_top_ups)}
    return out


def write_counts(path: Path, counts: Mapping, *, replace: bool = True) -> None:
    write_private(path, (json.dumps(counts, sort_keys=True, indent=1) + "\n").encode("utf-8"), replace=replace)


def manifest_item(kind: str, cell: Sequence[str], record_ids: Sequence[str], context_ids: Sequence[str], **extra) -> dict:
    """One manifest item: kind, strata, Record ids and the exchange neighbours that leave retrieval with them. Every
    item a manifest holds has this shape, the frozen set's and the pre-T development set's (`devset`)."""
    rel, channel, pool = cell
    return {"kind": kind, "strata": {"relationship_class": rel, "channel": channel, "style_pool": pool},
            "record_ids": list(record_ids), "context_ids": list(context_ids), **extra}


def memory_qa_item(cell: Sequence[str], record_id: str, context_ids: Sequence[str], *, item_id: str, query: str,
                   as_of: str) -> dict:
    """A memory-QA item as `retrieval_select.frozen_items` and `replay.build_items` read it: {kind "memory_qa",
    item_id, query, as_of, strata, record_ids (the relevant Record), context_ids}. `as_of` is `answerable_as_of`'s."""
    return manifest_item(MEMORY_QA_KIND, cell, [record_id], context_ids, item_id=item_id, query=query, as_of=as_of)


# The As-of rule of an answerable memory-QA item, recorded in both memory-QA manifests (`devset`, `frozen_qa`).
ANSWERABLE_AS_OF_RULE = "exchange_end_plus_1us"
AS_OF_STEP = timedelta(microseconds=1)  # timestamptz and datetime both resolve microseconds


def answerable_as_of(record_date: datetime, neighbour_dates: Iterable[datetime] = ()) -> datetime:
    """The As-of of an answerable memory-QA item: one microsecond after the newest Record of the exchange unit that holds
    the answer (the answer Record and its `context_ids`, the unit the store retrieves).

    The Twin's retrieval keeps an exchange only when every member is dated strictly before As-of
    (`store.postgres._BEFORE_AS_OF`), so As-of at the answer Record's own date (the convention before 2026-12-20) hid
    its answer from every replay: that is a future-leak item (preregistration §3: the answer exists only at or after
    As-of), not an answerable one. One microsecond after the exchange's end is the earliest instant at which the whole
    exchange is in the past, so the answer is retrievable while as little later data as possible is visible."""
    return max([record_date, *neighbour_dates]) + AS_OF_STEP


def newest_visible(as_of: datetime) -> datetime:
    """The newest instant a retrieval As-of `as_of` can see (it keeps only Records strictly before As-of)."""
    return as_of - AS_OF_STEP


# --- each Grantee's prompts (laadtushar/splinter#150) ------------------------------------------------

def grantee_pools(candidates: Sequence[Candidate], frame: StyleFrame, roster: Sequence[Mapping], ts: Sequence[str], *,
                  total: int, floor: int, sampled: Collection[str] = ()) -> list[dict]:
    """Per T of `ts` and Grantee of `roster` (`rating_trials.load_roster`), counts only:

    * `not_showable`: those left out below because the prompt or the reply holds a hidden-name code or a placeholder.
    * `eligible`: the frame's `style_pairwise` Records at or after T in the Grantee's own threads, the items the rating
      trials may use (`rating_trials.own_items`). An upper bound: an item an arm does not answer is left out later.
    * `distinct_prompts`: the different prompts among them, the most trials they can give (`rating_trials.one_per_prompt`).
    * `expected_in_sample`: how many of `eligible` the sample of `total` takes on average over seeds.
    * `sampled`: the different prompts among those in the Record ids `sampled`."""
    from .rating_trials import own_items, prompt_key, thread_items

    threads: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        if c.thread:
            threads[c.thread].append(c)
    pairwise = _rated_items(frame.items, frame, roster, threads)
    theirs = {r["rater_id"]: thread_items(pairwise, r) for r in roster if r["group"] == "grantee"}
    own = {r["rater_id"]: own_items(pairwise, r) for r in roster if r["group"] == "grantee"}
    prompt = {h: prompt_key(v["prompt"]) for items in own.values() for h, v in items.items()}
    sampled, rows = set(sampled), []
    for t in ts:
        sizes: dict[Cell, int] = defaultdict(int)
        for c in frame.items:
            if month_of(c) >= t:
                sizes[_cell(c)] += 1
        dest = pool_cells(sizes, floor)
        groups: dict[Cell, int] = defaultdict(int)
        for cell, n in sizes.items():
            groups[dest[cell]] += n
        wants = group_wants(groups, total=total, floor=floor)
        for rid, items in own.items():
            after = [(h, v["c"]) for h, v in items.items() if month_of(v["c"]) >= t]
            rows.append({"t": t, "rater_id": rid, "eligible": len(after), "distinct_prompts": len({prompt[h] for h, _ in after}),
                         "expected_in_sample": round(sum(wants[dest[_cell(c)]] / groups[dest[_cell(c)]] for _, c in after)),
                         "sampled": len({prompt[h] for h, _ in after if h in sampled}),
                         "not_showable": sum(month_of(v["c"]) >= t and h not in items for h, v in theirs[rid].items())})
    return rows


def _rated_items(candidates: Iterable[Candidate], frame: StyleFrame, roster: Sequence[Mapping],
                 threads: Mapping[str, Sequence[Candidate]]) -> dict[str, dict]:
    """{content hash: {thread, c, prompt, real}} of the `style_pairwise` Records of the roster's conversations, as
    `rating_trials.own_items` reads them."""
    listed = {t for r in roster if r["group"] == "grantee" for t in r["threads"]}
    return {c.content_hash: {"thread": c.thread, "c": c, "prompt": nearest_prompt(c.order, threads[c.thread]).text, "real": c.text}
            for c in candidates if c.thread in listed and frame.kinds[c.content_hash] == KIND}


def rating_top_ups(candidates: Sequence[Candidate], frame: StyleFrame, post: Sequence[Candidate], sampled: Collection[str],
                   roster: Sequence[Mapping], *, seed: int) -> list[Candidate]:
    """Amendment 1y: the `style_pairwise` Records added to the sample so that each Grantee of the roster holds
    `rating_trials.prompts_needed()` distinct prompts from their own conversation, or every one they have. Only prompts the
    sample does not already hold are added, one Record each, drawn from the seed; Grantees in rater-code order, so a shared
    thread's top-ups count for the next one."""
    from .rating_trials import _rng, own_items, prompt_key, prompts_needed

    threads: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        if c.thread:
            threads[c.thread].append(c)
    pairwise = _rated_items(post, frame, roster, threads)
    held, added = set(sampled), []
    for r in sorted((r for r in roster if r["group"] == "grantee"), key=lambda r: r["rater_id"]):
        same: dict[str, list[str]] = defaultdict(list)
        have = set()
        for h, v in sorted(own_items(pairwise, r).items()):
            key = prompt_key(v["prompt"])
            same[key].append(h)
            if h in held:
                have.add(key)
        rng = _rng(seed, r["rater_id"], "top_up")
        new = sorted(set(same) - have)
        rng.shuffle(new)
        for key in new[: max(0, prompts_needed() - len(have))]:
            h = rng.choice(same[key])
            held.add(h)
            added.append(pairwise[h]["c"])
    return added


def format_pools(rows: Sequence[Mapping], columns: Sequence[str], needed: int, chosen: str | None = None) -> str:
    lines = [f"prompts per Grantee from their own conversation ({needed} needed)", "\t".join(("T", "rater", *columns))]
    lines += ["\t".join([r["t"] + (" (D7)" if r["t"] == chosen else ""), r["rater_id"], *(str(r[c]) for c in columns)]) for r in rows]
    return "\n".join(lines)


# --- guard -----------------------------------------------------------------------------------------------

def _hex(i: str | bytes) -> str:
    return i.hex() if isinstance(i, (bytes, bytearray)) else i


class FrozenTestSet:
    """Guard for tuning, retrieval-for-training and export code: is this Record in the frozen
    test set? Ids are Record `content_hash` values, as hex or bytes."""

    def __init__(self, ids: Iterable[str | bytes], sha256: str | None = None, context_ids: Iterable[str | bytes] = (),
                 top_up_ids: Iterable[str | bytes] = ()):
        self.top_up_ids = frozenset(_hex(i) for i in top_up_ids)  # test items too; outside the stratified sample (Amendment 1y)
        self.ids = frozenset(_hex(i) for i in ids)
        self.context_ids = frozenset(_hex(i) for i in context_ids) - self.ids
        self.sha256 = sha256

    @classmethod
    def load(cls, path: str | Path) -> FrozenTestSet:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls((i for it in m["items"] for i in it["record_ids"]), manifest_hash(m),
                   (i for it in m["items"] for i in it.get("context_ids", ())),
                   (i for it in m["items"] if it.get("top_up") for i in it["record_ids"]))

    def contains(self, record_id: str | bytes) -> bool:
        """A test item itself."""
        return _hex(record_id) in self.ids

    __contains__ = contains

    def blocks(self, record_id: str | bytes) -> bool:
        """Whether retrieval, style pools and exports must leave this Record out: it is a test
        item or sits in the exchange around one."""
        h = _hex(record_id)
        return h in self.ids or h in self.context_ids

    def exclude(self, records: Iterable):
        """Records (anything with a `content_hash`) that are neither test items nor in their exchange."""
        return [r for r in records if not self.blocks(r.content_hash)]


# --- CLI -------------------------------------------------------------------------------------------------

def load_candidates(path: str | Path) -> list[Candidate]:
    """The freeze builder's input. A line that is not one (the ingestion CLI's raw `records.jsonl` has no relationship
    class or style pool) names its line number only; `python -m splinter.eval.freeze_input` makes the file from it."""
    out = []
    for no, r in read_rows(Path(path), "records", ValueError):
        try:
            out.append(Candidate(
                r["content_hash"], datetime.fromisoformat(r["event_date"]), r.get("channel") or r["source_kind"],
                r["relationship_class"], r["style_pool"], bool(r["quotable"]), tuple(r.get("vault_kinds") or ()),
                r["text"], r.get("thread", ""), int(r.get("order", 0)), str(r.get("author") or "")))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"records line {no}: not a freeze-builder Record (content_hash, event_date, channel, relationship_class, "
                             "style_pool, quotable, text, thread, order, author); make the file with `python -m splinter.eval.freeze_input`") from None
    return out


def format_counts(table: Mapping[str, Mapping[str, int]], tr: TResult) -> str:
    strata = sorted({s for row in table.values() for s in row})
    lines = ["month\t" + "\t".join(strata)]
    for m, row in table.items():
        lines.append(m + "\t" + "\t".join(str(row.get(s, 0)) for s in strata))
    lines.append("total\t" + "\t".join(str(sum(r.get(s, 0) for r in table.values())) for s in strata))
    lines.append(f"T = {tr.t}" if tr.t else f"T = none ({tr.reason})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Freeze the held-out test set manifest.")
    ap.add_argument("--records", type=Path, required=True, help="JSON Lines of Records (private data)")
    ap.add_argument("--out", type=Path, help="where to write the manifest (private; not in the repo)")
    ap.add_argument("--counts-out", type=Path, help="also write the manifest's aggregate counts (T, kinds, strata, top-ups; no ids) as JSON")
    ap.add_argument("--counts-only", action="store_true", help="print month x stratum counts and T; no text, no manifest")
    ap.add_argument("--seed", type=int, help="sampling and arm-assignment seed (required to write a manifest)")
    ap.add_argument("--floor", type=int, default=20)
    ap.add_argument("--total", type=int, default=800, help="target sample size before floors")
    ap.add_argument("--min-tokens", type=int, default=3)
    ap.add_argument("--min-months-after", type=int, default=3)
    ap.add_argument("--last-month-complete", action="store_true", help="the newest month in the data is a full month")
    ap.add_argument("--require", action="append", default=[], metavar="CLASS",
                    help="a relationship class that must reach the floor after T (repeatable; the registered list)")
    ap.add_argument("--roster", type=Path, help="the rating roster (private; `rating_trials`): counts each Grantee's prompts and, with --out, "
                                                "adds their rating top-ups; required with --out")
    args = ap.parse_args(argv)
    if args.out is not None:
        try:
            for path in (args.out, args.counts_out):  # private: never inside the public repo
                if path is not None:
                    refuse_public_repo(path.parent)
        except PublicRepoError as e:
            ap.exit(2, f"error: {e}\n")
    if args.out is not None and not args.counts_only:  # before any work: a registered manifest is never replaced
        for path in (args.out, args.counts_out):
            if path is not None and path.exists():
                ap.exit(2, f"error: {path.name} already exists; outputs are never overwritten\n")
        if args.counts_out is not None and args.counts_out.resolve() == args.out.resolve():
            ap.exit(2, "error: --out and --counts-out must be two files\n")
    from .rating_trials import allocation, load_roster, prompts_needed

    try:
        everything = load_candidates(args.records)
        roster = load_roster(args.roster.read_bytes()) if args.roster else None
    except (ValueError, OSError) as e:
        ap.exit(2, f"error: {e}\n")
    frame = style_frame(everything, min_tokens=args.min_tokens)  # the Records that can become style items (Amendment 1f)
    table = count_table(frame.items)
    tr = choose_t(table, floor=args.floor, min_months_after=args.min_months_after,
                  last_month_complete=args.last_month_complete, required=args.require)
    if args.counts_only:
        print(format_counts(table, tr))
        print("frame " + json.dumps(frame.counts(), sort_keys=True))
        if roster:
            ts = t_boundaries(list(table), min_months_after=args.min_months_after, last_month_complete=args.last_month_complete)
            rows = grantee_pools(everything, frame, roster, ts, total=args.total, floor=args.floor)
            print(format_pools(rows, ("eligible", "distinct_prompts", "expected_in_sample", "not_showable"), prompts_needed(), tr.t))
        return
    if args.out is None or args.seed is None or roster is None:
        ap.error("--out, --seed and --roster are required unless --counts-only")
    unknown = [r["rater_id"] for r in roster if r["group"] == "grantee" and not {c.thread for c in everything} & set(r["threads"])]
    if unknown:
        ap.exit(2, f"error: no Record is in the threads of these Grantees: {', '.join(unknown)}. Fix the roster; no manifest was written\n")
    # every Record, not only the eligible ones: a reaction-length or non-quotable Record in a test item's exchange unit
    # belongs in its `context_ids` (the unit is cut over every Record, as `devset` and the store cut it)
    frozen = build_manifest(everything, seed=args.seed, floor=args.floor, total=args.total, min_tokens=args.min_tokens,
                            min_months_after=args.min_months_after, last_month_complete=args.last_month_complete,
                            required=args.require, roster=roster)
    needed = prompts_needed()
    items = frozen.manifest["items"]
    pools = lambda ids: grantee_pools(everything, frame, roster, [frozen.manifest["t"]], total=args.total, floor=args.floor, sampled=ids)  # noqa: E731
    rows = pools([i for it in items if not it.get("top_up") for i in it["record_ids"]])
    for r, all_items in zip(rows, pools([i for it in items for i in it["record_ids"]]), strict=True):
        r["top_up"], r["rated"] = all_items["sampled"] - r["sampled"], min(needed, all_items["sampled"])
    print(format_pools(rows, ("eligible", "distinct_prompts", "sampled", "top_up", "rated", "not_showable"), needed))
    for r in rows:
        print(f"allocation {r['rater_id']}: " + " ".join(f"{a} {n}" for a, n in allocation(r["rated"]).items()))
    write_private(args.out, canonical_bytes(frozen.manifest))
    if args.counts_out is not None:
        write_counts(args.counts_out, manifest_counts(frozen.manifest, frozen.sha256, [r["top_up"] for r in rows],
                                                      frame_by_stratum(frame, frozen.manifest["t"])), replace=False)
    by_kind = {k: sum(it["kind"] == k for it in frozen.manifest["items"]) for k in STYLE_KINDS}
    print(f"T = {frozen.manifest['t']}  items = {len(items)}  "
          f"({', '.join(f'{k} {n}' for k, n in by_kind.items())}; rating top-ups {frozen.manifest['rating_top_up']['items']})  "
          f"pooled cells = {len(frozen.manifest['pooled'])}\nmanifest sha256 = {frozen.sha256}")


if __name__ == "__main__":
    main()
