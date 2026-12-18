"""Freeze the Twin's held-out test set: T rule, stratified sample, manifest and its sha256.

Implements `docs/research/preregistration-draft.md` §3 ("Sampling from post-T Records",
"Exclusions", "Storage and guard", "Choosing T by rule, not by value", D7):

1. `choose_t` picks T from counts only (month -> stratum -> eligible Records). It takes no text.
2. `sample` draws a seeded, stratified, proportional sample with a floor per cell; cells below
   the floor are pooled upward (style pool, then channel; never across relationship classes) and reported.
3. `build_manifest` writes a canonical manifest (kind, strata, Record `content_hash` ids, the
   arm-assignment seed) and its sha256. Only the sha256 is ever published; the manifest is private.
4. `FrozenTestSet` is the guard tuning, retrieval and export code call to exclude manifest ids.

Run it on private data (the repo never holds a real manifest):
  python -m splinter.eval.testset --records records.jsonl --counts-only
  python -m splinter.eval.testset --records records.jsonl --out manifest.json --seed N

Input is JSON Lines, one Record per line: content_hash (hex), event_date (ISO 8601), channel (or
source_kind), relationship_class, style_pool, quotable, vault_kinds (list), text. `quotable` and
`vault_kinds` are the flags Privacy already sets (`RecordOut.quotable`, `VaultItem.kinds`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..privacy.process import RecordOut

KIND = "style_pairwise"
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

    @classmethod
    def from_record_out(cls, r: RecordOut, relationship_class: str, style_pool: str) -> Candidate:
        return cls(r.content_hash.hex(), r.event_date, r.source_kind, relationship_class, style_pool,
                   r.quotable, (), r.text)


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


def month_of(c: Candidate) -> str:
    return f"{c.event_date.year:04d}-{c.event_date.month:02d}"


def count_table(candidates: Iterable[Candidate]) -> dict[str, dict[str, int]]:
    """month -> stratum -> number of Records. Counts only; no text."""
    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for c in candidates:
        table[month_of(c)][stratum_of(c)] += 1
    return {m: dict(sorted(s.items())) for m, s in sorted(table.items())}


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


def choose_t(
    counts: Mapping[str, Mapping[str, int]],
    *,
    floor: int = 20,
    min_months_after: int = 3,
    last_month_complete: bool = False,
) -> TResult:
    """The latest month boundary T such that every non-empty stratum has at least `floor`
    Records at or after T, with at least `min_months_after` full months after T and at least one
    month of data before it. `counts` is month ("YYYY-MM") -> stratum -> count; any non-int
    count (text, say) raises TypeError. The newest month in the data counts as full only if
    `last_month_complete`."""
    for m, strata in counts.items():
        for s, n in strata.items():
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise TypeError(f"count for {m}/{s} must be a non-negative int, not {type(n).__name__}")
    populated = [m for m, strata in counts.items() if any(strata.values())]
    if not populated:
        return TResult(None, "no Records")
    first, last = min(map(_month_index, populated)), max(map(_month_index, populated))
    totals_by_stratum = defaultdict(int)
    for strata in counts.values():
        for s, n in strata.items():
            totals_by_stratum[s] += n
    strata_all = sorted(s for s, n in totals_by_stratum.items() if n > 0)

    def after(i: int) -> dict[str, int]:
        tot = dict.fromkeys(strata_all, 0)
        for m, strata in counts.items():
            if _month_index(m) >= i:
                for s, n in strata.items():
                    tot[s] += n
        return tot

    latest_allowed = last - (min_months_after - (1 if last_month_complete else 0))  # full months: i..last(-1)
    if latest_allowed <= first:
        return TResult(None, f"needs at least {min_months_after} full months after T and data before it; "
                             f"the data span {last - first + 1} months")
    for i in range(latest_allowed, first, -1):
        if all(n >= floor for n in after(i).values()):
            return TResult(_month_str(i))
    short = sorted(s for s, n in after(first + 1).items() if n < floor)
    return TResult(None, f"even at the earliest boundary {_month_str(first + 1)}, strata below the floor of "
                         f"{floor}: {', '.join(short)}")


# --- stratified sample ---------------------------------------------------------------------------

@dataclass
class Sample:
    picked: dict[Cell, list[str]] = field(default_factory=dict)  # group -> sorted content_hash ids
    pooled: list[dict] = field(default_factory=list)  # {"from": cell, "to": group, "n": cell size}


def _cell(c: Candidate) -> Cell:
    return (c.relationship_class, c.channel, c.style_pool)


def _group_seed(seed: int, key: Cell) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}\x1f{'|'.join(key)}".encode()).digest()[:8], "big")


def sample(candidates: Sequence[Candidate], *, total: int, floor: int = 20, seed: int) -> Sample:
    """Seeded sample of already-eligible Candidates, stratified by relationship class x channel x
    style pool. Allocation is proportional (`total` * cell share), lifted to `floor` for each
    non-empty cell and capped at the cell's size. A cell smaller than `floor` is pooled upward:
    its style pool becomes "*", then its channel, until the pooled group reaches `floor` or only
    the relationship class is left (never merged across classes, because H4 is tested per
    relationship stratum); a group still short is taken whole. Pooled cells are listed in `Sample.pooled`. Independent of input order."""
    members: dict[Cell, list[str]] = defaultdict(list)
    for c in candidates:
        members[_cell(c)].append(c.content_hash)
    destination = {cell: cell for cell in members}
    groups = {cell: list(ids) for cell, ids in members.items()}
    for level in (3, 2):  # never across relationship classes: H4 tests are per relationship stratum
        for key in sorted(k for k, ids in groups.items() if len(ids) < floor and sum(x != WILDCARD for x in k) == level):
            parent = key[: level - 1] + (WILDCARD,) * (3 - level + 1)
            groups.setdefault(parent, []).extend(groups.pop(key))
            for cell, dest in destination.items():
                if dest == key:
                    destination[cell] = parent
    n_all = sum(len(v) for v in groups.values())
    out = Sample()
    for key in sorted(groups):
        ids = sorted(groups[key])
        want = min(len(ids), max(floor, round(total * len(ids) / n_all))) if n_all else 0
        out.picked[key] = sorted(random.Random(_group_seed(seed, key)).sample(ids, want))
    for cell in sorted(members):
        if destination[cell] != cell:
            out.pooled.append({"from": list(cell), "to": list(destination[cell]), "n": len(members[cell])})
    return out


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
) -> Frozen:
    """Exclude, choose T from counts, sample post-T Records, and return manifest + sha256.
    Raises ValueError when no T qualifies."""
    pool = eligible(candidates, min_tokens=min_tokens)
    tr = choose_t(count_table(pool), floor=floor, min_months_after=min_months_after,
                  last_month_complete=last_month_complete)
    if tr.t is None:
        raise ValueError(f"no T qualifies: {tr.reason}")
    post = [c for c in pool if month_of(c) >= tr.t]
    s = sample(post, total=total, floor=floor, seed=seed)
    manifest = {
        "version": 1,
        "t": tr.t,
        "seed": seed,
        "floor": floor,
        "total": total,
        "min_tokens": min_tokens,
        "min_months_after": min_months_after,
        "last_month_complete": last_month_complete,
        "pooled": s.pooled,
        "items": [
            {
                "kind": KIND,
                "strata": {"relationship_class": k[0], "channel": k[1], "style_pool": k[2]},
                "record_ids": [i],
                "arm_seed": seed,
            }
            for k, ids in s.picked.items()
            for i in ids
        ],
    }
    return Frozen(manifest, manifest_hash(manifest))


# --- guard -----------------------------------------------------------------------------------------------

def _hex(i: str | bytes) -> str:
    return i.hex() if isinstance(i, (bytes, bytearray)) else i


class FrozenTestSet:
    """Guard for tuning, retrieval-for-training and export code: is this Record in the frozen
    test set? Ids are Record `content_hash` values, as hex or bytes."""

    def __init__(self, ids: Iterable[str | bytes], sha256: str | None = None):
        self.ids = frozenset(_hex(i) for i in ids)
        self.sha256 = sha256

    @classmethod
    def load(cls, path: str | Path) -> FrozenTestSet:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls((i for it in m["items"] for i in it["record_ids"]), manifest_hash(m))

    def contains(self, record_id: str | bytes) -> bool:
        return _hex(record_id) in self.ids

    __contains__ = contains

    def exclude(self, records: Iterable):
        """Records (anything with a `content_hash`) that are not in the test set."""
        return [r for r in records if r.content_hash not in self]


# --- CLI -------------------------------------------------------------------------------------------------

def load_candidates(path: str | Path) -> list[Candidate]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out.append(Candidate(
                r["content_hash"], datetime.fromisoformat(r["event_date"]), r.get("channel") or r["source_kind"],
                r["relationship_class"], r["style_pool"], bool(r["quotable"]), tuple(r.get("vault_kinds") or ()),
                r["text"]))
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
    ap.add_argument("--counts-only", action="store_true", help="print month x stratum counts and T; no text, no manifest")
    ap.add_argument("--seed", type=int, help="sampling and arm-assignment seed (required to write a manifest)")
    ap.add_argument("--floor", type=int, default=20)
    ap.add_argument("--total", type=int, default=800, help="target sample size before floors")
    ap.add_argument("--min-tokens", type=int, default=3)
    ap.add_argument("--min-months-after", type=int, default=3)
    ap.add_argument("--last-month-complete", action="store_true", help="the newest month in the data is a full month")
    args = ap.parse_args(argv)
    pool = eligible(load_candidates(args.records), min_tokens=args.min_tokens)
    table = count_table(pool)
    tr = choose_t(table, floor=args.floor, min_months_after=args.min_months_after,
                  last_month_complete=args.last_month_complete)
    if args.counts_only:
        print(format_counts(table, tr))
        return
    if args.out is None or args.seed is None:
        ap.error("--out and --seed are required unless --counts-only")
    frozen = build_manifest(pool, seed=args.seed, floor=args.floor, total=args.total, min_tokens=args.min_tokens,
                            min_months_after=args.min_months_after, last_month_complete=args.last_month_complete)
    args.out.write_bytes(canonical_bytes(frozen.manifest))
    print(f"T = {frozen.manifest['t']}  items = {len(frozen.manifest['items'])}  "
          f"pooled cells = {len(frozen.manifest['pooled'])}\nmanifest sha256 = {frozen.sha256}")


if __name__ == "__main__":
    main()
