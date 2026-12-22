"""The pre-T development set that chooses the live embedding model (spec #65 S9; preregistration §6 item 11, option (a),
Owner decision 2026-12-19).

The frozen test set never chooses anything: §3(4) lets tuning read only Records dated before T and no manifest ids.
So the 3 x 3 retrieval selection (`retrieval_select select`) runs on memory-QA items drawn here, from pre-T Records
only, and the frozen-set comparison is reported as descriptive (`retrieval_select describe-frozen`).

A dev item is the same thing as a frozen memory-QA item, drawn from the other side of T:

* the same exclusions: `testset.eligible` with the frozen manifest's own `min_tokens` (Vault, not quotable, short or
  reaction-only, duplicate);
* the same sampler: `testset.sample`, stratified by relationship class x channel x style pool, proportional, with the
  frozen manifest's own floor and the same upward pooling (`testset.pool_cells`);
* the same item: `testset.memory_qa_item` ({kind "memory_qa", item_id, query, as_of, strata, record_ids, context_ids}),
  one relevant Record per item, its exchange neighbours (`testset.exchange_context`) listed as the frozen items' are;
* the same As-of: `testset.answerable_as_of`, one microsecond after the newest Record of the answer's exchange, so a
  replay of the item can retrieve its answer (2026-12-20; the selection itself reads no As-of). Every Record of a dev
  item's exchange is before T, so the newest instant its As-of can see is before T too;
* the same question source: a question per anchor, drafted by Claude and approved, edited or rejected by the Owner with
  `eval.questions`, the tool the frozen memory-QA questions (`eval.frozen_qa`) use too (preregistration §3, "Memory QA"),
  given as JSON Lines {record_id, query}.

A Record is a dev anchor only if all of these hold, so no dev item and no Record it needs touches the frozen set or T:
its month is before T (`testset.month_of(c) < t`, the freeze builder's own test); `FrozenTestSet.blocks` is false for
it; no Record of its exchange unit (over every Record given) is blocked; and no Record of its exchange unit is dated at
or after T. `retrieval_select` re-checks every item against the frozen manifest and fails closed.

Size: `DEFAULT_SIZE` = 320 items, the §3 answerable memory-QA precision target (245 for +-5 pp at 80% accuracy, x1.3
for clustering by source exchange, 319), so the selection is as precise as a frozen-set selection would have been.
Recall@10 of a one-Record item is 0 or 1, so a paired difference between two cells has variance q - d^2 (q the share of
items on which they disagree, d the mean difference); at q between 0.10 and 0.20 the 95% paired half-width is
1.96 * sqrt(q / 320), 3.5 to 4.9 pp, about 4.0 to 5.6 pp with the 1.3 design effect. [Likely on the arithmetic;
Guessing on q, which no run has measured.] `testset.sample` lifts every group to the floor, so a run can hold a few more.

  python -m splinter.eval.devset anchors --records records.jsonl --manifest m.json --expect-sha256 <sha> --seed N \
      --out <private dir>/dev_anchors.jsonl
  python -m splinter.eval.devset build --records records.jsonl --manifest m.json --expect-sha256 <sha> --seed N \
      --queries <private dir>/dev_queries.jsonl --out <private dir>/dev_manifest.json

`anchors` lists the drawn Records (ids and strata, no text) for the questions to be written; `build` draws the same
anchors again (same seed, same Records) and writes the canonical dev manifest, which records the frozen manifest's
sha256, T, the seed and the sizes, and prints its own sha256, which goes into the freeze addendum. Every output goes
outside the public repo (`refuse_public_repo`), mode 600, and is never overwritten. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .frozen import FreezeError, VerifiedFreeze, is_sha256, load_verified
from .testset import (
    manifest_counts,
    write_counts,
    ANSWERABLE_AS_OF_RULE,
    MEMORY_QA_KIND,
    Candidate,
    Cell,
    Frozen,
    FrozenTestSet,
    canonical_bytes,
    eligible,
    exchange_context,
    load_candidates,
    manifest_hash,
    answerable_as_of,
    memory_qa_item,
    month_of,
    newest_visible,
    sample,
)

DEV_KIND = "dev_set"
DEV_VERSION = 2  # 2: As-of is one microsecond after the answer's exchange (`testset.answerable_as_of`), 2026-12-20
DEFAULT_SIZE = 320
PURPOSE = ("pre-T development set: chooses the live embedding model (preregistration §6 item 11, option (a), "
           "Owner decision 2026-12-19); never scored as a result")
EXCLUSIONS = ("ineligible_or_duplicate", "at_or_after_t", "blocked", "exchange_blocked", "exchange_at_or_after_t")
_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def frozen_t(manifest: Mapping) -> str:
    """T as the frozen manifest records it ("YYYY-MM"; T is the first day of that month)."""
    t = manifest.get("t")
    if not isinstance(t, str) or not _MONTH.match(t):
        raise FreezeError("the frozen manifest records no cutoff T (\"YYYY-MM\"): a dev set cannot be drawn before it")
    return t


def _month(value: datetime) -> str:
    return f"{value.year:04d}-{value.month:02d}"


@dataclass(frozen=True)
class DevPool:
    pool: list[Candidate]
    excluded: dict[str, int]
    context: dict[str, list[str]]


def dev_pool(candidates: Iterable[Candidate], frozen: FrozenTestSet, t: str, *, min_tokens: int) -> DevPool:
    """The Records a dev item may be drawn from, and how many were left out by each rule (`EXCLUSIONS`)."""
    candidates = list(candidates)
    context = exchange_context(candidates)  # over every Record given, eligible or not
    late = {c.content_hash for c in candidates if month_of(c) >= t}
    excluded = dict.fromkeys(EXCLUSIONS, 0)
    pool = eligible(candidates, min_tokens=min_tokens)
    excluded["ineligible_or_duplicate"] = len(candidates) - len(pool)
    out = []
    for c in pool:
        neighbours = context.get(c.content_hash, [])
        if month_of(c) >= t:
            excluded["at_or_after_t"] += 1
        elif frozen.blocks(c.content_hash):
            excluded["blocked"] += 1
        elif any(frozen.blocks(n) for n in neighbours):
            excluded["exchange_blocked"] += 1
        elif any(n in late for n in neighbours):
            excluded["exchange_at_or_after_t"] += 1
        else:
            out.append(c)
    return DevPool(out, excluded, context)


@dataclass(frozen=True)
class DevSample:
    t: str
    frozen_sha256: str
    seed: int
    size: int
    floor: int
    min_tokens: int
    picked: dict[Cell, list[str]]
    pooled: list[dict]
    excluded: dict[str, int]
    pool_size: int
    by_id: dict[str, Candidate]
    context: dict[str, list[str]]
    frozen_mix: dict[str, int]
    as_of: dict[str, str]  # record id -> the item's As-of (`testset.answerable_as_of`), ISO 8601

    def anchors(self) -> list[tuple[Cell, str]]:
        return [(key, rid) for key in sorted(self.picked) for rid in self.picked[key]]


def sample_anchors(candidates: Iterable[Candidate], freeze: VerifiedFreeze, *, seed: int, size: int = DEFAULT_SIZE) -> DevSample:
    """Seeded, stratified dev anchors: `testset.sample` over `dev_pool`, with the frozen manifest's floor and
    min_tokens, so the dev items come from the freeze builder's own exclusions, strata and pooling."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("the dev set needs an integer seed")
    if size < 1:
        raise ValueError("the dev set needs a positive size")
    m = freeze.manifest
    t = frozen_t(m)
    floor, min_tokens = int(m.get("floor", 20)), int(m.get("min_tokens", 3))
    candidates = list(candidates)
    dates = {c.content_hash: c.event_date for c in candidates}
    p = dev_pool(candidates, freeze.frozen, t, min_tokens=min_tokens)
    if not p.pool:
        raise ValueError("no Record qualifies for the dev set (before T, eligible, and clear of the frozen set)")
    s = sample(p.pool, total=size, floor=floor, seed=seed)
    frozen_mix = Counter(str((it.get("strata") or {}).get("relationship_class", "?")) for it in m["items"] if isinstance(it, dict) and not it.get("top_up"))
    as_of = {rid: answerable_as_of(dates[rid], [dates[n] for n in p.context.get(rid, []) if n in dates]).isoformat()
             for ids in s.picked.values() for rid in ids}
    return DevSample(t, freeze.sha256, seed, size, floor, min_tokens, s.picked, s.pooled, p.excluded, len(p.pool),
                     {c.content_hash: c for c in p.pool}, p.context, dict(sorted(frozen_mix.items())), as_of)


def _shares(counts: Mapping[str, int]) -> dict[str, float]:
    n = sum(counts.values())
    return {k: round(v / n, 4) for k, v in sorted(counts.items())} if n else {}


def strata_mix(dev_items: Sequence[Mapping], frozen_mix: Mapping[str, int]) -> dict:
    """Relationship-class counts of the dev items beside the frozen manifest's, and their total variation distance:
    a check that the two sets are drawn alike, reported, not enforced (the pre-T population can differ from the post-T one)."""
    dev = Counter(it["strata"]["relationship_class"] for it in dev_items)
    a, b = _shares(dev), _shares(frozen_mix)
    tvd = round(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)) / 2, 4)
    return {"relationship_class": {"dev": dict(sorted(dev.items())), "frozen": dict(frozen_mix)}, "tvd_relationship_class": tvd}


def build_dev_manifest(s: DevSample, queries: Mapping[str, str]) -> Frozen:
    """The dev manifest and its sha256. An anchor without a question is left out and counted (`no_query`), as an item
    the Owner could not verify is; a question for a Record that is not an anchor is ignored and counted."""
    items, no_query = [], 0
    for key, rid in s.anchors():
        q = queries.get(rid)
        if not isinstance(q, str) or not q.strip():
            no_query += 1
            continue
        items.append(memory_qa_item(key, rid, s.context.get(rid, []), item_id=f"dev:{len(items) + 1:04d}", query=q.strip(),
                                    as_of=s.as_of[rid]))
    if not items:
        raise ValueError("no dev anchor has a question: nothing to select on")
    anchor_ids = {rid for _, rid in s.anchors()}
    manifest = {
        "version": DEV_VERSION,
        "kind": DEV_KIND,
        "purpose": PURPOSE,
        "t": s.t,
        "as_of_rule": ANSWERABLE_AS_OF_RULE,
        "frozen_manifest_sha256": s.frozen_sha256,
        "seed": s.seed,
        "size": s.size,
        "floor": s.floor,
        "min_tokens": s.min_tokens,
        "pool": s.pool_size,
        "excluded": s.excluded,
        "pooled": s.pooled,
        "anchors": len(anchor_ids),
        "no_query": no_query,
        "queries_not_anchors": sum(1 for k in queries if k not in anchor_ids),
        "strata_mix": strata_mix(items, s.frozen_mix),
        "items": items,
    }
    return Frozen(manifest, manifest_hash(manifest))


# --- verification, for the run that selects on it -------------------------------------------------------------

@dataclass(frozen=True)
class VerifiedDev:
    manifest: dict
    sha256: str


def check_disjoint(manifest: Mapping, freeze: VerifiedFreeze) -> None:
    """Fail closed unless every dev item is a memory-QA item dated before T whose Records and neighbours the frozen
    set does not block. Errors name the item id only."""
    t = frozen_t(freeze.manifest)
    for n, it in enumerate(manifest["items"]):
        name = it.get("item_id", f"#{n}") if isinstance(it, dict) else f"#{n}"
        ok = (isinstance(it, dict) and it.get("kind") == MEMORY_QA_KIND and isinstance(it.get("query"), str) and it["query"].strip()
              and isinstance(it.get("record_ids"), list) and it["record_ids"] and isinstance(it.get("context_ids", []), list)
              and all(isinstance(x, str) for x in it["record_ids"] + list(it.get("context_ids", []))))
        if not ok:
            raise FreezeError(f"dev item {name}: not a memory-QA item with a query, record_ids and context_ids")
        if any(freeze.frozen.blocks(x) for x in it["record_ids"] + list(it.get("context_ids", []))):
            raise FreezeError(f"dev item {name}: a relevant Record or its exchange neighbour is blocked by the frozen manifest: refusing to run")
        try:
            as_of = datetime.fromisoformat(it["as_of"])
        except (KeyError, TypeError, ValueError):
            raise FreezeError(f"dev item {name}: no ISO 8601 as_of") from None
        if _month(newest_visible(as_of)) >= t:  # what the item can see As-of is all before T
            raise FreezeError(f"dev item {name}: dated at or after T ({t}): refusing to run")


def load_verified_dev(path: str | Path | None, expected_sha256: str | None, freeze: VerifiedFreeze) -> VerifiedDev:
    """The dev manifest at `path`, checked against `expected_sha256` (the value `build` printed), against the verified
    frozen manifest it was drawn beside (same sha256, same T), and item by item (`check_disjoint`)."""
    if path is None:
        raise FreezeError("no dev manifest given: the embedding model is chosen on the pre-T development set only")
    if not is_sha256(expected_sha256):
        raise FreezeError("the dev manifest sha256 (64 lower-case hex characters, printed by `devset build`) is required")
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FreezeError(f"the dev manifest cannot be read ({type(e).__name__})") from None
    if not isinstance(manifest, dict) or manifest.get("kind") != DEV_KIND or not isinstance(manifest.get("items"), list) or not manifest["items"]:
        raise FreezeError("not a dev manifest with items")
    got = manifest_hash(manifest)
    if got != expected_sha256:
        raise FreezeError(f"the dev manifest hashes to {got[:12]}..., not the given {expected_sha256[:12]}...: refusing to run")
    if manifest.get("frozen_manifest_sha256") != freeze.sha256:
        raise FreezeError("the dev manifest was drawn beside another frozen manifest: refusing to run")
    if manifest.get("t") != frozen_t(freeze.manifest):
        raise FreezeError("the dev manifest's T differs from the frozen manifest's: refusing to run")
    check_disjoint(manifest, freeze)
    return VerifiedDev(manifest, got)


# --- files and CLI -------------------------------------------------------------------------------------------

def load_queries(path: Path) -> dict[str, str]:
    """JSON Lines {record_id, query}; names the line number only on error, never its content."""
    out: dict[str, str] = {}
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            r = json.loads(raw)
        except ValueError:
            raise ValueError(f"queries line {no}: not JSON") from None
        if not (isinstance(r, dict) and isinstance(r.get("record_id"), str) and isinstance(r.get("query"), str)):
            raise ValueError(f"queries line {no}: need record_id and query")
        if r["record_id"] in out:
            raise ValueError(f"queries line {no}: a second question for the same Record")
        out[r["record_id"]] = r["query"]
    return out


def _write_new(path: Path, data: bytes) -> None:
    from .questions import write_private  # outside the public repo, mode 600, never overwrites

    write_private(path, data)


def write_anchors(s: DevSample, path: Path) -> None:
    lines = [json.dumps({"record_id": rid, "relationship_class": k[0], "channel": k[1], "style_pool": k[2]}, sort_keys=True)
             for k, rid in s.anchors()]
    _write_new(path, ("\n".join(lines) + "\n").encode("utf-8"))


def write_manifest(dev: Frozen, path: Path) -> None:
    _write_new(path, canonical_bytes(dev.manifest))


def main(argv: Sequence[str] | None = None) -> int:
    from ..feedback.export import PublicRepoError

    ap = argparse.ArgumentParser(prog="splinter.eval.devset", description="Draw the pre-T development set for S9's embedding-model selection.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--records", type=Path, required=True, help="JSON Lines of Records, the freeze builder's input (private)")
    common.add_argument("--manifest", type=Path, required=True, help="the frozen test-set manifest (private)")
    common.add_argument("--expect-sha256", required=True, help="the frozen manifest sha256 published in the freeze addendum")
    common.add_argument("--seed", type=int, required=True)
    common.add_argument("--size", type=int, default=DEFAULT_SIZE, help=f"target items before floors (default {DEFAULT_SIZE})")
    common.add_argument("--out", type=Path, required=True, help="output file, outside the public repo; never overwritten")
    sub.add_parser("anchors", parents=[common], help="list the drawn anchor Records (ids and strata) for their questions")
    b = sub.add_parser("build", parents=[common], help="write the dev manifest and print its sha256")
    b.add_argument("--queries", type=Path, required=True, help="JSON Lines {record_id, query}, one Owner-verified question per anchor")
    b.add_argument("--counts-out", type=Path, help="also write the manifest's aggregate counts (no ids) as JSON")
    args = ap.parse_args(argv)
    try:
        from ..feedback.export import refuse_public_repo

        refuse_public_repo(args.out.parent)
        freeze = load_verified(args.manifest, args.expect_sha256)
        s = sample_anchors(load_candidates(args.records), freeze, seed=args.seed, size=args.size)
        if args.cmd == "anchors":
            write_anchors(s, args.out)
            print(json.dumps({"anchors": len(s.anchors()), "pool": s.pool_size, "excluded": s.excluded, "t": s.t,
                              "frozen_manifest_sha256": s.frozen_sha256, "seed": s.seed, "out": str(args.out)}, sort_keys=True))
            return 0
        dev = build_dev_manifest(s, load_queries(args.queries))
        write_manifest(dev, args.out)
        if args.counts_out is not None:
            write_counts(args.counts_out, manifest_counts(dev.manifest, dev.sha256))
    except (FreezeError, PublicRepoError, FileExistsError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    m = dev.manifest
    print(json.dumps({"items": len(m["items"]), "no_query": m["no_query"], "t": m["t"], "seed": m["seed"],
                      "frozen_manifest_sha256": m["frozen_manifest_sha256"], "dev_manifest_sha256": dev.sha256,
                      "out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
