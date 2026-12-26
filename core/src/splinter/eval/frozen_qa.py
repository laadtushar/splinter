"""Frozen memory-QA items: anchors drawn from the frozen manifest's own test items, and their manifest (preregistration
§3 "Memory QA", §7 step 3).

The freeze builder (`testset.build_manifest`) writes style items only. §3 plans memory-QA items "generated from post-T
Records, Owner verifies", drawn by the same stratified sampler. This module draws them from the frozen manifest's own
test items, so the frozen manifest's bytes and sha256 do not change, and every memory-QA item is already a Record the
frozen set blocks from tuning, retrieval for training, style pools and exports. Since Amendment 1f the test items are
the Owner's own Records (replies with a prompt, and own writing), so frozen memory-QA anchors are too; the dev set's
anchors (`devset`) are any quotable pre-T Record. This module adds no authorship rule of its own:

* the pool: every single-Record test item of the frozen manifest that is not already a memory-QA item, read back from
  the freeze builder's own Records file (a test item missing from it refuses the run: it is not the freeze input);
* the exclusions: `testset.eligible` with the manifest's own `min_tokens` (the test items passed it already; it is
  re-applied so the rule is visibly the dev set's) and a check that each is dated at or after T;
* one item per source exchange, picked by the seed (Amendment 2k): two questions about one exchange are not independent,
  and H3a's test treats them as if they were;
* the sampler: `testset.sample` (relationship class x channel x style pool, proportional, the manifest's own floor,
  the same upward pooling), with its own seed;
* the item: `testset.memory_qa_item`, the format `retrieval_select` and `replay` read and the dev set uses; its
  exchange neighbours are the manifest item's own `context_ids`;
* the As-of: `testset.answerable_as_of`, one microsecond after the newest Record of the answer's exchange (the anchor
  and its `context_ids`), so the replay (`replay run --qa-manifest`, on the evaluation index) can retrieve the answer.
  A neighbour missing from the Records file refuses the draw, as a missing test item does.

So `retrieval_select describe-frozen --items` and `replay items` accept every item (each names only test items of the
manifest). Anchors are written in the shape `devset anchors` writes, so one question tool (`eval.questions`) serves
both sets.

  python -m splinter.eval.frozen_qa anchors --records records.jsonl --manifest m.json --expect-sha256 <sha> --seed N \
      --out <private dir>/frozen_anchors.jsonl
  python -m splinter.eval.frozen_qa build --records records.jsonl --manifest m.json --expect-sha256 <sha> --seed N \
      --queries <private dir>/frozen_queries.jsonl --out <private dir>/frozen_qa_manifest.json
  (`--sample counterpart` on `anchors` and `build` draws the second, separate sample: `counterpart_qa`.)
  python -m splinter.eval.frozen_qa items --manifest m.json --expect-sha256 <sha> \
      --qa-manifest <private dir>/frozen_qa_manifest.json --expect-qa-sha256 <sha> --out <private dir>/frozen_qa_items.jsonl

`build` prints the memory-QA manifest's sha256, which goes into the freeze addendum beside the frozen manifest's and the
dev manifest's. `items` writes the `{item_id, query, relevant}` lines `retrieval_select describe-frozen --items` reads;
`replay items --qa-manifest` writes the replay items of the same verified manifest.
Outputs go outside the public repo (`refuse_public_repo`), mode 600, never overwritten. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..private_files import PublicRepoError, refuse_public_repo, write_private
from . import counterpart_qa
from .devset import frozen_t, load_queries, load_said_before, strata_mix, write_anchors
from .frozen import FreezeError, VerifiedFreeze, is_sha256, load_verified
from .testset import (
    manifest_counts,
    write_counts,
    ANSWERABLE_AS_OF_RULE,
    MEMORY_QA_KIND,
    Candidate,
    Cell,
    Frozen,
    canonical_bytes,
    eligible,
    load_candidates,
    answerable_as_of,
    manifest_hash,
    memory_qa_item,
    month_of,
    one_per_exchange,
    sample,
)

FROZEN_QA_KIND = "frozen_memory_qa"
FROZEN_QA_VERSION = 3  # 2: As-of is one microsecond after the answer's exchange (`testset.answerable_as_of`), 2026-12-20; 3: one item per exchange
DEFAULT_SIZE = 320  # §3/§4: 245 for +-5 pp at 80% accuracy, x1.3 for clustering by source exchange = 319, as the dev set
PURPOSE = ("frozen memory-QA items: answerable questions on the frozen manifest's own test items (preregistration §3, "
           "Memory QA); scored, never used to choose anything")
EXCLUSIONS = ("ineligible_or_duplicate", "before_t", "same_exchange")


@dataclass(frozen=True)
class FrozenQASample:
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
    test_items: int
    by_id: dict[str, Candidate]
    context: dict[str, list[str]]
    frozen_mix: dict[str, int]
    as_of: dict[str, str]  # record id -> the item's As-of (`testset.answerable_as_of`), ISO 8601
    sample: str | None = None  # "counterpart": the second sample (`counterpart_qa`), None: the registered one

    def anchors(self) -> list[tuple[Cell, str]]:
        return [(key, rid) for key in sorted(self.picked) for rid in self.picked[key]]


def manifest_test_records(manifest: Mapping) -> dict[str, list[str]]:
    """{record id: its context_ids} for every single-Record test item that is not already a memory-QA item."""
    out: dict[str, list[str]] = {}
    for it in manifest["items"]:
        if not isinstance(it, dict) or it.get("kind") == MEMORY_QA_KIND or it.get("top_up"):  # the stratified sample only
            continue
        ids = it.get("record_ids")
        if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], str):
            out[ids[0]] = [x for x in it.get("context_ids", []) if isinstance(x, str)]
    return out


def sample_anchors(candidates: Iterable[Candidate], freeze: VerifiedFreeze, *, seed: int, size: int | None = None,
                   sample_label: str | None = None) -> FrozenQASample:
    """Seeded, stratified memory-QA anchors among the frozen manifest's own test items. With `sample_label`
    "counterpart", among the Counterpart Records of their exchanges instead (`counterpart_qa`)."""
    if size is None:
        size = counterpart_qa.DEFAULT_SIZE if sample_label else DEFAULT_SIZE
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("the memory-QA draw needs an integer seed")
    if size < 1:
        raise ValueError("the memory-QA draw needs a positive size")
    m = freeze.manifest
    t = frozen_t(m)
    floor, min_tokens = int(m.get("floor", 20)), int(m.get("min_tokens", 3))
    tests = manifest_test_records(m)
    if not tests:
        raise ValueError("the frozen manifest has no single-Record test item to draw memory-QA anchors from")
    if sample_label is not None:
        return counterpart_qa.anchors(candidates, freeze, tests, t=t, seed=seed, size=size, floor=floor, min_tokens=min_tokens)
    candidates = list(candidates)
    dates = {c.content_hash: c.event_date for c in candidates}
    found = [c for c in candidates if c.content_hash in tests]
    missing = len(tests) - len({c.content_hash for c in found})
    if missing:
        raise FreezeError(f"{missing} test item(s) of the frozen manifest are not in the Records file: "
                          "give the freeze builder's own input")
    excluded = dict.fromkeys(EXCLUSIONS, 0)
    pool = eligible(found, min_tokens=min_tokens)
    excluded["ineligible_or_duplicate"] = len(found) - len(pool)
    kept = []
    for c in pool:
        if month_of(c) < t:
            excluded["before_t"] += 1
        else:
            kept.append(c)
    if not kept:
        raise ValueError("no frozen test item qualifies for a memory-QA anchor")
    # one item per source exchange (Amendment 2k): H3a's McNemar treats items as independent, and two questions about one exchange are not
    recent, kept = kept, one_per_exchange(kept, {rid: min([rid, *ctx]) for rid, ctx in tests.items()}, seed=seed)
    excluded["same_exchange"] = len(recent) - len(kept)
    s = sample(kept, total=size, floor=floor, seed=seed)
    frozen_mix: dict[str, int] = {}
    for c in kept:
        frozen_mix[c.relationship_class] = frozen_mix.get(c.relationship_class, 0) + 1
    missing_neighbours = {n for ids in s.picked.values() for rid in ids for n in tests[rid] if n not in dates}
    if missing_neighbours:
        raise FreezeError(f"{len(missing_neighbours)} exchange neighbour(s) of the drawn test items are not in the Records file: "
                          "give the freeze builder's own input")
    as_of = {rid: answerable_as_of(dates[rid], [dates[n] for n in tests[rid]]).isoformat() for ids in s.picked.values() for rid in ids}
    return FrozenQASample(t, freeze.sha256, seed, size, floor, min_tokens, s.picked, s.pooled, excluded, len(kept),
                          len(tests), {c.content_hash: c for c in kept}, tests, dict(sorted(frozen_mix.items())), as_of)


def build_frozen_qa_manifest(s: FrozenQASample, queries: Mapping[str, str], said_before: frozenset[str] = frozenset()) -> Frozen:
    """The frozen memory-QA manifest and its sha256. An anchor without an Owner-approved question is left out and
    counted (`no_query`); a question for a Record that is not an anchor is ignored and counted. `said_before`: the Records whose
    question the Owner marked as answered earlier too; their items say so, and `must_abstain` never asks them before the answer."""
    items, no_query = [], 0
    for key, rid in s.anchors():
        q = queries.get(rid)
        if not isinstance(q, str) or not q.strip():
            no_query += 1
            continue
        items.append(memory_qa_item(key, rid, s.context.get(rid, []), item_id=f"{counterpart_qa.ANSWERABLE_PREFIX if s.sample else 'mqa'}:{len(items) + 1:04d}", query=q.strip(),
                                    as_of=s.as_of[rid]) | ({"said_before": True} if rid in said_before else {}))
    if not items:
        raise ValueError("no memory-QA anchor has a question")
    anchor_ids = {rid for _, rid in s.anchors()}
    manifest = {
        "version": FROZEN_QA_VERSION,
        "kind": FROZEN_QA_KIND,
        "purpose": PURPOSE,
        "t": s.t,
        "as_of_rule": ANSWERABLE_AS_OF_RULE,
        "frozen_manifest_sha256": s.frozen_sha256,
        "seed": s.seed,
        "size": s.size,
        "floor": s.floor,
        "min_tokens": s.min_tokens,
        "test_items": s.test_items,
        "pool": s.pool_size,
        "excluded": s.excluded,
        "pooled": s.pooled,
        "anchors": len(anchor_ids),
        "no_query": no_query,
        "queries_not_anchors": sum(1 for k in queries if k not in anchor_ids),
        "strata_mix": strata_mix(items, s.frozen_mix),
        "items": items,
    }
    if s.sample:  # only the second sample carries the field: the registered manifest's bytes are unchanged
        manifest["sample"] = s.sample
    return Frozen(manifest, manifest_hash(manifest))


# --- verification --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class VerifiedFrozenQA:
    manifest: dict
    sha256: str


def load_verified_frozen_qa(path: str | Path | None, expected_sha256: str | None, freeze: VerifiedFreeze) -> VerifiedFrozenQA:
    """The memory-QA manifest at `path`, checked against the sha256 `build` printed, against the verified frozen manifest
    it was drawn from (same sha256 and T), and item by item: each a memory-QA item whose Records are test items of the
    frozen manifest, dated at or after T. Errors name the item id only."""
    if path is None:
        raise FreezeError("no frozen memory-QA manifest given")
    if not is_sha256(expected_sha256):
        raise FreezeError("the memory-QA manifest sha256 (64 lower-case hex characters, printed by `frozen_qa build`) is required")
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FreezeError(f"the memory-QA manifest cannot be read ({type(e).__name__})") from None
    if not isinstance(manifest, dict) or manifest.get("kind") != FROZEN_QA_KIND or not isinstance(manifest.get("items"), list) \
            or not manifest["items"]:
        raise FreezeError("not a frozen memory-QA manifest with items")
    got = manifest_hash(manifest)
    if got != expected_sha256:
        raise FreezeError(f"the memory-QA manifest hashes to {got[:12]}..., not the given {expected_sha256[:12]}...: refusing to run")
    if manifest.get("frozen_manifest_sha256") != freeze.sha256:
        raise FreezeError("the memory-QA manifest was drawn from another frozen manifest: refusing to run")
    t = frozen_t(freeze.manifest)
    if manifest.get("t") != t:
        raise FreezeError("the memory-QA manifest's T differs from the frozen manifest's: refusing to run")
    if manifest.get("as_of_rule") != ANSWERABLE_AS_OF_RULE:
        raise FreezeError("the memory-QA manifest predates the answerable As-of rule (its items' As-of hides their answers): "
                          "rebuild it with `frozen_qa build`")
    label = manifest.get("sample")
    if label not in (None, counterpart_qa.SAMPLE):
        raise FreezeError("the memory-QA manifest names an unknown sample: refusing to run")
    for n, it in enumerate(manifest["items"]):
        name = it.get("item_id", f"#{n}") if isinstance(it, dict) else f"#{n}"
        ok = (isinstance(it, dict) and it.get("kind") == MEMORY_QA_KIND and isinstance(it.get("query"), str) and it["query"].strip()
              and isinstance(it.get("record_ids"), list) and it["record_ids"] and all(isinstance(x, str) for x in it["record_ids"]))
        if not ok:
            raise FreezeError(f"memory-QA item {name}: not a memory-QA item with a query and record_ids")
        if counterpart_qa.sample_of(it.get("item_id")) != label:
            raise FreezeError(f"memory-QA item {name}: not an item id of this manifest's sample")
        if not all(counterpart_qa.guarded(freeze.frozen, x, label) for x in it["record_ids"]):
            raise FreezeError(f"memory-QA item {name}: names a Record that is not a test item of the frozen manifest"
                              if label is None else f"memory-QA item {name}: names a Record that is not an exchange neighbour of a test item")
        try:
            as_of = datetime.fromisoformat(it["as_of"])
        except (KeyError, TypeError, ValueError):
            raise FreezeError(f"memory-QA item {name}: no ISO 8601 as_of") from None
        if f"{as_of.year:04d}-{as_of.month:02d}" < t:
            raise FreezeError(f"memory-QA item {name}: dated before T ({t}): refusing to run")
    return VerifiedFrozenQA(manifest, got)


def retrieval_items(manifest: Mapping) -> list[dict]:
    """`retrieval_select describe-frozen --items` lines: {item_id, query, relevant}."""
    return [{"item_id": it["item_id"], "query": it["query"], "relevant": list(it["record_ids"])} for it in manifest["items"]]


# --- CLI -----------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.frozen_qa", description="Draw frozen memory-QA anchors and build their manifest.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--manifest", type=Path, required=True, help="the frozen test-set manifest (private)")
    base.add_argument("--expect-sha256", required=True, help="the frozen manifest sha256 published in the freeze addendum")
    base.add_argument("--out", type=Path, required=True, help="output file, outside the public repo; never overwritten")
    draw = argparse.ArgumentParser(add_help=False, parents=[base])
    draw.add_argument("--records", type=Path, required=True, help="JSON Lines of Records, the freeze builder's input (private)")
    draw.add_argument("--seed", type=int, required=True)
    draw.add_argument("--size", type=int, help=f"target items before floors (default {DEFAULT_SIZE}; "
                                                f"{counterpart_qa.DEFAULT_SIZE} with --sample counterpart)")
    draw.add_argument("--sample", choices=(counterpart_qa.SAMPLE,), help="the second sample, on Counterpart Records (Amendment 2c)")
    sub.add_parser("anchors", parents=[draw], help="list the drawn anchor Records (ids and strata) for their questions")
    b = sub.add_parser("build", parents=[draw], help="write the memory-QA manifest and print its sha256")
    b.add_argument("--queries", type=Path, required=True, help="JSON Lines {record_id, query}, from `questions apply`")
    b.add_argument("--counts-out", type=Path, help="also write the manifest's aggregate counts (no ids) as JSON")
    i = sub.add_parser("items", parents=[base], help="write retrieval_select --items lines from a verified memory-QA manifest")
    i.add_argument("--qa-manifest", type=Path, required=True)
    i.add_argument("--expect-qa-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        for path in (args.out, getattr(args, "counts_out", None)):
            if path is not None:
                refuse_public_repo(path.parent)
        freeze = load_verified(args.manifest, args.expect_sha256)
        if args.cmd == "items":
            qa = load_verified_frozen_qa(args.qa_manifest, args.expect_qa_sha256, freeze)
            if qa.manifest.get("sample"):
                raise ValueError("the counterpart sample is never used for retrieval selection: no items file for it")
            rows = retrieval_items(qa.manifest)
            write_private(args.out, "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
            print(json.dumps({"items": len(rows), "qa_manifest_sha256": qa.sha256, "out": str(args.out)}, sort_keys=True))
            return 0
        s = sample_anchors(load_candidates(args.records), freeze, seed=args.seed, size=args.size, sample_label=args.sample)
        if args.cmd == "anchors":
            if s.sample:  # the lines name the sample, so `questions` sends none of them to a model
                write_private(args.out, "".join(json.dumps({"record_id": rid, "relationship_class": k[0], "channel": k[1], "style_pool": k[2],
                                                            "sample": s.sample}, sort_keys=True) + "\n" for k, rid in s.anchors()).encode("utf-8"))
            else:
                write_anchors(s, args.out)
            print(json.dumps({"anchors": len(s.anchors()), "pool": s.pool_size, "test_items": s.test_items, "excluded": s.excluded,
                              "t": s.t, "frozen_manifest_sha256": s.frozen_sha256, "seed": s.seed, "out": str(args.out)}, sort_keys=True))
            return 0
        qa = build_frozen_qa_manifest(s, load_queries(args.queries), load_said_before(args.queries))
        write_private(args.out, canonical_bytes(qa.manifest))
        if args.counts_out is not None:
            write_counts(args.counts_out, manifest_counts(qa.manifest, qa.sha256))
    except (FreezeError, PublicRepoError, FileExistsError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    m = qa.manifest
    print(json.dumps({"items": len(m["items"]), "no_query": m["no_query"], "t": m["t"], "seed": m["seed"],
                      "frozen_manifest_sha256": m["frozen_manifest_sha256"], "frozen_qa_manifest_sha256": qa.sha256,
                      "out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
