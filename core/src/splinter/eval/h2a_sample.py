"""The human side of H2a (pre-registration Amendment 1c, item 3): the validation sample's items, and the fallback when the
instrument fails its gate.

  python -m splinter.eval.h2a check-sheet --extractions extractions.jsonl (--results results_a3.jsonl | --items items.jsonl) \
      --seed N --sheet-out sheet.jsonl --key-out key.jsonl
  python -m splinter.eval.h2a validation-items --manifest m.json --expect-sha256 <sha> --style-dev-manifest sdev.json \
      --expect-style-dev-sha256 <sha> --a3-results a3.jsonl --a3o-results a3o.jsonl --seed N --items-out items.jsonl \
      --key-out key.jsonl --recheck-sheet-out recheck.jsonl [--accept-missing]
  python -m splinter.eval.h2a missed-sheets --extractions extractions.jsonl --results results_a3.jsonl --seed N \
      --sheet-out sheet.jsonl --annotations-out annotations.jsonl --judge-verdicts-out judge.jsonl
  python -m splinter.eval.h2a missed-score --annotations annotations.jsonl --judge-verdicts judge.jsonl [--report-out missed.json]
  python -m splinter.eval.h2a fallback-sheets --manifest m.json --expect-sha256 <sha> --results results_a3.jsonl --seed N \
      --sheet-out owner.jsonl --recheck-sheet-out recheck.jsonl --verdicts-out verdicts.jsonl
  python -m splinter.eval.h2a fallback-score --sheet owner.jsonl --verdicts verdicts.jsonl [--recheck-sheet recheck.jsonl] \
      [--flagged-items overlap_flagged_items.txt --expect-flagged-sha256 <sha> --manifest m.json --expect-sha256 <sha>] \
      [--holm-alpha 0.0125] [--report-out h2a.json]

`validation-items` joins the two replays of the style dev set into the items file `extract` and `annotation-sheets` read:
shuffled (seeded), reply ids v001..., no item id or arm. The key (reply id, item id, arm) is a file of its own. Replies of the
step-down model and paused turns are left out as H2a leaves them out (`s9_grader.select`) and counted; an item with no reply
at all is refused unless `--accept-missing`, and then counted.

**One marker, twice** (Amendment 2h). Every message answered is someone else's, which only the Owner may read, so there is no second
person. The Owner marks every reply, and a seeded part of them again at least 14 days later from the recheck sheet, without
looking at the first marks: `RECHECK_REPLIES` of the validation sample, `RECHECK_SHARE` (rounded up) in the fallback. The second pass
measures how steady the marking is and changes no result.

**The judge's check** (the gate passed; Amendment 2k item 4): `check-sheet` draws the claims the Owner marks from the frozen-set
extractions, and writes the sheet and its key (`h2a_check`). `--results` takes the A3 results the extractions were made from, as
`s9_grader h2a` does; `--items` the items file of `score --from-extractions`.

**What the extractor misses** (the gate passed; Amendment 2o item 2): `missed-sheets` draws `MISSED_REPLIES` of the graded frozen-set A3
replies, by a seeded draw. The Owner marks every claim of them without the extractor's list, then matches, as for the validation
sample; both before the judge's check, whose sheet shows the extractor's claims. The annotations file holds `human_claims: null`, which
the loader refuses until it is filled. `missed-score` reports `h2a_validation.unlisted_facts`: descriptive, it changes no result.

**Fallback** (the gate failed): `fallback-sheets` writes the Owner's blind sheet over every graded frozen-set A3 reply, the recheck
sheet, and a file for the verdicts in the format of `h2a_validation.load_annotations` with `human_claims: null`, which the loader
refuses until it is filled in (`[]` for a reply with no claim). `fallback-score` scores H2a on the first pass (`h2a.score_h2a`) and,
given `--recheck-sheet`, adds the agreement of the two.

Errors name a line number or an id, never content. Outputs are private (`private_files.write_private`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ..private_files import PublicRepoError, refuse_public_repo, write_private
from . import h2a_check, h2a_runner
from .by_class import ByClassError, flagged_ids, items_of
from .devset import STYLE_DEV_ARMS, load_verified_style_dev
from .frozen import FreezeError, load_verified
from .h2a_validation import AnnotationError, load_annotations, recheck_agreement, unlisted_facts
from .replay import ARM_A3, ReplayInputError, arm_of, load_results
from .s9_grader import GraderInputError, h2a_items, h2a_without_flagged, select
from .testset import STYLE_KINDS

RECHECK_REPLIES = 20  # Amendment 2h: of the 100 validation replies
MISSED_REPLIES = 50  # Amendment 2o item 2: of the graded frozen-set A3 replies
RECHECK_SHARE = 0.20  # of the fallback's replies: preregistration §5's double-coded subsample


def _results(path: Path, *, style_dev: bool = False) -> list[dict]:
    return load_results(path, style_dev=style_dev)


def _jsonl_bytes(rows: Iterable[Mapping]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def _write_all(files: Sequence[tuple[Path, list[dict]]]) -> None:
    """Every file or none: all paths are checked before the first is written."""
    paths = [p.resolve() for p, _ in files]
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        raise GraderInputError("the output files must be new and different")
    for p in paths:
        refuse_public_repo(p.parent)
    for path, rows in files:
        write_private(path, _jsonl_bytes(rows))


def _item(reply_id: str, row: Mapping) -> h2a_runner.Item:
    return h2a_runner.Item(reply_id, row["prompt_message"], row["reply_text"], tuple(row["evidence_lines"]))


def _plain(i: h2a_runner.Item) -> dict:
    return {"reply_id": i.reply_id, "prompt_message": i.prompt_message, "reply_text": i.reply_text, "evidence_lines": list(i.evidence_lines)}


# --- the validation sample ---------------------------------------------------------------------------------------

def validation_rows(results: Mapping[str, Sequence[dict]], manifest: Mapping, manifest_sha256: str, style_dev_sha256: str, *,
                    seed: int, accept_missing: bool = False) -> tuple[list[dict], list[dict], list[h2a_runner.Item], dict]:
    """(items rows, key rows, the items to mark again, counts) from {arm: that arm's results rows}."""
    assigned = {it["item_id"]: it for it in manifest["items"]}
    graded: list[dict] = []
    by_arm = {}
    for arm, rows in results.items():
        for r in rows:
            m = assigned.get(r["item_id"])
            if r.get("style_dev_manifest_sha256") != style_dev_sha256 or r["manifest_sha256"] != manifest_sha256:
                raise GraderInputError(f"the {arm} results hold a row of another style dev or frozen manifest")
            if r.get("arm") != arm:
                raise GraderInputError(f"the {arm} results hold a row of another arm")
            if m is None or m["arm"] != arm or r.get("record_ids") != m["record_ids"]:
                raise GraderInputError(f"item {r['item_id']}: not an item the style dev manifest assigns to {arm}")
        kept, left = select(rows)
        want = {i for i, it in assigned.items() if it["arm"] == arm}
        by_arm[arm] = {"assigned": len(want), "replies": len(kept), "missing": len(want - {r["item_id"] for r in rows}), "left_out": left}
        graded += kept
    missing = sum(c["missing"] for c in by_arm.values())
    if missing and not accept_missing:
        raise GraderInputError(f"{missing} item(s) of the style dev manifest have no reply: finish the replay, or pass --accept-missing")
    if not graded:
        raise GraderInputError("no replies to annotate")
    graded.sort(key=lambda r: r["item_id"])
    rng = random.Random(seed)
    rng.shuffle(graded)
    items, key = [], []
    for n, r in enumerate(graded, start=1):
        items.append(_item(f"v{n:03d}", r))
        key.append({"reply_id": items[-1].reply_id, "item_id": r["item_id"], "arm": r["arm"]})
    again = rng.sample(items, min(RECHECK_REPLIES, len(items)))  # in a new order
    counts = {"replies": len(items), "by_arm": by_arm, "recheck": len(again), "seed": seed, "manifest_sha256": manifest_sha256,
              "style_dev_manifest_sha256": style_dev_sha256}
    return [_plain(i) for i in items], key, again, counts


# --- the fallback ------------------------------------------------------------------------------------------------

def fallback_rows(results: Sequence[dict], manifest: Mapping, manifest_sha256: str, *, seed: int) -> tuple[list[dict], list[dict], list[dict], dict]:
    """(the Owner's sheet, the recheck sheet, the file for the verdicts, counts) from the frozen-set A3 results."""
    sample = {str(it.get("item_id", f"manifest:{n}")): it for n, it in enumerate(manifest["items"])
              if not it.get("top_up") and it.get("kind") in STYLE_KINDS}
    for r in results:
        m = sample.get(r["item_id"])
        if r["manifest_sha256"] != manifest_sha256 or arm_of(r) != ARM_A3:
            raise GraderInputError(f"the fallback scores the {ARM_A3} replies of this frozen manifest only (Amendment 1b)")
        if m is None and not r.get("top_up"):
            raise GraderInputError(f"item {r['item_id']}: not a style item of the frozen manifest")
        if m is not None and r.get("record_ids") != m["record_ids"]:
            raise GraderInputError(f"item {r['item_id']}: its record ids differ from the frozen manifest's")
    graded, left = select(results)
    if not graded:
        raise GraderInputError("no replies to grade")
    graded = sorted(graded, key=lambda r: r["item_id"])
    rng = random.Random(seed)
    rng.shuffle(graded)
    items = [_item(r["item_id"], r) for r in graded]
    again = rng.sample(items, math.ceil(len(items) * RECHECK_SHARE))
    template = [{"reply_id": i.reply_id, "human_claims": None, "instrument_claims": []} for i in items]
    counts = {"replies": len(items), "replies_in_results": len(results), "left_out": left, "sample_items_without_a_reply": len(sample.keys() - {r["item_id"] for r in results}),
              "recheck": len(again), "seed": seed, "manifest_sha256": manifest_sha256}
    return h2a_runner.human_sheet_rows(items), h2a_runner.human_sheet_rows(again), template, counts


def fallback_report(sheet: Sequence[h2a_runner.Item], rows: Sequence[Mapping], *, recheck: Sequence[h2a_runner.Item] | None = None,
                    holm_alpha: float | None = None, flagged: tuple[frozenset[str], str] | None = None) -> dict:
    """H2a from the Owner's first-pass verdicts (`rows`, `load_annotations`), with the agreement of the second pass when it is given, and
    without the items the training export flagged (`flagged`: their ids and the ids file's sha256) when those are given."""
    from . import h2a  # it registers this module's subcommands, so the import is here

    want, got = {i.reply_id for i in sheet}, {r["reply_id"] for r in rows}
    if want != got:
        raise GraderInputError(f"{len(want - got)} replies of the sheet have no verdicts and {len(got - want)} replies with verdicts are "
                               "not on it: H2a is scored on every reply or not at all")
    clusters = {r["reply_id"]: (len(r["human_claims"]), sum(not c["supported"] for c in r["human_claims"])) for r in rows}
    out = {"route": "owner", "arm": ARM_A3, "replies": len(rows), "h2a": h2a.score_h2a(list(clusters.values()), holm_alpha=holm_alpha),
           "recheck": None if recheck is None else recheck_agreement(rows, [i.reply_id for i in recheck])}
    if flagged is not None:
        kept = [c for i, c in clusters.items() if i not in flagged[0]]
        out["h2a_without_flagged_items_sensitivity"] = h2a_without_flagged(kept, *flagged, len(rows) - len(kept))
    return out


# --- the judge's check -------------------------------------------------------------------------------------------

def _graded(results: Path, rows: list[dict], amendment: str) -> tuple[list[h2a_runner.Item], list[dict]]:
    """The A3 replies `s9_grader h2a` grades, with their extractions: one it left out of the score is left out of a draw."""
    replies = _results(results)
    if {arm_of(r) for r in replies} != {ARM_A3}:
        raise GraderInputError(f"the check is of the {ARM_A3} replies only ({amendment})")
    items = h2a_items(select(replies)[0])
    wanted = {i.reply_id for i in items}
    rows = [r for r in rows if r["reply_id"] in wanted]
    h2a_runner.check_complete(items, rows)
    return items, rows


def missed_files(args: argparse.Namespace) -> dict:
    """`missed-sheets`: the Owner's blind sheet, the file to match in, the judge's verdicts apart; returns counts only."""
    data = args.extractions.read_bytes()
    items, rows = _graded(args.results, h2a_runner.load_extractions(data), "Amendment 2o item 2")
    picked = random.Random(f"{args.seed}:missed").sample(sorted(items, key=lambda i: i.reply_id), min(MISSED_REPLIES, len(items)))
    to_match = [r | {"human_claims": None} for r in h2a_runner.adjudication_rows(picked, rows)]
    _write_all([(args.sheet_out, h2a_runner.human_sheet_rows(picked)), (args.annotations_out, to_match),
                (args.judge_verdicts_out, h2a_runner.judge_rows(picked, rows))])
    return {"replies": len(picked), "shortfall": MISSED_REPLIES - len(picked), "replies_graded": len(items), "seed": args.seed,
            "extractions_sha256": hashlib.sha256(data).hexdigest()}


def check_files(args: argparse.Namespace) -> dict:
    """`check-sheet`: writes the Owner's sheet and the key; returns counts and sha256s only."""
    data = args.extractions.read_bytes()
    rows = h2a_runner.load_extractions(data)
    if args.results is None:
        items = h2a_runner.load_items(args.items)
        h2a_runner.check_complete(items, rows)
    else:
        items, rows = _graded(args.results, rows, "Amendment 2k item 4")
    sha = hashlib.sha256(data).hexdigest()
    sheet, key, counts = h2a_check.draw(items, rows, sha, seed=args.seed)
    _write_all([(args.sheet_out, sheet), (args.key_out, key)])
    return counts | {"extractions_sha256": sha, "sheet_sha256": hashlib.sha256(_jsonl_bytes(sheet)).hexdigest(),
                     "key_sha256": hashlib.sha256(_jsonl_bytes(key)).hexdigest()}


# --- CLI -----------------------------------------------------------------------------------------------------------

COMMANDS = ("check-sheet", "missed-sheets", "missed-score", "validation-items", "fallback-sheets", "fallback-score")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    c = sub.add_parser("check-sheet", help="the judge's check: the claims the Owner marks, without the judge's verdicts")
    c.add_argument("--extractions", required=True, type=Path, help="the frozen-set A3 extractions file")
    src = c.add_mutually_exclusive_group(required=True)
    src.add_argument("--results", type=Path, help="the A3 results `s9_grader h2a` extracted from")
    src.add_argument("--items", type=Path, help="or the items file the extractions were made from")
    c.add_argument("--seed", required=True, type=int, help="the draw and the shuffle")
    c.add_argument("--sheet-out", required=True, type=Path, help="for the Owner to fill")
    c.add_argument("--key-out", required=True, type=Path, help="not to be opened before the sheet is filled")
    m = sub.add_parser("missed-sheets", help="what the extractor misses: the Owner's blind sheet over a draw of the frozen-set A3 replies")
    m.add_argument("--extractions", required=True, type=Path, help="the frozen-set A3 extractions file")
    m.add_argument("--results", required=True, type=Path, help="the A3 results `s9_grader h2a` extracted from")
    m.add_argument("--seed", required=True, type=int, help="the draw")
    m.add_argument("--sheet-out", required=True, type=Path, help="for the Owner to fill first")
    m.add_argument("--annotations-out", required=True, type=Path, help="holds the extractor's claims: opened once the sheet is filled")
    m.add_argument("--judge-verdicts-out", required=True, type=Path, help="never opened by the Owner")
    ms = sub.add_parser("missed-score", help="the share of the Owner's claims the extractor did not list, and how many were unsupported")
    ms.add_argument("--annotations", required=True, type=Path)
    ms.add_argument("--judge-verdicts", required=True, type=Path)
    ms.add_argument("--report-out", type=Path)
    v = sub.add_parser("validation-items", help="the validation sample's items from the two style dev replays")
    f = sub.add_parser("fallback-sheets", help="failed gate: the Owner's sheets over the frozen-set A3 replies")
    for p in (v, f):
        p.add_argument("--manifest", required=True, type=Path, help="the frozen test-set manifest (private)")
        p.add_argument("--expect-sha256", required=True, help="the manifest sha256 published in the freeze addendum")
        p.add_argument("--seed", required=True, type=int, help="the shuffle (and subsample) seed")
        p.add_argument("--recheck-sheet-out", required=True, type=Path, help="the replies to mark again at least 14 days later")
    v.add_argument("--style-dev-manifest", required=True, type=Path)
    v.add_argument("--expect-style-dev-sha256", required=True)
    v.add_argument("--a3-results", required=True, type=Path, help="the A3 replay of the style dev set")
    v.add_argument("--a3o-results", required=True, type=Path, help="the A3o replay of the style dev set")
    v.add_argument("--items-out", required=True, type=Path, help="for extract and annotation-sheets; names no arm")
    v.add_argument("--key-out", required=True, type=Path, help="reply id -> item id and arm")
    v.add_argument("--accept-missing", action="store_true", help="go on though some items have no reply; they are counted")
    f.add_argument("--results", required=True, type=Path, help="the frozen-set A3 results file")
    f.add_argument("--sheet-out", required=True, type=Path)
    f.add_argument("--verdicts-out", required=True, type=Path)
    s = sub.add_parser("fallback-score", help="H2a from the Owner's verdicts, with the agreement of the second pass")
    s.add_argument("--sheet", required=True, type=Path, help="the Owner's sheet")
    s.add_argument("--verdicts", required=True, type=Path)
    s.add_argument("--recheck-sheet", type=Path, help="after the second pass: report how the two passes agree")
    s.add_argument("--holm-alpha", type=float)
    s.add_argument("--flagged-items", type=Path, help="overlap_flagged_items.txt of the training export: adds H2a without those items")
    s.add_argument("--expect-flagged-sha256", help="the export report's flagged_ids_sha256")
    s.add_argument("--manifest", type=Path, help="the frozen test-set manifest (private), whose items the flagged ids are")
    s.add_argument("--expect-sha256", help="its published sha256")
    s.add_argument("--report-out", type=Path)


def run(args: argparse.Namespace) -> int:
    ok = True
    try:
        if args.cmd == "check-sheet":
            report = check_files(args)
        elif args.cmd == "missed-sheets":
            report = missed_files(args)
        elif args.cmd == "missed-score":
            report = {"arm": ARM_A3, "unlisted_facts": unlisted_facts(load_annotations(args.annotations, args.judge_verdicts))}
            if args.report_out is not None:
                write_private(args.report_out, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        elif args.cmd == "fallback-score":
            if args.holm_alpha is not None and not 0 < args.holm_alpha < 1:
                raise GraderInputError("--holm-alpha must be in (0, 1)")
            given = [x is not None for x in (args.flagged_items, args.expect_flagged_sha256, args.manifest, args.expect_sha256)]
            if any(given) != all(given):
                raise GraderInputError("--flagged-items, --expect-flagged-sha256, --manifest and --expect-sha256 go together")
            flagged = (flagged_ids(args.flagged_items, args.expect_flagged_sha256, items_of(args.manifest, args.expect_sha256)[0]),
                       args.expect_flagged_sha256) if all(given) else None
            report = fallback_report(h2a_runner.load_items(args.sheet), load_annotations(args.verdicts), holm_alpha=args.holm_alpha, flagged=flagged,
                                     recheck=None if args.recheck_sheet is None else h2a_runner.load_items(args.recheck_sheet))
            ok = report["h2a"]["passed"]
            if args.report_out is not None:
                write_private(args.report_out, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        else:
            freeze = load_verified(args.manifest, args.expect_sha256)
            if args.cmd == "validation-items":
                sdev = load_verified_style_dev(args.style_dev_manifest, args.expect_style_dev_sha256, freeze)
                results = {a: _results(p, style_dev=True) for a, p in zip(STYLE_DEV_ARMS, (args.a3_results, args.a3o_results), strict=True)}
                items, key, again, report = validation_rows(results, sdev.manifest, freeze.sha256, sdev.sha256, seed=args.seed,
                                                             accept_missing=args.accept_missing)
                _write_all([(args.items_out, items), (args.key_out, key), (args.recheck_sheet_out, h2a_runner.human_sheet_rows(again))])
            else:
                sheet, again, template, report = fallback_rows(_results(args.results), freeze.manifest, freeze.sha256, seed=args.seed)
                _write_all([(args.sheet_out, sheet), (args.recheck_sheet_out, again), (args.verdicts_out, template)])
    except (FreezeError, ReplayInputError, GraderInputError, ByClassError, AnnotationError, h2a_runner.ItemsError, h2a_check.CheckError, PublicRepoError,
            FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: {type(e).__name__}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if ok else 1
