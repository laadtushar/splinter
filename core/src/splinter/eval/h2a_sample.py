"""The human side of H2a (pre-registration Amendment 1c, item 3): the validation sample's items, and the fallback when the
instrument fails its gate.

  python -m splinter.eval.h2a validation-items --manifest m.json --expect-sha256 <sha> --style-dev-manifest sdev.json \
      --expect-style-dev-sha256 <sha> --a3-results a3.jsonl --a3o-results a3o.jsonl --seed N --items-out items.jsonl \
      --key-out key.jsonl --second-sheet-out second.jsonl [--accept-missing]
  python -m splinter.eval.h2a fallback-sheets --manifest m.json --expect-sha256 <sha> --results results_a3.jsonl --seed N \
      --sheet-out owner.jsonl --second-sheet-out second.jsonl --adjudication-out adjudication.jsonl
  python -m splinter.eval.h2a fallback-score --sheet owner.jsonl --second-sheet second.jsonl --adjudication adjudication.jsonl \
      [--holm-alpha 0.0125] [--report-out h2a.json]

`validation-items` joins the two replays of the style dev set into the items file `extract` and `annotation-sheets` read:
shuffled (seeded), reply ids v001..., no item id or arm. The key (reply id, item id, arm) is a file of its own. Replies of the
step-down model and paused turns are left out as H2a leaves them out (`s9_grader.select`) and counted; an item with no reply
at all is refused unless `--accept-missing`, and then counted.

**Who may see what.** A reply goes to the second grader only if nothing written by someone else is in what they would read
(`third_party`): the message answered and every evidence line. The message of a `style_pairwise` item is someone else's by
definition, so only a `style_topic` item (its message is an Owner-approved topic) can qualify, and only when every evidence
line is the Owner's. Anything unknown counts as someone else's. An Owner-written line that names or quotes another person is
not detected.

**Fallback** (the gate failed): `fallback-sheets` writes the first grader's blind sheet over every graded frozen-set A3 reply,
a seeded 20% (rounded up) of those the second grader may see as the second sheet, and an adjudication file in the format of
`h2a_validation.load_annotations` with `human_claims: null`, which the loader refuses until the adjudicator fills it in:
`[{"supported": bool, "owner": bool, "second": bool}]`, `[]` for a reply with no claim. `fallback-score` scores H2a on the
adjudicated verdicts (`h2a.score_h2a`) and adds Krippendorff's alpha between the two graders on the claims carrying both.

Errors name a line number or an id, never content. Outputs are private (`questions.write_private`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ..feedback.export import PublicRepoError, refuse_public_repo
from . import h2a_runner
from .devset import STYLE_DEV_ARMS, load_verified_style_dev
from .frozen import FreezeError, load_verified
from .h2a_validation import AnnotationError, load_annotations
from .krippendorff import krippendorff_alpha_nominal
from .questions import write_private
from .replay import ARM_A3, ReplayInputError, arm_of, load_results
from .s9_grader import GraderInputError, select
from .testset import STYLE_KINDS, STYLE_TOPIC_KIND

SECOND_SHARE = 0.20  # preregistration §5's double-coded subsample
DOUBLE_CODED_MIN = 20  # Amendment 1c, item 3: fewer is reported as a limitation
_OWNER_LINE = re.compile(r"\d{4}-\d{2}-\d{2} Owner: ")  # `twin.prompts.render_record_line` for the Owner's own Record


def third_party(kind: str | None, evidence_lines: Sequence[str]) -> bool:
    """Whether someone else's text is in what a grader reads; anything unknown counts as theirs (module docstring)."""
    return kind != STYLE_TOPIC_KIND or not all(_OWNER_LINE.match(line) for line in evidence_lines)


def _results(path: Path, *, style_dev: bool = False) -> list[dict]:
    return load_results(path.read_text(encoding="utf-8").splitlines(), style_dev=style_dev)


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
    """(items rows, key rows, the second grader's items, counts) from {arm: that arm's results rows}."""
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
    random.Random(seed).shuffle(graded)
    items, key, second = [], [], []
    for n, r in enumerate(graded, start=1):
        item = _item(f"v{n:03d}", r)
        items.append(_plain(item))
        key.append({"reply_id": item.reply_id, "item_id": r["item_id"], "arm": r["arm"]})
        if not third_party(assigned[r["item_id"]]["kind"], item.evidence_lines):
            second.append(item)
    counts = {"replies": len(items), "by_arm": by_arm, "double_codable": len(second), "double_codable_min": DOUBLE_CODED_MIN,
              "double_codable_under_min": len(second) < DOUBLE_CODED_MIN, "seed": seed, "manifest_sha256": manifest_sha256,
              "style_dev_manifest_sha256": style_dev_sha256}
    return items, key, second, counts


# --- the fallback ------------------------------------------------------------------------------------------------

def fallback_rows(results: Sequence[dict], manifest: Mapping, manifest_sha256: str, *, seed: int) -> tuple[list[dict], list[dict], list[dict], dict]:
    """(the first grader's sheet, the second's, the adjudication template, counts) from the frozen-set A3 results."""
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
    allowed = [i for i in items if not third_party(sample[i.reply_id]["kind"], i.evidence_lines)]
    picked = {i.reply_id for i in rng.sample(allowed, math.ceil(len(allowed) * SECOND_SHARE))}
    second = [i for i in allowed if i.reply_id in picked]
    template = [{"reply_id": i.reply_id, "human_claims": None, "instrument_claims": []} for i in items]
    counts = {"replies": len(items), "replies_in_results": len(results), "left_out": left, "sample_items_without_a_reply": len(sample.keys() - {r["item_id"] for r in results}),
              "second_grader_may_see": len(allowed), "double_coded": len(second), "double_codable_min": DOUBLE_CODED_MIN,
              "double_codable_under_min": len(allowed) < DOUBLE_CODED_MIN, "seed": seed, "manifest_sha256": manifest_sha256}
    return h2a_runner.human_sheet_rows(items), h2a_runner.human_sheet_rows(second), template, counts


def fallback_report(sheet: Sequence[h2a_runner.Item], second: Sequence[h2a_runner.Item], rows: Sequence[Mapping], *,
                    holm_alpha: float | None = None) -> dict:
    """H2a from the adjudicated human verdicts (`rows`, `load_annotations`), with alpha between the graders."""
    from . import h2a  # it registers this module's subcommands, so the import is here

    want, got = {i.reply_id for i in sheet}, {r["reply_id"] for r in rows}
    if want != got:
        raise GraderInputError(f"{len(want - got)} replies of the sheet are not adjudicated and {len(got - want)} adjudicated replies are "
                               "not on it: H2a is scored on every reply or not at all")
    shared = {i.reply_id for i in second}
    if not shared <= want:
        raise GraderInputError("the second grader's sheet holds a reply that is not on the first's")
    units = []
    for r in rows:
        for c in r["human_claims"]:
            if c.get("second") is not None and r["reply_id"] not in shared:
                raise GraderInputError(f"reply_id {r['reply_id']}: a second grader's verdict on a reply they were not given")
            if c.get("second") is not None and c.get("owner") is not None:
                units.append([c["owner"], c["second"]])
    clusters = [(len(r["human_claims"]), sum(not c["supported"] for c in r["human_claims"])) for r in rows]
    return {"route": "human_graders", "arm": ARM_A3, "replies": len(rows), "double_coded_replies": len(shared), "double_coded_claims": len(units),
            "human_alpha": krippendorff_alpha_nominal(units), "h2a": h2a.score_h2a(clusters, holm_alpha=holm_alpha)}


# --- CLI -----------------------------------------------------------------------------------------------------------

COMMANDS = ("validation-items", "fallback-sheets", "fallback-score")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    v = sub.add_parser("validation-items", help="the validation sample's items from the two style dev replays")
    f = sub.add_parser("fallback-sheets", help="failed gate: the human graders' sheets over the frozen-set A3 replies")
    for p in (v, f):
        p.add_argument("--manifest", required=True, type=Path, help="the frozen test-set manifest (private)")
        p.add_argument("--expect-sha256", required=True, help="the manifest sha256 published in the freeze addendum")
        p.add_argument("--seed", required=True, type=int, help="the shuffle (and subsample) seed")
        p.add_argument("--second-sheet-out", required=True, type=Path, help="the second grader's replies (may be empty)")
    v.add_argument("--style-dev-manifest", required=True, type=Path)
    v.add_argument("--expect-style-dev-sha256", required=True)
    v.add_argument("--a3-results", required=True, type=Path, help="the A3 replay of the style dev set")
    v.add_argument("--a3o-results", required=True, type=Path, help="the A3o replay of the style dev set")
    v.add_argument("--items-out", required=True, type=Path, help="for extract and annotation-sheets; names no arm")
    v.add_argument("--key-out", required=True, type=Path, help="reply id -> item id and arm")
    v.add_argument("--accept-missing", action="store_true", help="go on though some items have no reply; they are counted")
    f.add_argument("--results", required=True, type=Path, help="the frozen-set A3 results file")
    f.add_argument("--sheet-out", required=True, type=Path)
    f.add_argument("--adjudication-out", required=True, type=Path)
    s = sub.add_parser("fallback-score", help="H2a from the filled human sheets, with alpha on the double-coded claims")
    s.add_argument("--sheet", required=True, type=Path, help="the first grader's sheet")
    s.add_argument("--second-sheet", required=True, type=Path)
    s.add_argument("--adjudication", required=True, type=Path)
    s.add_argument("--holm-alpha", type=float)
    s.add_argument("--report-out", type=Path)


def run(args: argparse.Namespace) -> int:
    ok = True
    try:
        if args.cmd == "fallback-score":
            if args.holm_alpha is not None and not 0 < args.holm_alpha < 1:
                raise GraderInputError("--holm-alpha must be in (0, 1)")
            sheet, second = (h2a_runner.load_items(p.read_text(encoding="utf-8").splitlines()) for p in (args.sheet, args.second_sheet))
            report = fallback_report(sheet, second, load_annotations(args.adjudication.read_text(encoding="utf-8").splitlines()),
                                     holm_alpha=args.holm_alpha)
            ok = report["h2a"]["passed"]
            if args.report_out is not None:
                write_private(args.report_out, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        else:
            freeze = load_verified(args.manifest, args.expect_sha256)
            if args.cmd == "validation-items":
                sdev = load_verified_style_dev(args.style_dev_manifest, args.expect_style_dev_sha256, freeze)
                results = {a: _results(p, style_dev=True) for a, p in zip(STYLE_DEV_ARMS, (args.a3_results, args.a3o_results), strict=True)}
                items, key, second, report = validation_rows(results, sdev.manifest, freeze.sha256, sdev.sha256, seed=args.seed,
                                                             accept_missing=args.accept_missing)
                _write_all([(args.items_out, items), (args.key_out, key), (args.second_sheet_out, h2a_runner.human_sheet_rows(second))])
            else:
                sheet, second, template, report = fallback_rows(_results(args.results), freeze.manifest, freeze.sha256, seed=args.seed)
                _write_all([(args.sheet_out, sheet), (args.second_sheet_out, second), (args.adjudication_out, template)])
    except (FreezeError, ReplayInputError, GraderInputError, AnnotationError, h2a_runner.ItemsError, PublicRepoError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: {type(e).__name__}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if ok else 1
