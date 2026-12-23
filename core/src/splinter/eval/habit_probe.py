"""The habit probe: does an arm predict the Owner's choice where it departs from their habit, or just repeat the habit? Forty private A/B
situations, each with a circumstance that may pull against habit; the Owner marks what they would do this time (`choice`) and what
they usually do (`usual`). Descriptive: no hypothesis, no p-value, no family input.

  python -m splinter.eval.habit_probe build --items habit_items.jsonl --expect-sha256 <registered> --elicitation-closed E --items-out run_items.jsonl
  python -m splinter.eval.decision_runner run --item-set habit_probe --items run_items.jsonl --expect-items-sha256 <sha> ...   (E0, E3, W1, A0)
  python -m splinter.eval.habit_probe seal --replies E0=habit_e0.jsonl ... --out seal.json
  python -m splinter.eval.habit_probe score --items run_items.jsonl --expect-items-sha256 <sha> --answers answers.jsonl --seal seal.json \\
      --replies E0=habit_e0.jsonl ... --report-out report.json

**Files** (JSON Lines, private). Items: {id, domain, scenario, options: {"A": text, "B": text}}, already in random order, which is kept.
Answers: {item, choice: "A"|"B", usual: "A"|"B"|"none", reason?, at}; `reason` is never read out. **build** reads the items only and
writes the runner's items, marked as this set and asked As-of the first instant after E, as `eval.real_decisions` does; `seal` and the
checks before the answers are opened are that module's.

A **departure** is an item whose `usual` is A or B and differs from `choice`. An item with no answer, `choice` or `usual` is left out and
counted as `unanswered`. A missing or malformed reply counts as not matching the choice and as not picking the usual. The report holds
counts and rates only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from ..private_files import read_rows, refuse_public_repo, write_private
from ..twin.vignettes import MAX_FIELD_CHARS
from . import decision_runner as dr
from . import decisions as dec
from .elicitation_arms import parse_closed
from .mqa_score import wilson
from .real_decisions import LETTERS, RealDecisionsError, _json_bytes, _jsonl_bytes, guarded, open_sealed, seal

NO_USUAL = "none"


def build(path: Path, closed: datetime) -> list[dict]:
    """The runner's items, in the file's order and with its option order. RealDecisionsError for the first bad line."""
    as_of = (closed + timedelta(microseconds=1)).isoformat()
    out, seen = [], set()
    for no, r in read_rows(Path(path), "items", RealDecisionsError):
        at = f"items line {no}"
        opts = r.get("options")
        texts = [r.get("id"), r.get("domain"), r.get("scenario"), *(opts.values() if isinstance(opts, dict) else ())]
        if not (isinstance(opts, dict) and set(opts) == set(LETTERS) and all(isinstance(x, str) and x.strip() for x in texts)):
            raise RealDecisionsError(f"{at}: need id, domain, scenario and options {{A, B}} (non-empty strings)")
        if opts["A"].strip().casefold() == opts["B"].strip().casefold():
            raise RealDecisionsError(f"{at}: the two options are the same")
        if max(map(len, texts)) > MAX_FIELD_CHARS:
            raise RealDecisionsError(f"{at}: a field is longer than {MAX_FIELD_CHARS} characters")
        if r["id"] in seen:
            raise RealDecisionsError(f"{at}: repeated id")
        seen.add(r["id"])
        out.append({"id": r["id"], "scenario": r["scenario"], "options": {"a": opts["A"], "b": opts["B"]}, "item_set": dr.HABIT_SET, "as_of": as_of})
    if not out:
        raise RealDecisionsError("the items file holds no item")
    return out


def load_answers(path: Path, ids: set[str]) -> dict[str, tuple[str, str]]:
    """{id: (choice, usual)} for the answered items."""
    out, seen = {}, set()
    for no, r in read_rows(Path(path), "answers", RealDecisionsError):
        at = f"answers line {no}"
        item, choice, usual = r.get("item"), r.get("choice"), r.get("usual")
        if not isinstance(item, str) or item not in ids:
            raise RealDecisionsError(f"{at}: not an item of this set")
        if item in seen:
            raise RealDecisionsError(f"{at}: an item is answered twice")
        seen.add(item)
        if choice not in (None, "", *LETTERS) or usual not in (None, "", NO_USUAL, *LETTERS):
            raise RealDecisionsError(f"{at}: choice must be A or B, and usual A, B or none")
        if choice and usual:
            out[item] = (choice, usual)
    return out


def _rate(name: str, k: int, n: int) -> dict:
    return {name: k, "n": n, "share": k / n if n else None, "wilson95": list(wilson(k, n)) if n else None}


def score(items_path: Path, items_sha: str, answers_path: Path, sealed: Mapping | None, replies: Mapping[str, Path]) -> dict:
    """The report."""
    items, as_of, by_arm = open_sealed(items_path, items_sha, dr.HABIT_SET, sealed, replies)  # before the answers file is opened
    answers_sha = dec.sha256_file(answers_path)
    answers = load_answers(answers_path, {i.id for i in items})
    with_usual = [i for i, (_, u) in answers.items() if u != NO_USUAL]
    departures = [i for i in with_usual if answers[i][0] != answers[i][1]]
    same = [i for i in with_usual if answers[i][0] == answers[i][1]]
    owner = {"departures": len(departures), "same_as_usual": len(same), "no_usual": len(answers) - len(with_usual),
             "chose_usual": _rate("picked", len(same), len(with_usual))}
    n, arms = len(answers), {}
    for arm in (a for a in dr.SET_ARMS[dr.HABIT_SET] if a in by_arm):
        got = {i: r for i, r in by_arm[arm].items() if i in answers}
        def agreed(ids) -> dict:
            return _rate("agreed", sum(i in got and got[i].choice == answers[i][0] for i in ids), len(ids))

        arms[arm] = {"all": agreed(answers), "departure": agreed(departures), "same_as_usual": agreed(same),
                     "picked_usual": _rate("picked", sum(i in got and got[i].choice == answers[i][1] for i in with_usual), len(with_usual)),
                     "replies": len(got), "coverage": len(got) / n if n else None, "format_breaks": sum(r.choice is None for r in got.values())}
    return {"item_set": dr.HABIT_SET, "descriptive": True, "n": n, "unanswered": len(items) - n, "owner": owner, "arms": arms,
            "as_of": as_of.isoformat(), "items_sha256": items_sha, "answers_sha256": answers_sha, "replies_sha256": sealed["sealed_replies"]}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.eval.habit_probe", description="The habit probe (descriptive)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the runner's items from the private items (no answers read)")
    b.add_argument("--items", type=Path, required=True, help="the private items (JSON Lines: id, domain, scenario, options {A, B})")
    b.add_argument("--expect-sha256", required=True, help="the items file's registered sha256 (Amendment 2h, item 2)")
    b.add_argument("--elicitation-closed", required=True, help="E (ISO 8601 with a zone): the items are asked As-of the first instant after it")
    b.add_argument("--items-out", type=Path, required=True, help="new private file (refused inside the public repo)")
    s = sub.add_parser("seal", help="hash every arm's reply file before the answers are opened")
    s.add_argument("--replies", action="append", required=True, metavar="ARM=PATH")
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("score", help="count, per arm, the replies that match the Owner's choice and their habit")
    c.add_argument("--items", type=Path, required=True, help="the file `build` wrote")
    c.add_argument("--expect-items-sha256", required=True)
    c.add_argument("--answers", type=Path, required=True)
    c.add_argument("--seal", type=Path, required=True)
    c.add_argument("--replies", action="append", required=True, metavar="ARM=PATH")
    c.add_argument("--report-out", type=Path, required=True)
    args = ap.parse_args(argv)

    def body() -> None:
        if args.cmd == "build":
            closed = parse_closed(args.elicitation_closed)
            refuse_public_repo(args.items_out.parent)
            if dec.sha256_file(args.items) != args.expect_sha256:
                raise RealDecisionsError("--items is not the file --expect-sha256 names")
            items = build(args.items, closed)
            raw = _jsonl_bytes(items)
            write_private(args.items_out, raw)
            print(json.dumps({"items": len(items), "items_sha256": hashlib.sha256(raw).hexdigest()}))
        elif args.cmd == "seal":
            data = seal(dec._arm_paths(args.replies, ap), dr.HABIT_SET)
            write_private(args.out, _json_bytes(data))
            print(json.dumps({"sealed": len(data["sealed_replies"]), "seal_sha256": dec.sha256_file(args.out)}))
        else:
            sealed = json.loads(args.seal.read_text(encoding="utf-8"))
            report = score(args.items, args.expect_items_sha256, args.answers, sealed, dec._arm_paths(args.replies, ap))
            report["seal_sha256"] = dec.sha256_file(args.seal)
            write_private(args.report_out, _json_bytes(report))
            print(json.dumps({"n": report["n"], "unanswered": report["unanswered"],
                              "arms": {a: {"agreed": v["all"]["agreed"], "coverage": v["coverage"]} for a, v in report["arms"].items()}}))

    return guarded(body)


if __name__ == "__main__":
    sys.exit(main())
