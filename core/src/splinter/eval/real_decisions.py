"""Each arm on the real Decisions the Owner logged after E, the date the elicitation closed (pre-registration Amendment 1g items 1 and
9: "each arm's agreement with what the Owner did, with its count"). Descriptive: no test, no p-value, no family input.

  python -m splinter.eval.real_decisions build --log log.jsonl --elicitation-closed E --items-out items.jsonl --answers-out answers.jsonl [--seed N]
  python -m splinter.eval.decision_runner run --item-set real_decisions --items items.jsonl --expect-items-sha256 <sha> ...   (one per arm, no --as-of)
  python -m splinter.eval.real_decisions seal --replies E0=real_e0.jsonl ... --out seal.json            (before the answers file is opened)
  python -m splinter.eval.real_decisions score --items items.jsonl --expect-items-sha256 <sha> --answers answers.jsonl \\
      --expect-answers-sha256 <sha> --seal seal.json --replies E0=real_e0.jsonl ... --report-out report.json

**The log** (JSON Lines, private, the Owner's): {id, decided_at, logged_at (ISO 8601 with a zone), scenario, options: [text, text],
chosen: 0|1}. The scenario is written as things stood before the choice.

**build** keeps the decisions made after E and writes two private files. The items hold no answer and no time of a decision. Which
option is shown as A is drawn per item from the seed (people tend to write the chosen option first), and each id is replaced by a
hash, since a logged id could say what was chosen.

**As-of.** Every item of the set is asked As-of the first instant after E, not the held-out runs' replay date (Records between the
two could describe the decision) and not the item's own `decided_at` (a decision is often talked about before it is logged as made).
The instant is in the items file, so the runner cannot be given another one.

**score** is blind as `eval.decisions` is: every reply file is hashed against the seal before the answers are read. A missing reply
or a broken format counts as not matching the Owner's choice, and `coverage` says how often an arm replied. The report holds
counts and rates only. `eval.habit_probe` shares the seal, the checks before the answers are opened and the file handling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from ..feedback.export import PublicRepoError, refuse_public_repo
from ..twin.vignettes import MAX_FIELD_CHARS
from . import decision_runner as dr
from . import decisions as dec
from .elicitation_arms import ArmError, parse_closed
from .mqa_score import wilson
from .questions import write_private

LOG_FIELDS = ("id", "decided_at", "logged_at", "scenario", "options", "chosen")
LEFT_OUT = "decided_at_or_before_E"
LETTERS = ("A", "B")


class RealDecisionsError(ValueError):
    """Names a line number or a count, never a logged text or id."""


def _lines(path: Path, what: str) -> list[tuple[int, dict]]:
    rows = []
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                row = json.loads(line)
            except ValueError:
                raise RealDecisionsError(f"{what} line {no}: not JSON") from None
            if not isinstance(row, dict):
                raise RealDecisionsError(f"{what} line {no}: not an object")
            rows.append((no, row))
    return rows


def _time(value, what: str) -> datetime:
    try:
        when = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise RealDecisionsError(f"{what} is not an ISO 8601 time") from None
    if when.tzinfo is None:
        raise RealDecisionsError(f"{what} needs a time zone")
    return when


def load_log(path: Path) -> list[dict]:
    """The Owner's log, every line checked. RealDecisionsError for the first bad one."""
    out, seen = [], set()
    for no, r in _lines(path, "log"):
        at = f"log line {no}"
        if set(r) != set(LOG_FIELDS):
            raise RealDecisionsError(f"{at}: needs exactly the fields {', '.join(LOG_FIELDS)}")
        opts = r["options"]
        if not (isinstance(opts, list) and len(opts) == 2 and all(isinstance(x, str) and x.strip() for x in (r["id"], r["scenario"], *opts))):
            raise RealDecisionsError(f"{at}: id, scenario and two options must be non-empty strings")
        if opts[0].strip().casefold() == opts[1].strip().casefold():
            raise RealDecisionsError(f"{at}: the two options are the same")
        if max(len(x) for x in (r["id"], r["scenario"], *opts)) > MAX_FIELD_CHARS:
            raise RealDecisionsError(f"{at}: a field is longer than {MAX_FIELD_CHARS} characters")
        if type(r["chosen"]) is not int or r["chosen"] not in (0, 1):
            raise RealDecisionsError(f"{at}: chosen must be 0 or 1")
        decided, logged = _time(r["decided_at"], f"{at}: decided_at"), _time(r["logged_at"], f"{at}: logged_at")
        if logged < decided:
            raise RealDecisionsError(f"{at}: logged_at is before decided_at (a decision is logged once it is made)")
        if r["id"] in seen:
            raise RealDecisionsError(f"{at}: repeated id")
        seen.add(r["id"])
        out.append(r | {"decided_at": decided, "logged_at": logged})
    return out


def build(log: Sequence[Mapping], closed: datetime, seed: int) -> tuple[list[dict], list[dict], int]:
    """(items, answers, the number left out): the decisions after `closed` (E), in the order of their hashed ids."""
    as_of = closed + timedelta(microseconds=1)  # the store's resolution: everything dated up to E, nothing later
    kept = []
    for r in log:
        if r["decided_at"] < as_of:
            continue
        item_id = "real-" + hashlib.sha256(r["id"].encode("utf-8")).hexdigest()[:16]
        swap = hashlib.sha256(f"{seed}\n{r['id']}".encode("utf-8")).digest()[0] & 1
        a, b = reversed(r["options"]) if swap else r["options"]
        kept.append(({"id": item_id, "scenario": r["scenario"], "options": {"a": a, "b": b}, "item_set": dr.REAL_SET, "as_of": as_of.isoformat()},
                     {"id": item_id, "chosen": LETTERS[r["chosen"] ^ swap]}))
    kept.sort(key=lambda p: p[0]["id"])
    return [i for i, _ in kept], [a for _, a in kept], len(log) - len(kept)


def seal(replies: Mapping[str, Path], item_set: str = dr.REAL_SET) -> dict:
    """The hash of every arm's reply file. No H6 choices: nothing is tested here."""
    _check_arms(replies, item_set)
    for path in replies.values():
        dec.load_replies(path)
    dec.check_same_generator(replies)
    return {"item_set": item_set, "sealed_replies": {arm: dec.sha256_file(p) for arm, p in sorted(replies.items())}}


def _check_arms(replies: Mapping[str, Path], item_set: str) -> None:
    other = sorted(set(replies) - set(dr.SET_ARMS[item_set]))
    if other:
        raise RealDecisionsError(f"not an arm of the {item_set} set: {', '.join(other)}")


def _jsonl_bytes(rows: Sequence[Mapping]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def _json_bytes(data: Mapping) -> bytes:
    return (json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def _checked_sha(path: Path, expect: str, what: str) -> str:
    got = dec.sha256_file(path)
    if got != expect:
        raise RealDecisionsError(f"the {what} file hashes to {got[:12]}..., not {str(expect)[:12]}... as `build` printed: refusing")
    return got


def open_sealed(items_path: Path, items_sha: str, item_set: str, sealed: Mapping | None,
                replies: Mapping[str, Path]) -> tuple[list[dr.HeldOutItem], datetime, dict[str, dict[str, dec.Reply]]]:
    """(items, As-of, replies by arm) once everything that can be checked without the answers is: call it before opening them."""
    items, _ = dr.load_items(items_path, items_sha)
    as_of = dr.check_item_set(items, item_set)
    ids = {i.id for i in items}
    if sealed is None or not replies:
        raise RealDecisionsError("--seal and --replies are required (seal the reply files before scoring)")
    if sealed.get("item_set") != item_set:
        raise RealDecisionsError(f"the seal was not made by `{item_set} seal`")
    if set(sealed.get("sealed_replies") or {}) != set(replies):
        raise RealDecisionsError("give --replies for exactly the arms in the seal: none added, none left out")
    _check_arms(replies, item_set)
    dec.check_seal(sealed, replies)
    by_arm = {}
    for arm, path in replies.items():
        rows = dr.load_rows(path)
        other = sum(r["arm"] != arm or r.get("items_sha256") != items_sha or r.get("as_of") != as_of.isoformat() or r["id"] not in ids for r in rows)
        if other:
            raise RealDecisionsError(f"arm {arm}: {other} rows are not replies of this arm to this set")
        by_arm[arm] = dec.load_replies(path)
    return items, as_of, by_arm


def score(items_path: Path, items_sha: str, answers_path: Path, answers_sha: str, sealed: Mapping | None,
          replies: Mapping[str, Path]) -> dict:
    """The report. With no item, nothing else is read and the report says n = 0."""
    _checked_sha(items_path, items_sha, "items")
    head = {"item_set": dr.REAL_SET, "descriptive": True, "items_sha256": items_sha}
    if not _lines(items_path, "items"):
        return head | {"n": 0, "arms": {}}
    items, as_of, by_arm = open_sealed(items_path, items_sha, dr.REAL_SET, sealed, replies)  # before the answers file is opened
    ids = {i.id for i in items}
    _checked_sha(answers_path, answers_sha, "answers")
    answers = {}
    for no, r in _lines(answers_path, "answers"):
        if not isinstance(r.get("id"), str) or r["id"] in answers or r.get("chosen") not in LETTERS:
            raise RealDecisionsError(f"answers line {no}: need a new id and chosen A or B")
        answers[r["id"]] = r["chosen"]
    if set(answers) != ids:
        raise RealDecisionsError(f"the answers do not match the items: {len(ids - set(answers))} missing, {len(set(answers) - ids)} extra")
    n, arms = len(ids), {}
    for arm in (a for a in dec.ARMS if a in by_arm):
        got = by_arm[arm]
        agreed = sum(i in got and got[i].choice == answers[i] for i in ids)
        arms[arm] = {"agreed": agreed, "n": n, "share": agreed / n, "wilson95": list(wilson(agreed, n)), "replies": len(got),
                     "coverage": len(got) / n, "format_breaks": sum(r.choice is None for r in got.values())}
    return head | {"n": n, "as_of": as_of.isoformat(), "arms": arms, "answers_sha256": answers_sha, "replies_sha256": sealed["sealed_replies"]}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.eval.real_decisions", description="The real Decisions logged after E (Amendment 1g item 9)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="split the Owner's log into the items the arms read and the answers they never do")
    b.add_argument("--log", type=Path, required=True)
    b.add_argument("--elicitation-closed", required=True, help="E (ISO 8601 with a zone): only decisions made after it are kept")
    b.add_argument("--seed", type=int, default=dec.DEFAULT_SEED, help="draws which option of each item is shown as A")
    b.add_argument("--items-out", type=Path, required=True, help="new private file (refused inside the public repo)")
    b.add_argument("--answers-out", type=Path, required=True, help="new private file (refused inside the public repo)")
    s = sub.add_parser("seal", help="hash every arm's reply file before the answers are opened")
    s.add_argument("--replies", action="append", required=True, metavar="ARM=PATH")
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("score", help="count, per arm, the replies that match what the Owner did")
    c.add_argument("--items", type=Path, required=True)
    c.add_argument("--expect-items-sha256", required=True)
    c.add_argument("--answers", type=Path, required=True)
    c.add_argument("--expect-answers-sha256", required=True)
    c.add_argument("--seal", type=Path)
    c.add_argument("--replies", action="append", default=[], metavar="ARM=PATH")
    c.add_argument("--report-out", type=Path, required=True)
    args = ap.parse_args(argv)

    def body() -> None:
        if args.cmd == "build":
            closed = parse_closed(args.elicitation_closed)
            for out in (args.items_out, args.answers_out):  # both, before either is written
                refuse_public_repo(out.parent)
                if out.exists():
                    raise RealDecisionsError("an output file exists: use new paths")
            log = load_log(args.log)
            items, answers, left = build(log, closed, args.seed)
            files = (_jsonl_bytes(items), _jsonl_bytes(answers))
            for out, raw in zip((args.items_out, args.answers_out), files):
                write_private(out, raw)
            print(json.dumps({"logged": len(log), "items": len(items), "left_out": {LEFT_OUT: left}, "seed": args.seed,
                              "items_sha256": hashlib.sha256(files[0]).hexdigest(), "answers_sha256": hashlib.sha256(files[1]).hexdigest()}))
            if not items:
                print("no decision made after E: nothing to replay (score reports n = 0)", file=sys.stderr)
        elif args.cmd == "seal":
            data = seal(dec._arm_paths(args.replies, ap))
            write_private(args.out, _json_bytes(data))
            print(json.dumps({"sealed": len(data["sealed_replies"]), "seal_sha256": dec.sha256_file(args.out)}))
        else:
            sealed = json.loads(args.seal.read_text(encoding="utf-8")) if args.seal else None
            report = score(args.items, args.expect_items_sha256, args.answers, args.expect_answers_sha256, sealed,
                           dec._arm_paths(args.replies, ap))
            if args.seal and report["n"]:
                report["seal_sha256"] = dec.sha256_file(args.seal)
            write_private(args.report_out, _json_bytes(report))
            print(json.dumps({"n": report["n"], "arms": {a: {k: v[k] for k in ("agreed", "n", "coverage")} for a, v in report["arms"].items()}},
                             ensure_ascii=False))

    return guarded(body)


def guarded(body: Callable[[], None]) -> int:
    """Run a command: 0, or 2 with a message that holds no private content."""
    try:
        body()
        return 0
    except (RealDecisionsError, ArmError, dec.DecisionsError, dr.DecisionRunnerError, PublicRepoError, FileExistsError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError:  # an unreadable file (not UTF-8, a seal that is not JSON): no content in the message
        print("error: an input file could not be read", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
