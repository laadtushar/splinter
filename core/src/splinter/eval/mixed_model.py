"""The registered mixed-effects logistic model `correct ~ arm + position + (1 | rater/item)` (preregistration §5), estimation only: it decides no
hypothesis (the rater-level t tests of `rating_score` do). This module writes its data; `mixed_model.R` beside it fits it with R's lme4 (GPL >= 2,
installed where the fit is run, never a dependency of core; Amendment 1r item 8).

  python -m splinter.eval.mixed_model export --trials trials_g1.jsonl [--trials ...] --key rating_key.jsonl --ratings ratings.jsonl --out <private>/model.csv
  Rscript core/src/splinter/eval/mixed_model.R <private>/model.csv <private>/mixed_model.json

The export takes the scorer's inputs through `rating_score.join`, so it refuses what the scorer refuses. One row per completed Grantee style trial of
arms A0, A1, A2, A3 and A3o: `correct` (1 the real reply was chosen), `arm`, `position` (the side the real reply was on), `rater` (the code) and `item`.
A0o (descriptive only, in no hypothesis), the opinion trials and the H4 pairs (no `correct`) are not in it, nor is a trial whose reply gave itself away: nobody saw it, so it has no
`position` (Amendment 2o item 1; the scorer's accuracies count it as spotted). The file goes outside the public repo and is
never overwritten; only counts and its sha256 are printed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..private_files import PublicRepoError, write_private
from .rating_score import RatingScoreError, join, shown
from .rating_trials import sha256_bytes

ARMS = ("A3", "A0", "A1", "A2", "A3o")
COLUMNS = ("correct", "arm", "position", "rater", "item")


def rows(trials: Sequence[Mapping]) -> list[dict]:
    return [{"correct": int(t["correct"]), "arm": t["arm"], "position": t["real_side"], "rater": t["rater"], "item": t["item"]}
            for t in shown(trials) if t["group"] == "grantee" and t["task"] == "style" and t["arm"] in ARMS]


def to_csv(table: Sequence[Mapping]) -> bytes:
    out = io.StringIO()
    w = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    return out.getvalue().encode("utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.mixed_model", description="Data for the estimation-only mixed-effects model")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="the model's CSV from the scorer's inputs")
    e.add_argument("--trials", type=Path, action="append", required=True)
    e.add_argument("--key", type=Path, required=True)
    e.add_argument("--ratings", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        table = rows(join([p.read_bytes() for p in args.trials], args.key.read_bytes(), args.ratings.read_bytes())["trials"])
        if not table:
            raise RatingScoreError("no completed Grantee style trial")
        data = to_csv(table)
        write_private(args.out.resolve(), data)
    except (RatingScoreError, PublicRepoError, FileExistsError, OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(json.dumps({"rows": len(table), "raters": len({r["rater"] for r in table}), "sha256": sha256_bytes(data)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
