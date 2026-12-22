"""H2a / H2b scoring and instrument validation (pre-registration Amendment 1c).

  python -m splinter.eval.h2a score --hypothesis h2a --jsonl replies.jsonl [--holm-alpha 0.0125]
  python -m splinter.eval.h2a score --hypothesis h2b --jsonl replies.jsonl
  python -m splinter.eval.h2a score --hypothesis h2a --from-extractions extractions.jsonl --items items.jsonl [--holm-alpha 0.0125]
  python -m splinter.eval.h2a validate --jsonl annotations.jsonl
  python -m splinter.eval.h2a extract --items items.jsonl --out extractions.jsonl      (needs ANTHROPIC_API_KEY; see h2a_runner)
  python -m splinter.eval.h2a annotation-sheets --items items.jsonl --human-out a.jsonl --adjudication-out b.jsonl [--extractions e.jsonl]
  python -m splinter.eval.h2a self-tagged --from-db --owner-id <uuid> --claims-json claims.json   (or --jsonl)

`score` input, one reply per line (replies are the clusters; one line per reply_id):
  H2a: {"reply_id": "r1", "claims": [{"ungrounded": false}, {"ungrounded": true}]}
  H2b: {"reply_id": "r1", "claims": [{"confirmed": true}]}    (flagged claims; confirmed = a human agrees it is ungrounded)
`claims` may carry other keys (text included); they are never read into the output. Output is JSON
counts and bounds only. Exit status 0 when the hypothesis passes (H2a: the 95% upper bound is at most
5%; H2b: the 95% lower bound is at least .90), 1 when it fails, 2 on bad input.

`validation-items`, `fallback-sheets` and `fallback-score` (the validation sample and the failed-gate route) are in `h2a_sample`.

`self-tagged` is S2's count of the generator's own claim tags: an engineering metric, labelled
`engineering_metric_self_tagged` in its output, and not H2a (Amendment 1c, item 1).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from . import groundedness
from . import h2a_runner
from .h2a_validation import AnnotationError, load_annotations, validation_report
from .intervals import CONFIDENCE, KornGraubardBounds, betainc, binom_cdf, cluster_bootstrap_upper, cp_upper, korn_graubard

H2A_THRESHOLD = 0.05
H2B_THRESHOLD = 0.90
H2A_CLAIM_TARGET = 700  # Amendment 1c, item 6
POWER_RATES = (0.02, 0.03)  # the assumed true rates the registration states power for
POWER_ALPHAS = (0.05, 0.0125)  # unadjusted, and Holm's first step of the primary family
KEYS = {"h2a": "ungrounded", "h2b": "confirmed"}


class ScoredSetError(ValueError):
    """A malformed line; names the line number only, never its content."""


def load_scored(lines: Iterable[str], hypothesis: str) -> list[tuple[int, int]]:
    """Per reply, (claims, events), events being the claims with the hypothesis's flag true."""
    key, clusters, seen = KEYS[hypothesis], [], set()
    for no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            raise ScoredSetError(f"line {no}: not JSON") from None
        claims = row.get("claims") if isinstance(row, dict) else None
        if not isinstance(row, dict) or not isinstance(row.get("reply_id"), str) or not isinstance(claims, list):
            raise ScoredSetError(f"line {no}: need reply_id (string) and claims (list)")
        if row["reply_id"] in seen:
            raise ScoredSetError(f"line {no}: duplicate reply_id")
        seen.add(row["reply_id"])
        if not all(isinstance(c, dict) and isinstance(c.get(key), bool) for c in claims):
            raise ScoredSetError(f"line {no}: every claim needs a boolean {key}")
        clusters.append((len(claims), sum(c[key] for c in claims)))
    return clusters


def _sample(b: KornGraubardBounds) -> dict:
    s = b.sample
    return {"replies_with_claims": s.clusters, "claims": s.n, "events": s.events, "rate": s.rate, "variance": s.variance,
            "n_effective": s.n_eff, "x_effective": s.x_eff, "design_effect": s.design_effect}


def h2a_power(true_rate: float, n: int, alpha: float) -> float:
    """`preregistration/power_h2a.py`'s exact formula: P(X <= k | n, true_rate), k the largest count whose one-sided upper bound at 1 - alpha is <= .05.
    `true_rate` is a pre-registered assumption, never the observed rate (power at the observed rate is uninformative)."""
    k = -1
    while k + 1 <= n and cp_upper(k + 1, n, 1 - alpha) <= H2A_THRESHOLD:
        k += 1
    return binom_cdf(k, n, true_rate) if k >= 0 else 0.0


def _achieved_power(b: KornGraubardBounds) -> dict:
    """Amendment 1c, item 6: power at the achieved effective n (rounded down, the binomial needs a whole n) and whether the claim target was met."""
    n = math.floor(b.sample.n_eff + 1e-9) if b.sample.n else 0
    return {"claims": b.sample.n, "claims_target": H2A_CLAIM_TARGET, "target_met": b.sample.n >= H2A_CLAIM_TARGET, "n": n,
            "power": {str(r): {str(a): h2a_power(r, n, a) if n else None for a in POWER_ALPHAS} for r in POWER_RATES}}


def score_h2a(clusters: Sequence[tuple[int, int]], *, holm_alpha: float | None = None) -> dict:
    """H2a: 95% upper bound on the ungrounded-fact rate, the one-sided p-value for H0: rate >= .05, and,
    given Holm's level for H2a's step, the bound at 1 - that level and the Holm decision."""
    b = korn_graubard(clusters, confidence=CONFIDENCE, p0=H2A_THRESHOLD)
    out = {"hypothesis": "h2a", "interval": "korn_graubard_clopper_pearson", "sample": _sample(b), "confidence": CONFIDENCE,
           "upper_bound": b.upper, "threshold": H2A_THRESHOLD, "p_value": b.p_value_ge,
           "passed_unadjusted": b.sample.n > 0 and b.upper <= H2A_THRESHOLD, "achieved_power": _achieved_power(b)}
    passed = out["passed_unadjusted"]
    if holm_alpha is not None:
        h = korn_graubard(clusters, confidence=1 - holm_alpha, p0=H2A_THRESHOLD)
        out["holm"] = {"alpha": holm_alpha, "confidence": 1 - holm_alpha, "upper_bound": h.upper,
                       "p_value": h.p_value_ge, "passed": h.sample.n > 0 and h.p_value_ge <= holm_alpha}
        passed = out["holm"]["passed"]
    boot = cluster_bootstrap_upper(clusters, confidence=CONFIDENCE if holm_alpha is None else 1 - holm_alpha)
    out["sensitivity_cluster_bootstrap"] = {"reported": boot.reported, "events": boot.events, "upper_bound": boot.upper,
                                            "confidence": boot.confidence, "reps": boot.reps, "seed": boot.seed,
                                            "note": "sensitivity only; the decision uses Korn-Graubard (Amendment 1c, item 4)"}
    out["passed"] = passed
    return out | _family_input("primary", "H2a", b.p_value_ge if b.sample.n else None, "no claim to score")


def _family_input(family: str, name: str, p: float | None, why: str) -> dict:
    """What `rating_score holm` reads: the raw p, or the reason there is none."""
    return {f"{family}_family_input": {} if p is None else {name: p}, f"{family}_family_not_run": {name: why} if p is None else {}}


def score_h2b(clusters: Sequence[tuple[int, int]]) -> dict:
    """H2b: precision of flagged claims (events = confirmed), 95% lower bound, and the one-sided p for H0: precision <= .90, the exact
    binomial P(X >= n* p | n*, .90) with the Korn-Graubard effective n, so p <= .05 exactly when the bound is at least .90."""
    b = korn_graubard(clusters, confidence=CONFIDENCE)
    s = b.sample
    p = None if not s.n else 1.0 if s.x_eff <= 0 else betainc(s.x_eff, s.n_eff - s.x_eff + 1.0, H2B_THRESHOLD)
    return {"hypothesis": "h2b", "interval": "korn_graubard_clopper_pearson", "sample": _sample(b), "confidence": CONFIDENCE,
            "lower_bound": b.lower, "threshold": H2B_THRESHOLD, "p_value": p, "passed": b.sample.n > 0 and b.lower >= H2B_THRESHOLD
            } | _family_input("secondary", "H2b", p, "no flagged claim to score")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.h2a", description="H2a / H2b scoring and validation (Amendment 1c)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score", help="H2a or H2b from scored replies")
    sc.add_argument("--hypothesis", choices=sorted(KEYS), required=True)
    src = sc.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl")
    src.add_argument("--from-extractions", help="h2a only: an extraction file; a claim that is not supported is ungrounded")
    sc.add_argument("--items", help="required with --from-extractions: the items file, whose every frozen item must have an extraction")
    sc.add_argument("--holm-alpha", type=float, help="H2a only: Holm's level for H2a's step, e.g. 0.0125")
    va = sub.add_parser("validate", help="the validation report and gate")
    va.add_argument("--jsonl", required=True)
    va.add_argument("--recheck-sheet", type=Path, help="after the second pass: the recheck sheet, to report how the two passes agree")
    va.add_argument("--report-out", type=Path, help="also write the report to a new file (counts and statistics only)")
    ex = sub.add_parser("extract", help="run the instrument once per reply, appending to --out (resumable)")
    ex.add_argument("--items", required=True)
    ex.add_argument("--out", required=True, help="no default: real data lives in a private repository")
    sh = sub.add_parser("annotation-sheets", help="the blind human sheet and the adjudication file")
    sh.add_argument("--items", required=True)
    sh.add_argument("--extractions")
    sh.add_argument("--human-out", required=True)
    sh.add_argument("--adjudication-out", required=True)
    sub.add_parser("self-tagged", help="S2's self-tagged count (engineering metric, not H2a); takes groundedness's arguments", add_help=False)
    from . import h2a_sample  # here, not at the top: it imports the grader, which imports this module

    h2a_sample.add_parsers(sub)
    args, rest = ap.parse_known_args(argv)
    if args.cmd == "self-tagged":
        return groundedness.main(rest)
    if rest:
        ap.error("unrecognised arguments")
    if args.cmd in h2a_sample.COMMANDS:
        return h2a_sample.run(args)
    if args.cmd == "extract":
        return h2a_runner.cli_extract(args.items, args.out)
    if args.cmd == "annotation-sheets":
        return h2a_runner.cli_annotation_sheets(args.items, args.extractions, args.human_out, args.adjudication_out)
    if args.cmd == "score" and args.from_extractions and args.hypothesis != "h2a":
        ap.error("--from-extractions is for h2a only")
    if args.cmd == "score" and bool(args.from_extractions) != bool(args.items):
        ap.error("--from-extractions and --items go together")
    try:
        text = Path(args.jsonl or getattr(args, "from_extractions", None)).read_text(encoding="utf-8").splitlines()
        if args.cmd == "validate":
            ids = None if args.recheck_sheet is None else [i.reply_id for i in h2a_runner.load_items(
                args.recheck_sheet.read_text(encoding="utf-8").splitlines())]
            report = validation_report(load_annotations(text), ids)
            ok = report["gate"]["passed"]
        else:
            if args.holm_alpha is not None and (args.hypothesis != "h2a" or not 0 < args.holm_alpha < 1):
                ap.error("--holm-alpha is for h2a and must be in (0, 1)")
            if args.from_extractions:
                rows = h2a_runner.load_extractions(text)
                h2a_runner.check_complete(h2a_runner.load_items(Path(args.items).read_text(encoding="utf-8").splitlines()), rows)
                clusters = h2a_runner.extraction_clusters(rows)
            else:
                clusters = load_scored(text, args.hypothesis)
            report = score_h2a(clusters, holm_alpha=args.holm_alpha) if args.hypothesis == "h2a" else score_h2b(clusters)
            ok = report["passed"]
    except (ScoredSetError, AnnotationError, h2a_runner.ItemsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    body = json.dumps(report, indent=2, sort_keys=True)
    if getattr(args, "report_out", None) is not None:
        try:
            with args.report_out.open("x", encoding="utf-8") as f:
                f.write(body + "\n")
        except OSError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    print(body)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
