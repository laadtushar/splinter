"""S2's grounding grader: the self-tagged untagged-claim rate and claim-check precision.

AMENDMENT 1c (2026-12-19): this module is NOT the H2a grader any more. H2a is the ungrounded-fact rate
found by a blinded extractor (`splinter.eval.h2a`). What this module counts, claims with no cited Record
among the generator's own tags, is an engineering metric of the live pipeline, and its report key is
`engineering_metric_self_tagged`. The text below is the S2 original.

Registered in `docs/research/preregistration-draft.md`, §1 "Research questions or hypotheses":

  H2a (primary): "The untagged-fact rate (factual claims with no cited Record ÷ factual claims) on
      the frozen set has a 95% upper bound ≤ 5% (decision D1). Falsified by: upper bound > 5%".
  H2b (secondary): "Claim-check precision (flagged claims that a human grader agrees are ungrounded)
      has a 95% lower bound ≥ .90. Falsified by: lower bound < .90".

The draft names no interval method for either (it uses Wilson intervals only for memory and
test-retest, and calls H5's bound "one-sided 95%"). This grader uses the exact Clopper-Pearson
one-sided 95% bound: exact, never below the nominal level, and well defined at 0 untagged claims
(with none among n claims the upper bound is 1 - 0.05**(1/n), 4.95% at n = 59). That choice is
[Likely], not registered text; change it here and in the log if the registration says otherwise.

Inputs
  * `twin_turn` rows (Postgres: `--from-db`, URL in DATABASE_URL so the secret stays off the command
    line, with the Owner's verified JWT claims in `--claims-json`): every stored claim is {text, record_ids, source}; untagged is `record_ids == []`.
  * a labelled synthetic JSONL, one claim per line:
      {"record_ids": [...], "checker_flagged": bool?, "human_ungrounded": bool?}
    `text` may be present and is never printed. The two optional labels feed H2b.

  python -m splinter.eval.groundedness --jsonl labelled.jsonl
  python -m splinter.eval.groundedness --from-db --owner-id <uuid> --claims-json owner_claims.json

The report prints counts and bounds only, never claim text. Exit status is 0 when H2a passes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

CONFIDENCE = 0.95  # one-sided
H2A_THRESHOLD = 0.05  # H2a, decision D1: the upper bound must be at most this
H2B_THRESHOLD = 0.90  # H2b: the lower bound must be at least this
SELF_TAGGED_KEY = "engineering_metric_self_tagged"  # Amendment 1c: the generator's own tags are not H2a


# --- exact binomial bounds -----------------------------------------------------------------------

def _log_pmf(i: int, n: int, p: float) -> float:
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)


def _cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), 0 < p < 1, summed in log space (log-sum-exp)."""
    if k >= n:
        return 1.0
    terms = [_log_pmf(i, n, p) for i in range(k + 1)]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def _bisect(f, lo: float = 0.0, hi: float = 1.0, steps: int = 100) -> float:
    """The p in (lo, hi) where decreasing `f` crosses zero."""
    for _ in range(steps):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson_upper(k: int, n: int, confidence: float = CONFIDENCE) -> float:
    """One-sided exact upper bound for a proportion: the p with P(X <= k | n, p) = 1 - confidence.
    Equals the Beta(k + 1, n - k) quantile at `confidence`. 1.0 when k == n or n == 0."""
    _check(k, n)
    if n == 0 or k == n:
        return 1.0
    return _bisect(lambda p: _cdf(k, n, p) - (1 - confidence))


def clopper_pearson_lower(k: int, n: int, confidence: float = CONFIDENCE) -> float:
    """One-sided exact lower bound: the p with P(X >= k | n, p) = 1 - confidence, i.e.
    P(X <= k - 1) = confidence. Equals the Beta(k, n - k + 1) quantile at 1 - confidence. 0.0 when k == 0."""
    _check(k, n)
    if n == 0 or k == 0:
        return 0.0
    return _bisect(lambda p: _cdf(k - 1, n, p) - confidence)


def _check(k: int, n: int) -> None:
    if not (isinstance(k, int) and isinstance(n, int)) or n < 0 or not 0 <= k <= n:
        raise ValueError("need integers with 0 <= k <= n")


# --- the two quantities --------------------------------------------------------------------------

@dataclass(frozen=True)
class UntaggedReport:
    n: int  # factual claims
    untagged: int  # claims with no cited Record
    rate: float | None
    upper_bound: float
    threshold: float
    passed: bool


@dataclass(frozen=True)
class PrecisionReport:
    n: int  # checker-flagged claims that carry a human label
    confirmed: int  # of those, the human agrees the claim is ungrounded
    precision: float | None
    lower_bound: float
    threshold: float
    passed: bool


def untagged_report(n: int, untagged: int, *, threshold: float = H2A_THRESHOLD) -> UntaggedReport:
    """H2a. With no claims there is nothing to bound: the upper bound is 1 and the test fails."""
    upper = clopper_pearson_upper(untagged, n)
    return UntaggedReport(n, untagged, untagged / n if n else None, upper, threshold, upper <= threshold)


def precision_report(n: int, confirmed: int, *, threshold: float = H2B_THRESHOLD) -> PrecisionReport:
    lower = clopper_pearson_lower(confirmed, n)
    return PrecisionReport(n, confirmed, confirmed / n if n else None, lower, threshold, lower >= threshold)


def count_untagged(claim_lists: Iterable[Iterable[Mapping]]) -> tuple[int, int]:
    """(claims, claims with no cited Record) over per-turn claim lists as `twin_turn.claims` stores them."""
    n = untagged = 0
    for claims in claim_lists:
        for c in claims:
            n += 1
            untagged += not c.get("record_ids")
    return n, untagged


# --- labelled JSONL ------------------------------------------------------------------------------

class LabelledSetError(ValueError):
    """A malformed line; names the line number only, never its content."""


def load_labelled(lines: Iterable[str]) -> list[dict]:
    rows = []
    for no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            raise LabelledSetError(f"line {no}: not JSON") from None
        ids = row.get("record_ids") if isinstance(row, dict) else None
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise LabelledSetError(f"line {no}: record_ids must be a list of strings")
        for key in ("checker_flagged", "human_ungrounded"):
            if row.get(key) is not None and not isinstance(row[key], bool):
                raise LabelledSetError(f"line {no}: {key} must be true, false or absent")
        rows.append(row)
    return rows


def grade_labelled(rows: Sequence[Mapping]) -> dict:
    n, untagged = count_untagged([rows])
    flagged = [r for r in rows if r.get("checker_flagged") is True and r.get("human_ungrounded") is not None]
    report: dict = {SELF_TAGGED_KEY: asdict(untagged_report(n, untagged))}
    if flagged:
        report["h2b"] = asdict(precision_report(len(flagged), sum(r["human_ungrounded"] is True for r in flagged)))
    else:
        # TODO(H2b): needs claims the checker flagged, each with a human `human_ungrounded` label
        # (the pre-registered human grading of flagged claims). None exists yet, so no precision.
        report["h2b"] = None
        report["h2b_todo"] = "no checker-flagged claim carries a human label; H2b is not computed"
    return report


def grade_turns(claim_lists: Iterable[Iterable[Mapping]]) -> dict:
    n, untagged = count_untagged(claim_lists)
    return {SELF_TAGGED_KEY: asdict(untagged_report(n, untagged)),
            "h2b": None, "h2b_todo": "H2b needs human labels; they are not stored on twin_turn rows"}


# --- CLI -----------------------------------------------------------------------------------------

def _turns_from_db(db_url: str, owner_id: str, claims_json: str) -> list[list[dict]]:
    from ..store.database import Database  # the store package owns every database connection
    from ..twin.caller import OwnerCaller

    claims = json.loads(Path(claims_json).read_text(encoding="utf-8"))
    with Database(db_url).session() as conn:
        _, turns = Database.owner_stores(conn, owner_id, None)
        return turns.claims_for_grading(OwnerCaller(owner_id, claims))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Untagged-fact rate (H2a) and claim-check precision (H2b)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl", help="labelled synthetic claims, one JSON object per line")
    src.add_argument("--from-db", action="store_true", help="read twin_turn claims from the Postgres at $DATABASE_URL")
    ap.add_argument("--owner-id")
    ap.add_argument("--claims-json", help="file holding the Owner's verified JWT claims, so row-level security applies")
    a = ap.parse_args(argv)
    if a.jsonl:
        report = grade_labelled(load_labelled(Path(a.jsonl).read_text(encoding="utf-8").splitlines()))
    else:
        url = os.environ.get("DATABASE_URL")
        if not url:
            ap.error("--from-db needs DATABASE_URL")
        if not a.owner_id or not a.claims_json:
            ap.error("--from-db needs --owner-id and --claims-json")
        report = grade_turns(_turns_from_db(url, a.owner_id, a.claims_json))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report[SELF_TAGGED_KEY]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
