"""Scoring the rating trials: H1 (primary), H1b, H4, H7, H8 (secondary), the confidence ROC and the ranking subtask.

  python -m splinter.eval.rating_score score --trials trials_a.jsonl [--trials ...] --key rating_key.jsonl --ratings ratings.jsonl \
      [--covariates covariates.jsonl] [--manifest frozen.json --expect-sha256 SHA] --report-out report.json [--reps 2000] [--seed N] \
      [--flagged-items overlap_flagged_items.txt --expect-flagged-sha256 SHA]
  python -m splinter.eval.rating_score holm --family primary|secondary --p NAME=VALUE [--p ...]

The inputs are the blind trial files `rating_trials build` wrote, the key file (a separate argument, held by the trusted person until the analysis
script is committed; Amendment 1r) and the ratings the Twin's site collected: JSON lines `{rater_id, trial_id, choice: "left"|"right",
confidence: 1..5}` and, for a ranking pool, `{rater_id, pool_id, ranking: [option ids, the most likely real answer first]}`. The ratings
side never needs the key. The scorer **refuses a key whose sha256 differs from the one every trial file's header carries**, a trial file
whose trials are not the key's, and a rating of an unknown trial, by another rater than the trial's, or given twice.

**Registered rules implemented** (preregistration §2, §5, Amendments 1, 1b, 1q):
* Unit and missing data: per-rater accuracy (the share of a rater's completed trials in an arm where the real reply was chosen); trials are analysed
  as completed, no imputation, except that a trial whose reply gave itself away and was therefore not shown counts as spotted (Amendment 2o
  item 1, `given_away` in the key: in every accuracy of the style and opinion trials, for a rater who rated anything, weighted by the share of
  their shown trials of that arm that they completed, so stopping early does not change its weight; never towards a minimum number of trials,
  and in no figure about sides or confidence, which it does not have). `H1_shown_trials_only_sensitivity` and its H1b leave them out,
  `H1_baseline_given_away_left_out_sensitivity` counts them against A3 and leaves out A0's, and `given_away_trials` counts them per arm; a paired contrast uses raters with at least `MIN_TRIALS` (20) completed trials in each arm of it; a rater with
  no ratings (for example, withdrawn: their data is erased) is simply absent, and every test reports the number of raters analysed.
* H1 (primary): Grantees, the style trials; per-rater accuracy on A0 minus on A3; paired t, one-sided (A0 detected more than A3), with the 95%
  two-sided CI of the mean difference. It outputs the unadjusted one-sided p for the Holm step over {H1, H2a, H3a, H5} (`holm --family primary`,
  which refuses any other set). A sensitivity run drops the trials where the Twin dodged (`dodge` in the key; a dodge is the arm's reply in the main run).
  With fewer than `H1_MIN_GRANTEES` (5) Grantees in H1's contrast it is reported but enters Holm at p = 1, with the `rule` (Amendment 2k item 5).
  Sensitivity runs take no minimum; each gives its number of raters.
  With `--flagged-items` (Amendment 2i item 5; needs `--manifest`) a second one drops the trials whose item the training export flagged as
  near the training text, and counts them per arm; it is in no family.
* H1b: TOST on the per-rater accuracy of A3, bounds 50% +- 10 pp (two one-sided t tests, p = the larger; the 90% CI is reported).
* Remembering (Amendment 2k item 5; `--covariates`): the Grantees' answers to "how often did you remember the real reply?", and H1 and H1b
  without those who answered half or most (raters without an answer stay in). Sensitivity results: in no family.
* Real against reply (Amendment 2k item 5, descriptive): per arm, over every Grantee style trial of the files, how often the real reply has more
  characters (a tie counts half) and how often the two are in different main scripts; a withdrawn rater's stripped trials are counted apart.
* H4: A3 against A2 pairs, per relationship stratum, the share of pairs where A3 was preferred, exact binomial against .5 (one-sided), and the
  pooled estimate: per-rater share (raters with at least `H4_MIN_PAIRS` pairs), one-sample t against .5 (one-sided).
* H7: A3o against A3, Grantees, style trials, paired t, two-sided.
* H8 (two-sided): strangers' per-rater accuracy on the opinion trials against 50% (one-sample t) and against the Grantees' on the same trials (Welch
  t), for A0 and for A3; the share of strangers below 50% is reported.
* Confidence (secondary): per rater and arm the ROC over the ten signed levels (+confidence when "left" was chosen, minus when "right"; the positive
  class is "real is on the left"), AUC by Mann-Whitney with ties half; the A0 minus A3 AUC contrast is a paired t, two-sided.
* Ranking (secondary): the share of pools where the real answer was ranked first per rater group, with a cluster bootstrap over raters and
  prompts (resampling both), the mean rank per option kind, and the A0 minus A3 mean-rank contrast (paired by rater, two-sided).
* Covariates (exploratory, Amendment 1 item 3; `--covariates`, the file `rating_site export --covariates-out` writes): Spearman
  correlation of texting frequency and of AI familiarity with per-rater accuracy, with a CI and no p-value.
* By relationship class (Amendment 2f item 4) and, with `--manifest`, by style pool (§6, exploratory): H1's accuracies, and H4's share by pool, as
  descriptive blocks beside the tests (`by_class`, which holds the small-cell rule). No p-value, no family input.
* Signal detection (descriptive): d' = sqrt(2) z(accuracy) per rater with the 1/(2n) correction, and the share of "left" choices.
* A0o (Claude with the bio, Amendment 1q) is descriptive only: its detection rate with an interval and its difference to A3 with an interval, no test and
  no p-value; it is in no hypothesis and no family. Neither is any arm other than those named above.

**Elsewhere.** The registered mixed-effects logistic (`correct ~ arm + position + (1 | rater/item)`, estimation only) is not fitted here:
`mixed_model` exports its data from the same join and `mixed_model.R` fits it with R's lme4; no confirmatory result waits on it.
**Left out.** The attention-check sensitivity run (no attention check is registered), and the sensitivity of H1 to unequal trial counts.

**Not registered; the choices made (needs registration).** The direction of the H4 pooled test and its minimum pairs; a test for H4's strata that
treats pairs as independent (the per-stratum raters may be one; it is anticonservative with item clustering); the minimum completed trials for H7,
H8, the AUC and ranking contrasts (the H1 rule, 20); the direction of the confidence and ranking contrasts (two-sided); that the two contrasts of H8 for
an arm are separate secondary tests; that the family's ranking test pools the rater groups (each group's is reported beside it); the ranking bootstrap's repetitions and seed. For the covariate correlations only "Spearman, with CIs, against per-rater accuracy"
is registered: they are given per task and arm, over all raters and per rater group, over raters with at least `MIN_TRIALS`
completed trials there; the CI is a percentile bootstrap over raters (the ranking's repetitions and seed).

The t distribution is computed from the regularised incomplete beta in `intervals.py` (scipy is not a dependency); tests check it against scipy. The Holm
adjustment is `decisions.holm`. Reports hold counts, rates and intervals only (no id, text or rater id) and go to a new private file.

**Families** (Amendment 2b). `holm` adjusts over every member of the registered family, from the one list in `decisions.py`
(plus `H4:<stratum>` from this report's `h4_strata`): a member that is not given enters at p = 1 and is listed in `not_run`, and a
name that is not a member is refused. H8's strangers' tests run only with at least 6 strangers (§1). A t test on values with no
spread is not computable: its p is None with the reason, and it enters Holm at p = 1.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist, correlation, median

from ..feedback.export import code_version_now
from ..private_files import PublicRepoError, read_rows, write_private
from .by_class import breakdown, flagged_ids, items_of
from .decisions import FAMILY, PRIMARY_FAMILY, SECONDARY_FAMILY, holm, mcnemar_one_sided
from .frozen import FreezeError
from .intervals import betainc
from .mqa_score import wilson
from .rating_trials import sha256_bytes

ALPHA = 0.05
MIN_TRIALS = 20
H4_MIN_PAIRS = 10
H1_MIN_GRANTEES = 5  # with fewer in H1's contrast it enters at p = 1 (Amendment 2k item 5)
REMEMBERED = ("never", "few", "half", "most")  # how often a Grantee remembered the real reply (Amendment 2k item 5)
REMEMBERING = ("half", "most")  # "half the time or more": left out of the sensitivity runs
SEEN = ("yes", "no", "unsure")  # answers to "had you seen either text before?" (Amendment 2g)
TOPIC_MIN_TRIALS = 5  # completed topic trials per arm for H1t: a rater has at most 10 or 15 of each, so MIN_TRIALS cannot apply
TOST_MARGIN = 0.10
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261221
H8_MIN_STRANGERS = 6  # "at least 6 strangers" (§1 H8, decision D4); below it H8's strangers' tests do not run (Amendment 2b)
NO_SPREAD = 1e-12  # accuracies that differ by less are the same number
DESCRIPTIVE_ARMS = ("A0o",)


class RatingScoreError(ValueError):
    """An input the scorer refuses; names a line number, a count or a hash prefix, never content."""


# --- the t distribution --------------------------------------------------------------------------------------------

def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom."""
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    two = betainc(df / 2, 0.5, df / (df + t * t))  # P(|T| > |t|)
    return two / 2 if t > 0 else 1 - two / 2


def t_ppf(q: float, df: float) -> float:
    """The t with P(T <= t) = q, by bisection."""
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    if q == 0.5:
        return 0.0
    lo, hi = 0.0, 1e8
    target = 1 - q if q > 0.5 else q
    for _ in range(300):
        mid = (lo + hi) / 2
        if t_sf(mid, df) > target:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    return r if q > 0.5 else -r


def mean_sd(xs: Sequence[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else math.nan)


def _p_from_t(t: float, df: float, alt: str) -> float:
    if alt == "greater":
        return t_sf(t, df)
    if alt == "less":
        return t_sf(-t, df)
    return min(1.0, 2 * t_sf(abs(t), df))


def one_sample_t(xs: Sequence[float], mu: float = 0.0, alt: str = "two-sided", confidence: float = 0.95) -> dict:
    """One-sample t test of mean(xs) against mu, and the two-sided CI of the mean at `confidence`. With fewer than 2 values or no
    spread there is no test: p is None and `reason` says why (it enters Holm at p = 1)."""
    n = len(xs)
    if n < 2:
        return {"n": n, "mean": xs[0] if xs else None, "sd": None, "t": None, "df": None, "p": None, "ci": None,
                "reason": "not computable: fewer than 2 values"}
    m, sd = mean_sd(xs)
    df, se = n - 1, sd / math.sqrt(n)
    if max(xs) - min(xs) <= NO_SPREAD:
        return {"n": n, "mean": m, "sd": 0.0, "t": None, "df": df, "p": None, "ci": None, "reason": "not computable: the values have no spread"}
    h = t_ppf(1 - (1 - confidence) / 2, df) * se
    t = (m - mu) / se
    return {"n": n, "mean": m, "sd": sd, "t": t, "df": df, "p": _p_from_t(t, df, alt), "ci": [m - h, m + h]}


def paired_t(a: Sequence[float], b: Sequence[float], alt: str = "two-sided") -> dict:
    """Paired t on a - b."""
    return one_sample_t([x - y for x, y in zip(a, b, strict=True)], 0.0, alt)


def welch_t(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sided Welch t test of mean(a) against mean(b), with the 95% CI of the difference; None when a group has fewer than 2 values."""
    if len(a) < 2 or len(b) < 2:
        return {"n_a": len(a), "n_b": len(b), "difference": None, "t": None, "df": None, "p": None, "ci": None,
                "reason": "not computable: a group has fewer than 2 values"}
    (ma, sa), (mb, sb) = mean_sd(a), mean_sd(b)
    va, vb = sa**2 / len(a), sb**2 / len(b)
    se = math.sqrt(va + vb)
    if max(a) - min(a) <= NO_SPREAD and max(b) - min(b) <= NO_SPREAD:
        return {"n_a": len(a), "n_b": len(b), "difference": ma - mb, "t": None, "df": None, "p": None, "ci": None,
                "reason": "not computable: neither group has any spread"}
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    t = (ma - mb) / se
    h = t_ppf(0.975, df) * se
    return {"n_a": len(a), "n_b": len(b), "difference": ma - mb, "t": t, "df": df, "p": _p_from_t(t, df, "two-sided"), "ci": [ma - mb - h, ma - mb + h]}


def tost(xs: Sequence[float], centre: float = 0.5, margin: float = TOST_MARGIN, alpha: float = ALPHA) -> dict:
    """Two one-sided t tests of mean(xs) against centre -+ margin; p = the larger; equivalent when p < alpha (the 1 - 2 alpha CI is inside)."""
    lo = one_sample_t(xs, centre - margin, "greater", 1 - 2 * alpha)
    hi = one_sample_t(xs, centre + margin, "less", 1 - 2 * alpha)
    if lo["p"] is None or hi["p"] is None:
        return {"n": len(xs), "mean": lo["mean"], "p": None, "ci90": None, "equivalent": False, "bounds": [centre - margin, centre + margin],
                "reason": lo.get("reason") or hi["reason"]}
    p = max(lo["p"], hi["p"])
    return {"n": len(xs), "mean": lo["mean"], "p": p, "ci90": lo["ci"], "equivalent": p < alpha, "bounds": [centre - margin, centre + margin]}


def dprime(correct: float, n: float) -> float:
    p = min(max(correct / n, 1 / (2 * n)), 1 - 1 / (2 * n))
    return math.sqrt(2) * NormalDist().inv_cdf(p)


def auc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(score of a positive > score of a negative), ties half; None without both classes."""
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


# --- reading and joining ---------------------------------------------------------------------------------------------

def _jsonl(data: bytes, what: str) -> list[dict]:
    return [r for _, r in read_rows(data, what, RatingScoreError)]


def join(trial_files: Sequence[bytes], key_data: bytes, ratings_data: bytes) -> dict:
    """Verify the key against the trial files and the ratings against both; returns {trials, pools, header} with the key's fields joined to each
    rating, and the trials whose reply gave itself away (Amendment 2o item 1) added as spotted for every rater with a rating. Raises RatingScoreError on a key whose sha256 is not the trial files' header's, or a mismatch of trial ids."""
    key_sha = sha256_bytes(key_data)
    key = _jsonl(key_data, "key")
    if not key or key[0].get("type") != "header":
        raise RatingScoreError("the key file has no header")
    ktrials = {r["trial_id"]: r for r in key if r.get("type") == "trial"}
    kpools = {r["pool_id"]: r for r in key if r.get("type") == "pool"}
    seen_t: set[str] = set()
    seen_p: set[str] = set()
    owner: dict[str, str] = {}
    texts: dict[str, tuple[str, str]] = {}  # trial id -> (left, right); none where a withdrawn rater's file was stripped
    for data in trial_files:
        rows = _jsonl(data, "trial file")
        if not rows or rows[0].get("type") != "header" or not isinstance(rows[0].get("rater_id"), str):
            raise RatingScoreError("a trial file has no header")
        if rows[0].get("key_sha256") != key_sha:
            raise RatingScoreError(f"the key hashes to {key_sha[:12]}..., not the {str(rows[0].get('key_sha256'))[:12]}... the trial files carry: refusing to score")
        rid = rows[0]["rater_id"]
        for r in rows[1:]:
            tid = r.get("trial_id") or r.get("pool_id")
            if tid in owner:
                raise RatingScoreError("an id appears in two trial files")
            owner[tid] = rid
            (seen_t if "trial_id" in r else seen_p).add(tid)
            if isinstance(r.get("left"), str) and isinstance(r.get("right"), str):
                texts[tid] = (r["left"], r["right"])
    if seen_t != set(ktrials) or seen_p != set(kpools):
        raise RatingScoreError("the trial files and the key do not hold the same trials and pools")
    for tid, k in {**ktrials, **kpools}.items():
        if owner[tid] != k["rater_id"]:
            raise RatingScoreError("a trial belongs to another rater in the key")
    trials, pools, done = [], [], set()
    for no, r in enumerate(_jsonl(ratings_data, "ratings"), start=1):
        rid = r.get("rater_id")
        tid = r.get("trial_id") or r.get("pool_id")
        if tid not in owner:
            raise RatingScoreError(f"ratings line {no}: not a trial or pool of these files")
        if owner[tid] != rid:
            raise RatingScoreError(f"ratings line {no}: rated by another rater than the trial's")
        if tid in done:
            raise RatingScoreError(f"ratings line {no}: rated twice")
        done.add(tid)
        if tid in kpools:
            ranking = r.get("ranking")
            if not isinstance(ranking, list) or sorted(ranking) != sorted(kpools[tid]["options"]):
                raise RatingScoreError(f"ratings line {no}: ranking is not an ordering of the pool's options")
            pools.append(kpools[tid] | {"ranking": ranking})
            continue
        conf = r.get("confidence")
        if r.get("choice") not in ("left", "right") or isinstance(conf, bool) or conf not in (1, 2, 3, 4, 5):
            raise RatingScoreError(f"ratings line {no}: need choice left or right and confidence 1 to 5")
        k = ktrials[tid]
        t = {"rater": rid, "group": k["group"], "task": k["task"], "arm": k["arm"], "stratum": k.get("stratum"), "item": k.get("item_id"),
             "dodge": bool(k.get("dodge")), "choice": r["choice"], "confidence": conf}
        if k["task"] in ("h4", "topic_h4"):
            t["pref_a3"] = r["choice"] == k["a3_side"]
        else:
            t["correct"] = r["choice"] == k["real_side"]
            t["real_side"] = k["real_side"]
        if k["task"] == "topic":
            t["seen"] = r.get("seen")
            if t["seen"] not in (*SEEN, None):
                raise RatingScoreError(f"ratings line {no}: seen must be yes, no or unsure")
        trials.append(t)
    rated = {t["rater"] for t in trials} | {p["rater_id"] for p in pools}
    cell = ("rater_id", "group", "task", "arm")
    shown_n = Counter(tuple(k[c] for c in cell) for k in ktrials.values())
    done_n = Counter((t["rater"], t["group"], t["task"], t["arm"]) for t in trials)
    for g in (r for r in key if r.get("type") == "given_away" and r["rater_id"] in rated):
        c = tuple(g[x] for x in cell)
        trials.append({"weight": done_n[c] / shown_n[c] if shown_n[c] else 0.0, "rater": g["rater_id"], "group": g["group"], "task": g["task"], "arm": g["arm"], "stratum": g.get("stratum"), "item": g.get("item_id"),
                       "dodge": bool(g.get("dodge")), "correct": True, "given_away": True})
    strata = sorted({k["stratum"] for k in ktrials.values() if k["task"] in ("h4", "topic_h4")})
    assigned = sorted({(k["group"], k["task"], k["arm"], k["rater_id"]) for k in ktrials.values() if k["task"] not in ("h4", "topic_h4")})
    group_of = {k["rater_id"]: k["group"] for k in [*ktrials.values(), *kpools.values()]}
    # every Grantee style trial of the files, rated or not: (rater, arm, (real, reply) or None)
    replies = [(k["rater_id"], k["arm"], None if tid not in texts else (texts[tid] if k["real_side"] == "left" else texts[tid][::-1]))
               for tid, k in ktrials.items() if k["group"] == "grantee" and k["task"] == "style"]
    return {"raters_in_key_by_group": dict(Counter(group_of.values())), "real_and_reply": replies,
            "trials": trials, "pools": pools, "assigned": assigned, "h4_strata": strata, "header": key[0], "key_sha256": key_sha, "raters_in_key": len({k["rater_id"] for k in ktrials.values()} | {k["rater_id"] for k in kpools.values()})}


# --- the analyses -----------------------------------------------------------------------------------------------------

def shown(trials: Sequence[Mapping]) -> list[Mapping]:
    """The trials a rater saw and answered: without the ones counted as spotted because the reply gave itself away."""
    return [t for t in trials if not t.get("given_away")]


def rater_acc(trials: Sequence[Mapping], *, group: str, task: str, arm: str, min_trials: int = MIN_TRIALS, drop_dodge: bool = False) -> dict[str, tuple[float, float]]:
    """{rater: (correct, n)} over a rater's completed trials of one group, task and arm, for raters with at least `min_trials`.
    A trial whose reply gave itself away is in both counts at its `weight`, and not among the `min_trials`: with a share u of the
    assigned trials given away and p correct of those answered, the accuracy is u + (1 - u)p however many the rater answered."""
    acc: dict[str, list[float]] = defaultdict(lambda: [0, 0])
    completed: Counter = Counter()
    for t in trials:
        if t["group"] == group and t["task"] == task and t["arm"] == arm and not (drop_dodge and t["dodge"]):
            w = t.get("weight", 1)
            acc[t["rater"]][0] += w * t["correct"]
            acc[t["rater"]][1] += w
            completed[t["rater"]] += not t.get("given_away")
    return {r: (c, n) for r, (c, n) in acc.items() if completed[r] >= min_trials}


def _rates(d: Mapping[str, tuple[float, float]], raters: Sequence[str] | None = None) -> list[float]:
    return [d[r][0] / d[r][1] for r in (sorted(d) if raters is None else raters)]


def paired_arms(trials, group, task, a, b, *, drop_dodge=False, min_trials=MIN_TRIALS) -> tuple[list[float], list[float]]:
    """Per-rater accuracies on arms a and b for the raters with enough trials in both, in the same rater order."""
    da = rater_acc(trials, group=group, task=task, arm=a, min_trials=min_trials, drop_dodge=drop_dodge)
    db = rater_acc(trials, group=group, task=task, arm=b, min_trials=min_trials, drop_dodge=drop_dodge)
    both = sorted(set(da) & set(db))
    return _rates(da, both), _rates(db, both)


def h1(trials, *, drop_dodge: bool = False, min_trials: int = MIN_TRIALS) -> dict:
    a0, a3 = paired_arms(trials, "grantee", "style", "A0", "A3", drop_dodge=drop_dodge, min_trials=min_trials)
    r = paired_t(a0, a3, "greater")
    return {"raters": len(a0), "accuracy_A0": sum(a0) / len(a0) if a0 else None, "accuracy_A3": sum(a3) / len(a3) if a3 else None,
            "mean_difference_A0_minus_A3": r["mean"], "ci95_two_sided": r["ci"], "t": r["t"], "df": r["df"], "p_one_sided": r["p"],
            "falsified": r["p"] is None or r["mean"] <= 0 or r["p"] >= ALPHA, **({"reason": r["reason"]} if r["p"] is None else {}), "note": "unadjusted; falsified at the unadjusted level here, Holm over the primary family decides"}


def with_minimum(res: dict) -> dict:
    """The registered H1 only: with too few Grantees the figures stay and p is 1 (Amendment 2k item 5)."""
    if res["raters"] >= H1_MIN_GRANTEES:
        return res
    rule = (f"H1 needs at least {H1_MIN_GRANTEES} Grantees with {MIN_TRIALS} completed trials in both A0 and A3, "
            f"and this run has {res['raters']}: p = 1")
    return {k: v for k, v in res.items() if k != "reason"} | {"p_one_sided": 1.0, "falsified": True, "rule": rule}


def h1b(trials, *, min_trials: int = MIN_TRIALS) -> dict:
    acc = _rates(rater_acc(trials, group="grantee", task="style", arm="A3", min_trials=min_trials))
    return {"raters": len(acc)} | tost(acc)


def h4(trials, *, min_pairs: int = H4_MIN_PAIRS) -> dict:
    per_stratum: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_rater: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    raters_in: dict[str, set] = defaultdict(set)
    for t in trials:
        if t["task"] == "h4":
            per_stratum[t["stratum"]][0] += t["pref_a3"]
            per_stratum[t["stratum"]][1] += 1
            per_rater[t["rater"]][0] += t["pref_a3"]
            per_rater[t["rater"]][1] += 1
            raters_in[t["stratum"]].add(t["rater"])
    strata = {s: {"pairs": n, "raters": len(raters_in[s]), "share_A3": k / n, "p_one_sided": mcnemar_one_sided(k, n - k),
                  "ci95_two_sided": list(wilson(k, n))} for s, (k, n) in sorted(per_stratum.items())}
    shares = [k / n for k, n in per_rater.values() if n >= min_pairs]
    pooled = one_sample_t(shares, 0.5, "greater")
    out = {"raters": len(shares), "share_A3": pooled["mean"], "ci95_two_sided": pooled["ci"], "p_one_sided": pooled["p"]}
    return {"strata": strata, "pooled": out | ({"reason": pooled["reason"]} if pooled["p"] is None else {})}


def h1t(trials, *, min_trials: int = TOPIC_MIN_TRIALS) -> dict:
    """Amendment 1f item 2: H1 on the Owner's own writing (`style_topic`), Grantees and strangers together, one-sided, secondary.
    Its trials have a task of their own, so no other figure sees them."""
    acc = {arm: {g: rater_acc(trials, group=g, task="topic", arm=arm, min_trials=min_trials) for g in ("grantee", "stranger")} for arm in ("A0", "A3")}
    both = {arm: acc[arm]["grantee"] | acc[arm]["stranger"] for arm in acc}
    raters = sorted(set(both["A0"]) & set(both["A3"]))
    rate = lambda arm, ids: [both[arm][x][0] / both[arm][x][1] for x in ids]  # noqa: E731
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    r = paired_t(rate("A0", raters), rate("A3", raters), "greater")
    groups = {}
    for g in ("grantee", "stranger"):
        ids = [x for x in raters if x in acc["A0"][g]]
        groups[g] = {"raters": len(ids), "accuracy_A0": mean(rate("A0", ids)), "accuracy_A3": mean(rate("A3", ids))}
    return {"raters": len(raters), "accuracy_A0": mean(rate("A0", raters)), "accuracy_A3": mean(rate("A3", raters)),
            "mean_difference_A0_minus_A3": r["mean"], "ci95_two_sided": r["ci"], "t": r["t"], "df": r["df"], "p_one_sided": r["p"],
            "min_trials": min_trials, "groups": groups,
            **({"reason": r["reason"] if any(t["task"] == "topic" for t in trials) else "not run: no topic trial was rated"} if r["p"] is None else {})}


def h1t_not_recognised(trials) -> dict:
    """Amendment 2g: H1t on the topic trials whose rater had not seen either text before; 'yes', 'unsure' and unanswered are left
    out. A sensitivity result: it is in no family and never replaces H1t. `answers` counts every topic trial by arm and answer."""
    topic = [t for t in trials if t["task"] == "topic"]
    answers = {arm: {s or "unanswered": sum(t["arm"] == arm and t["seen"] == s for t in topic) for s in (*SEEN, None)} for arm in ("A0", "A3")}
    new = [t for t in topic if t["seen"] == "no"]
    out = h1t(new)
    if topic and not new:
        out["reason"] = "not run: no topic trial was answered no"
    return out | {"answers": answers}


def h4_own_writing(trials) -> dict:
    """H4's own-writing stratum (A3 against A2 on topic items): reported beside H1t, never pooled with H4's other strata."""
    mine = [t for t in trials if t["task"] == "topic_h4"]
    k, n = sum(t["pref_a3"] for t in mine), len(mine)
    return {"pairs": n, "raters": len({t["rater"] for t in mine}), "share_A3": k / n if n else None,
            "ci95_two_sided": list(wilson(k, n)) if n else None,
            "p_one_sided": mcnemar_one_sided(k, n - k) if n else None}


def h7(trials, *, min_trials: int = MIN_TRIALS) -> dict:
    o, a3 = paired_arms(trials, "grantee", "style", "A3o", "A3", min_trials=min_trials)
    r = paired_t(o, a3)
    return {"raters": len(o), "accuracy_A3o": r["mean"] + sum(a3) / len(a3) if o else None, "accuracy_A3": sum(a3) / len(a3) if a3 else None,
            "mean_difference_A3o_minus_A3": r["mean"], "ci95": r["ci"], "t": r["t"], "p_two_sided": r["p"],
            **({"reason": r["reason"]} if r["p"] is None else {})}


def h8(trials, *, min_trials: int = MIN_TRIALS) -> dict:
    out = {}
    for arm in ("A0", "A3"):
        s = _rates(rater_acc(trials, group="stranger", task="opinion", arm=arm, min_trials=min_trials))
        g = _rates(rater_acc(trials, group="grantee", task="opinion", arm=arm, min_trials=min_trials))
        vs50 = one_sample_t(s, 0.5)
        vsg = welch_t(s, g)
        reason = None
        if len(s) < H8_MIN_STRANGERS:
            reason = f"not run: H8 needs at least {H8_MIN_STRANGERS} strangers, this arm has {len(s)}"
            vs50, vsg = vs50 | {"p": None}, vsg | {"p": None}
        out[arm] = {"strangers": len(s), "grantees": len(g), "stranger_accuracy": vs50["mean"], "stranger_ci95": vs50["ci"], "p_vs_chance_two_sided": vs50["p"],
                    "share_strangers_below_half": (sum(x < 0.5 for x in s) / len(s)) if s else None,
                    "grantee_accuracy": sum(g) / len(g) if g else None, "difference_strangers_minus_grantees": vsg["difference"],
                    "difference_ci95": vsg["ci"], "p_vs_grantees_two_sided": vsg["p"]}
        if reason := reason or vs50.get("reason") or vsg.get("reason"):
            out[arm]["reason"] = reason
    return out


def confidence(trials, *, min_trials: int = MIN_TRIALS) -> dict:
    def per_rater(arm):
        by: dict[str, list[tuple[float, bool]]] = defaultdict(list)
        for t in shown(trials):
            if t["group"] == "grantee" and t["task"] == "style" and t["arm"] == arm:
                by[t["rater"]].append(((1 if t["choice"] == "left" else -1) * t["confidence"], t["real_side"] == "left"))
        return {r: auc([s for s, p in v if p], [s for s, p in v if not p]) for r, v in by.items() if len(v) >= min_trials}
    a0, a3 = per_rater("A0"), per_rater("A3")
    both = sorted(r for r in set(a0) & set(a3) if a0[r] is not None and a3[r] is not None)
    r = paired_t([a0[x] for x in both], [a3[x] for x in both])
    conf = {k: [t["confidence"] for t in shown(trials) if t["group"] == "grantee" and t["task"] == "style" and t["correct"] is k] for k in (True, False)}
    return {"raters": len(both), "auc_A0": sum(a0[x] for x in both) / len(both) if both else None, "auc_A3": sum(a3[x] for x in both) / len(both) if both else None,
            "mean_difference_A0_minus_A3": r["mean"], "ci95": r["ci"], "p_two_sided": r["p"], **({"reason": r["reason"]} if r["p"] is None else {}),
            "mean_confidence_correct": sum(conf[True]) / len(conf[True]) if conf[True] else None,
            "mean_confidence_incorrect": sum(conf[False]) / len(conf[False]) if conf[False] else None}


def ranking(pools, *, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED, min_pools: int = MIN_TRIALS) -> dict:
    """Share of pools where the real answer is ranked first, per group, with a bootstrap resampling raters and prompts; mean rank per option kind."""
    out: dict = {"groups": {}}
    ranks: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))  # rater -> kind -> ranks
    cells: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))  # group -> rater -> item -> 1 if real first
    groups: dict[str, str] = {}
    for p in pools:
        kinds = [p["options"][o] for o in p["ranking"]]
        for pos, kind in enumerate(kinds, start=1):
            ranks[p["rater"]][kind].append(pos)
        cells[p["group"]][p["rater"]][p["item_id"]] = int(kinds[0] == "real")
        groups[p["rater"]] = p["group"]
    for g, by_rater in sorted(cells.items()):
        raters = sorted(by_rater)
        prompts = sorted({i for v in by_rater.values() for i in v})
        n = sum(len(v) for v in by_rater.values())
        share = sum(sum(v.values()) for v in by_rater.values()) / n
        rng, boots = random.Random(seed), []
        for _ in range(reps):
            rs = [raters[rng.randrange(len(raters))] for _ in raters]
            ps = [prompts[rng.randrange(len(prompts))] for _ in prompts]
            vals = [by_rater[r][i] for r in rs for i in ps if i in by_rater[r]]
            if vals:
                boots.append(sum(vals) / len(vals))
        boots.sort()
        out["groups"][g] = {"raters": len(raters), "pools_ranked": n, "share_real_first": share, "chance": 0.25,
                            "bootstrap_ci95": [boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, math.ceil(0.975 * len(boots)) - 1)]] if boots else None,
                            "reps": reps, "seed": seed}
        out["groups"][g] |= _mean_ranks({r: ranks[r] for r in raters}, min_pools)
    return out | _mean_ranks(ranks, min_pools)


def _mean_ranks(ranks: Mapping[str, Mapping[str, list[int]]], min_pools: int) -> dict:
    """The mean rank per option kind over `ranks`' raters, and the A0 minus A3 contrast paired by rater."""
    mean_rank = {k: [sum(v[k]) / len(v[k]) for v in ranks.values() if v.get(k)] for k in ("real", "A0", "A2", "A3")}
    ok = sorted(r for r, v in ranks.items() if len(v.get("A0", [])) >= min_pools and len(v.get("A3", [])) >= min_pools)
    c = paired_t([sum(ranks[r]["A0"]) / len(ranks[r]["A0"]) for r in ok], [sum(ranks[r]["A3"]) / len(ranks[r]["A3"]) for r in ok])
    contrast = {"raters": len(ok), "mean_difference": c["mean"], "ci95": c["ci"], "p_two_sided": c["p"]}
    if c["p"] is None:
        contrast["reason"] = c["reason"]
    return {"mean_rank": {k: (sum(v) / len(v) if v else None) for k, v in mean_rank.items()}, "contrast_A0_minus_A3_mean_rank": contrast}


COVARIATES = ("texting_frequency", "ai_familiarity")


def _midranks(xs: Sequence[float]) -> list[float]:
    order = sorted(xs)
    return [order.index(x) + (order.count(x) + 1) / 2 for x in xs]


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Pearson's r of the mid-ranks; None with fewer than 3 pairs or no spread on a side."""
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return correlation(_midranks(x), _midranks(y))


def covariate_correlations(trials, answers: Mapping[str, Mapping[str, int]], *, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED,
                           min_trials: int = MIN_TRIALS) -> dict:
    """Exploratory (Amendment 1 item 3): per task and arm, Spearman of each covariate with per-rater accuracy, with a bootstrap CI over raters."""
    out: dict = {}
    for task, arm in sorted({(t["task"], t["arm"]) for t in trials if t["task"] in ("style", "opinion")}):
        by_group = {g: rater_acc(trials, group=g, task=task, arm=arm, min_trials=min_trials) for g in ("grantee", "stranger")}
        for group, acc in (("all", by_group["grantee"] | by_group["stranger"]), *by_group.items()):
            raters = sorted(set(acc) & set(answers))
            if not raters:
                continue
            cell = out.setdefault(f"{group}/{task}/{arm}", {})
            for name in COVARIATES:
                pairs = [(answers[r][name], acc[r][0] / acc[r][1]) for r in raters]
                rho = spearman(*zip(*pairs, strict=True))
                rng, boots = random.Random(seed), []
                for _ in range(reps if rho is not None else 0):
                    sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
                    value = spearman(*zip(*sample, strict=True))
                    if value is not None:
                        boots.append(value)
                boots.sort()
                ci = [boots[int(0.025 * len(boots))], boots[math.ceil(0.975 * len(boots)) - 1]] if boots else None
                cell[name] = {"raters": len(raters), "spearman": rho, "bootstrap_ci95": ci}
    return out


def read_covariates(data: bytes) -> dict[str, dict[str, int]]:
    """{rater: its two answers} from the file `rating_site export --covariates-out` writes."""
    out: dict[str, dict[str, int]] = {}
    for no, r in enumerate(_jsonl(data, "covariates"), start=1):
        rid = r.get("rater_id")
        if not isinstance(rid, str) or rid in out or any(type(r.get(n)) is not int or not 1 <= r[n] <= 7 for n in COVARIATES):
            raise RatingScoreError(f"covariates line {no}: need a new rater_id and both answers, 1 to 7")
        out[rid] = {n: r[n] for n in COVARIATES}
    return out


def read_lookups(data: bytes) -> dict[str, int]:
    """How many raters answered the closing question (Amendment 2g), and how many of them said they looked the study up."""
    said = [r.get("looked_up") for r in _jsonl(data, "covariates")]
    if any(s is not None and not isinstance(s, bool) for s in said):
        raise RatingScoreError("covariates: looked_up must be true, false or null")
    return {"answered": sum(s is not None for s in said), "looked_up": sum(s is True for s in said), "unanswered": sum(s is None for s in said)}


def read_remembered(data: bytes) -> dict[str, str]:
    """{rater: answer} for those who answered how often they remembered the real reply."""
    said = {r.get("rater_id"): r.get("remembered") for r in _jsonl(data, "covariates")}
    if any(s is not None and s not in REMEMBERED for s in said.values()):
        raise RatingScoreError("covariates: remembered must be never, few, half, most or null")
    return {rid: s for rid, s in said.items() if s is not None}


def remembering(trials, said: Mapping[str, str]) -> dict:
    """Amendment 2k item 5: the Grantees' answers, and H1 and H1b again without those who remembered half the time or more.
    Sensitivity results, in no family and with no minimum of raters. A Grantee without an answer stays in."""
    grantees = {t["rater"] for t in trials if t["group"] == "grantee"}
    counts = Counter(said.get(r, "unanswered") for r in grantees)
    kept = [t for t in trials if said.get(t["rater"]) not in REMEMBERING]
    return {"rater_remembered": {a: counts[a] for a in (*REMEMBERED, "unanswered")},
            "H1_without_remembering_raters": h1(kept), "H1b_without_remembering_raters": h1b(kept)}


def main_script(text: str) -> str:
    """The script with the most letters: latin, devanagari or other (a tie goes to the first of these), or none."""
    n = Counter()
    for c in text:
        if c.isalpha():
            name = unicodedata.name(c, "")
            n["latin" if "LATIN" in name else "devanagari" if name.startswith("DEVANAGARI") else "other"] += 1
    return max(("latin", "devanagari", "other"), key=n.__getitem__) if n else "none"


def real_against_reply(replies: Sequence[tuple]) -> dict:
    """Amendment 2k item 5: per arm, without a test, how often the real reply is the longer of the two in characters (a tie counts
    half) and how often the two are in different main scripts. A trial whose texts were taken out (a withdrawn rater) is left out
    and counted. `raters` is the raters whose texts are in the figures."""
    def share(k: float, n: int) -> dict:
        ci = wilson(k, n)
        return {"count": k, "share": k / n if n else None, "ci95": list(ci) if ci else None}

    out = {}
    for arm in sorted({a for _, a, _ in replies}):
        mine = [(rid, pair) for rid, a, pair in replies if a == arm]
        got = [(rid, pair) for rid, pair in mine if pair]
        longer = sum((len(real) > len(reply)) + 0.5 * (len(real) == len(reply)) for _, (real, reply) in got)
        differ = sum(main_script(real) != main_script(reply) for _, (real, reply) in got)
        out[arm] = {"trials": len(got), "raters": len({rid for rid, _ in got}), "texts_taken_out": len(mine) - len(got),
                    "real_longer": share(longer, len(got)), "different_scripts": share(differ, len(got))}
    return out


def descriptive(trials, *, min_trials: int = MIN_TRIALS) -> dict:
    """Per group, task and arm: the rater-level accuracy with its t interval (arms not in any hypothesis, A0o, included), d' and the share of left choices."""
    out: dict = {}
    for group in ("grantee", "stranger"):
        for task in ("style", "opinion"):
            for arm in sorted({t["arm"] for t in trials if t["group"] == group and t["task"] == task}):
                d = rater_acc(trials, group=group, task=task, arm=arm, min_trials=min_trials)
                if not d:
                    continue
                r = one_sample_t(_rates(d), 0.5, "two-sided")
                left = [t["choice"] == "left" for t in shown(trials) if t["group"] == group and t["task"] == task and t["arm"] == arm and t["rater"] in d]
                out[f"{group}/{task}/{arm}"] = {"raters": len(d), "trials": sum(n for _, n in d.values()), "accuracy": r["mean"], "ci95": r["ci"],
                                                "mean_dprime": sum(dprime(c, n) for c, n in d.values()) / len(d), "share_left_choices": sum(left) / len(left)}
    a0o, a3 = paired_arms(trials, "grantee", "style", "A0o", "A3", min_trials=min_trials)
    r = paired_t(a0o, a3)
    out["A0o_descriptive"] = {"note": "Claude with the bio (Amendment 1q): descriptive, no test, in no hypothesis or family", "raters": len(a0o),
                              "detection_A0o": sum(a0o) / len(a0o) if a0o else None, "difference_A0o_minus_A3": r["mean"], "difference_ci95": r["ci"]}
    return out


def rater_checks(trials: Sequence[Mapping], assigned: Sequence[Sequence[str]], *, min_trials: int = MIN_TRIALS) -> dict:
    """Per group/task/arm (preregistration §5, manipulation checks), over the raters the key assigned a trial of it: how many completed
    fewer than the minimum, and the minimum, median and maximum of the raters' shares of "left" choices. No rater is named."""
    out = {}
    for group, task, arm_ in sorted({tuple(a[:3]) for a in assigned}):
        raters = [a[3] for a in assigned if tuple(a[:3]) == (group, task, arm_)]
        done = {r: [t["choice"] == "left" for t in shown(trials) if (t["rater"], t["group"], t["task"], t["arm"]) == (r, group, task, arm_)] for r in raters}
        need = TOPIC_MIN_TRIALS if task == "topic" else min_trials
        shares = [sum(v) / len(v) for v in done.values() if v]
        out[f"{group}/{task}/{arm_}"] = {
            "raters": len(raters), "raters_below_min_trials": sum(len(v) < need for v in done.values()), "min_trials": need,
            "trials": sum(len(v) for v in done.values()),
            "left_share": {"raters": len(shares), "min": min(shares), "median": median(shares), "max": max(shares)} if shares else None}
    return out


def h1_cells(trials: Sequence[Mapping], name, *, min_trials: int = TOPIC_MIN_TRIALS) -> dict:
    """Descriptive: H1's per-rater accuracies (Grantees, style trials; A0, A3 and their difference, t intervals) in each cell `name(trial)`, over
    raters with at least `min_trials` completed trials per arm there (H1's 20 would empty every cell)."""
    def arms(rows):
        return paired_arms(rows, "grantee", "style", "A0", "A3", min_trials=min_trials)

    def people(rows):
        return sorted(set(rater_acc(rows, group="grantee", task="style", arm="A0", min_trials=min_trials))
                      & set(rater_acc(rows, group="grantee", task="style", arm="A3", min_trials=min_trials)))

    def figures(rows):
        a0, a3 = arms(rows)
        out = {"raters": len(a0)}
        for key, xs in (("A0", a0), ("A3", a3), ("A0_minus_A3", [x - y for x, y in zip(a0, a3, strict=True)])):
            r = one_sample_t(xs)
            out[key] = {"estimate": r["mean"], "ci95": r["ci"]}
        return out

    mine = [t for t in trials if t["group"] == "grantee" and t["task"] == "style" and t["arm"] in ("A0", "A3")]
    return breakdown(mine, name, people, figures, unit="raters") | {"min_trials": min_trials}


def h4_cells(trials: Sequence[Mapping], name) -> dict:
    """Descriptive: H4's share of pairs won by A3 (Wilson, as per stratum) in each cell `name(trial)`."""
    def figures(rows):
        k, n = sum(t["pref_a3"] for t in rows), len(rows)
        return {"pairs": n, "raters": len({t["rater"] for t in rows}), "share_A3": k / n, "ci95": list(wilson(k, n))}

    return breakdown([t for t in trials if t["task"] == "h4"], name, lambda rows: {t["rater"] for t in rows}, figures, unit="raters")


def by_pool(joined: Mapping, manifest: Path, sha256: str) -> dict:
    """The style-pool blocks: the key's style and H4 items joined by item id to the frozen manifest the key was built from."""
    items, sha = items_of(manifest, sha256)
    if joined["header"].get("provenance", {}).get("inputs_sha256", {}).get("manifest") != sha:
        raise RatingScoreError("the key was not built from this manifest")
    if any(t["item"] not in items for t in joined["trials"] if t["task"] in ("style", "h4")):
        raise RatingScoreError("a rated item of the key is not an item of the manifest")
    pool = lambda t: items[t["item"]].pool  # noqa: E731
    return {"H1": h1_cells(joined["trials"], pool), "H4": h4_cells(joined["trials"], pool)}


def h1_without_flagged(joined: Mapping, path: Path, expect_sha256: str, manifest: Path, manifest_sha256: str) -> dict:
    """H1 as registered on the trials whose item was not flagged. `by_pool` has checked that the key was built from this manifest."""
    flagged = flagged_ids(path, expect_sha256, items_of(manifest, manifest_sha256)[0])
    mine = [t for t in joined["trials"] if t["group"] == "grantee" and t["task"] == "style" and t["arm"] in ("A0", "A3")]
    left = Counter(t["arm"] for t in mine if t["item"] in flagged)
    return h1([t for t in mine if t["item"] not in flagged]) | {
        "flagged_items": len(flagged), "flagged_ids_sha256": expect_sha256, "trials_left_out": {a: left[a] for a in ("A0", "A3")}}


def analyse(joined: Mapping, *, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED, min_trials: int = MIN_TRIALS) -> dict:
    trials = joined["trials"]
    pools = [p | {"rater": p["rater_id"]} for p in joined["pools"]]
    res1, res1b, res4, res7, res8 = with_minimum(h1(trials, min_trials=min_trials)), h1b(trials, min_trials=min_trials), h4(trials), h7(trials, min_trials=min_trials), h8(trials, min_trials=min_trials)
    conf, rank = confidence(trials, min_trials=min_trials), ranking(pools, reps=reps, seed=seed, min_pools=min_trials)
    strata = joined.get("h4_strata", sorted(res4["strata"]))
    tested = {"H1b": (res1b["p"], res1b.get("reason")), "H4:pooled": (res4["pooled"]["p_one_sided"], res4["pooled"].get("reason")),
              "H7": (res7["p_two_sided"], res7.get("reason")), "confidence_AUC": (conf["p_two_sided"], conf.get("reason")),
              "ranking_mean_rank": (rank["contrast_A0_minus_A3_mean_rank"]["p_two_sided"], rank["contrast_A0_minus_A3_mean_rank"].get("reason"))}
    tested |= {f"H4:{s}": (res4["strata"].get(s, {}).get("p_one_sided"), "not run: no rated pair") for s in strata}
    tested |= {f"H8:{a}:{k}": (res8[a][f"p_vs_{k}_two_sided"], res8[a].get("reason")) for a in res8 for k in ("chance", "grantees")}
    res1t, own = h1t(trials), h4_own_writing(trials)
    tested["H1t"] = (res1t["p_one_sided"], res1t.get("reason"))  # Amendment 1f; the own-writing stratum of H4 is reported with it
    if "own_writing" in strata:
        tested["H4:own_writing"] = (own["p_one_sided"], "not run: no rated pair")
    return {"key_sha256": joined["key_sha256"], "seed_of_sides_and_order": joined["header"].get("seed"), "raters_in_key": joined["raters_in_key"],
            "ratings": {"trials_rated": len(shown(trials)), "pools_ranked": len(pools), "raters_with_ratings": len({t["rater"] for t in trials} | {p["rater"] for p in pools})},
            "raters_by_group": {g: {"in_key": joined["raters_in_key_by_group"].get(g, 0),
                                    "with_ratings": len({t["rater"] for t in (*trials, *pools) if t["group"] == g})} for g in ("grantee", "stranger")},
            "min_trials": min_trials, "H1": res1, "H1_shown_trials_only_sensitivity": h1(shown(trials), min_trials=min_trials),
            "H1b_shown_trials_only_sensitivity": h1b(shown(trials), min_trials=min_trials),
            "H1_baseline_given_away_left_out_sensitivity": h1([t for t in trials if not (t.get("given_away") and t["arm"] == "A0")], min_trials=min_trials),
            "given_away_trials": dict(Counter(f"{t['group']}/{t['task']}/{t['arm']}" for t in trials if t.get("given_away"))),
            "H1_no_dodge_sensitivity": h1(trials, drop_dodge=True, min_trials=min_trials), "H1b": res1b, "H4": res4, "H7": res7, "H8": res8, "H1t": res1t,
            "H1t_not_recognised_sensitivity": h1t_not_recognised(trials), "H4_own_writing": own,
            "confidence": conf, "ranking": rank, "descriptive": descriptive(trials, min_trials=min_trials),
            "rater_checks": rater_checks(trials, joined.get("assigned", ()), min_trials=min_trials),
            "h4_strata": strata, "real_against_reply_descriptive": real_against_reply(joined.get("real_and_reply", ())),
            "by_relationship_class_descriptive": {"H1": h1_cells(trials, lambda t: t["stratum"] or "unknown")},
            "primary_family_input": {"H1": res1["p_one_sided"]} if res1["p_one_sided"] is not None else {},
            "primary_family_not_run": {"H1": res1["reason"]} if res1["p_one_sided"] is None else {},
            "primary_family_note": "apply `holm --family primary` with H1 and the p-values of H2a, H3a and H5; a member not given counts as p = 1, not run",
            "secondary_family_input": {k: p for k, (p, _) in tested.items() if p is not None},
            "secondary_family_not_run": {k: why or "not computable" for k, (p, why) in tested.items() if p is None},
            "secondary_family_note": "the secondary family also holds H2b, H3b, H5b, H6a, H6b; pass every other scorer's p-value to "
                                     "`holm --family secondary --rating-report <this report>`"}


def holm_family(p: Mapping[str, float], family: str, h4_strata: Sequence[str] = ()) -> dict:
    """Holm step-down over one whole registered family (`decisions.PRIMARY_FAMILY`, `SECONDARY_FAMILY` plus `H4:<stratum>`, or the
    elicitation `FAMILY`): a member not given enters at p = 1 and is listed in `not_run`; a name that is not a member is refused."""
    members = {"primary": PRIMARY_FAMILY, "secondary": SECONDARY_FAMILY + tuple(f"H4:{s}" for s in h4_strata), "elicitation": FAMILY}[family]
    unknown = sorted(set(p) - set(members))
    if unknown:
        raise RatingScoreError(f"{', '.join(unknown)}: not a member of the {family} family ({', '.join(members)})")
    if any(not 0 <= v <= 1 for v in p.values()):
        raise RatingScoreError("need p-values in [0, 1]")
    full = {m: p.get(m, 1.0) for m in members}
    adj = holm(full)
    # the level Holm's step gives each member, in the step-down order: H2a's bound is reported at 1 - its level (Amendment 1c item 5)
    level = {k: ALPHA / (len(full) - i) for i, k in enumerate(sorted(full, key=lambda k: (full[k], k)))}
    return {"family": family, "m": len(full), "level": dict(sorted(level.items())), "unadjusted": dict(sorted(full.items())), "not_run": sorted(set(members) - set(p)),
            "adjusted": dict(sorted(adj.items())), "reject_at_0.05": sorted(k for k, v in adj.items() if v < ALPHA)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.rating_score", description="Score the rating trials (H1, H1b, H4, H7, H8, confidence, ranking)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="the registered tests from the trial files, the key and the ratings")
    s.add_argument("--trials", type=Path, action="append", required=True)
    s.add_argument("--key", type=Path, required=True)
    s.add_argument("--ratings", type=Path, required=True)
    s.add_argument("--covariates", type=Path, help="covariates.jsonl of `rating_site export`: adds the exploratory correlations")
    s.add_argument("--manifest", type=Path, help="the frozen manifest the key was built from: adds the descriptive per-style-pool blocks")
    s.add_argument("--expect-sha256", help="its published sha256")
    s.add_argument("--flagged-items", type=Path, help="overlap_flagged_items.txt of the training export: adds H1 without those items (needs --manifest)")
    s.add_argument("--expect-flagged-sha256", help="the export report's flagged_ids_sha256")
    s.add_argument("--report-out", type=Path, required=True)
    s.add_argument("--reps", type=int, default=BOOTSTRAP_REPS)
    s.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    h = sub.add_parser("holm", help="Holm-adjust the p-values of one family")
    h.add_argument("--family", choices=("primary", "secondary", "elicitation"), required=True)
    h.add_argument("--p", action="append", default=[], metavar="NAME=VALUE", help="a member that ran; one not given counts as p = 1")
    h.add_argument("--rating-report", type=Path, help="secondary family: the rating report, which names H4's strata")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "holm":
            pv = {}
            for spec in args.p:
                name, sep, val = spec.partition("=")
                if not sep or name in pv:
                    raise RatingScoreError(f"--p takes NAME=VALUE once per name, got {spec!r}")
                pv[name] = float(val)
            strata = ()
            if args.family == "secondary":
                if args.rating_report is None:
                    raise RatingScoreError("the secondary family holds H4 per stratum: give --rating-report, the report that names the strata")
                strata = json.loads(args.rating_report.read_text(encoding="utf-8"))["h4_strata"]
            report = holm_family(pv, args.family, strata)
        else:
            key = args.key.read_bytes()
            ratings = args.ratings.read_bytes()
            files = [p.read_bytes() for p in args.trials]
            joined = join(files, key, ratings)
            report = analyse(joined, reps=args.reps, seed=args.seed)
            if (args.manifest is None) != (args.expect_sha256 is None):
                raise RatingScoreError("--manifest and --expect-sha256 go together")
            if args.manifest is not None:
                report["by_style_pool_descriptive"] = by_pool(joined, args.manifest, args.expect_sha256)
            if (args.flagged_items is None) != (args.expect_flagged_sha256 is None):
                raise RatingScoreError("--flagged-items and --expect-flagged-sha256 go together")
            if args.flagged_items is not None:
                if args.manifest is None:
                    raise RatingScoreError("--flagged-items needs --manifest and --expect-sha256: the flagged ids are its items'")
                report["H1_without_flagged_items_sensitivity"] = h1_without_flagged(joined, args.flagged_items, args.expect_flagged_sha256,
                                                                                    args.manifest, args.expect_sha256)
            if args.covariates:
                data = args.covariates.read_bytes()
                report |= {"covariate_correlations_exploratory": covariate_correlations(joined["trials"], read_covariates(data), reps=args.reps, seed=args.seed),
                           "rater_lookups": read_lookups(data), "covariates_sha256": sha256_bytes(data)}
                report |= remembering(joined["trials"], read_remembered(data))
            report |= {"ratings_sha256": sha256_bytes(ratings), "trial_files_sha256": sorted(sha256_bytes(f) for f in files), "code_version": code_version_now()}
            write_private(args.report_out, (json.dumps(report, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    except (RatingScoreError, PublicRepoError, FileExistsError, OSError, ValueError, KeyError, FreezeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
