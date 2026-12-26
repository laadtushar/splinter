"""Score the decision arms on the held-out vignette bank (pre-registration Amendment 1g, items 9 and 10).

  python -m splinter.eval.decisions seal --replies E0=e0.jsonl --replies E3=e3.jsonl ... --out seal.json
      [--h6a-baseline E0 --h6a-best B1|B2 --h6-items stable|w1|w2]   (required when a B arm is sealed)
  python -m splinter.eval.decisions score --seal seal.json --items items.jsonl --answers answers.jsonl \
      --replies E0=e0.jsonl --replies E3=e3.jsonl ... --report-out report.json [--seed 20261220] [--h10a-report probes.json]

**Blind join.** Replays read the items and never the answers. `seal` records each reply file's sha256 before the
answers file is opened; `score` re-hashes every reply file and refuses to read the answers if one differs, or if an
arm was added after sealing. The seal file's own sha256 goes in the report.

**Inputs** (JSON Lines, private; refused nowhere, since they are only read):
  * items: {id, probe: {type}, contrast_seen: bool, riskier_option: "A"|"B"|"neither"}; other fields (the scenario
    and options) are ignored, so the held-out bank file itself can be passed.
  * answers: {id, w1: "A"|"B", w2: "A"|"B"}, the Owner's two waves.
  * replies, one file per arm: {id, choice: "A"|"B"|null, p_a?: float, samples?: ["A"|"B"|null, ...], text?: str}.
    `choice` null is a reply that broke the requested format, scored as not agreeing. `p_a` is the probability the
    model puts on option A averaged over both option orders (laptop arms only). `samples` are extra replies for
    the self-agreement measure. `text` is the raw reply, for the repetition diagnostic.

**Registered tests** (the elicitation family, Holm-adjusted on its own at .05):
  * H9  E3 > E0, H9a E3 > Clen: exact one-sided McNemar on the stable items (the Owner chose the same option in
    both waves). Passed when the Holm-adjusted p < .05 and the difference is > 0.
  * H10 W1 > E3, one-sided: H10 is *falsified* when W1 is significantly better.
  * H10a W1 gives an answer more often than E3 on the absence probes (Amendment 1g item 9): exact one-sided McNemar on the
    items both arms were asked, "gives an answer" = the Owner's label CORRECT or WRONG (Amendment 1h item 5; ABSTAIN and
    UNSURE are not an answer). Its counts come from `python -m splinter.eval.probes score` (the probes' own blind sheet
    and key), passed as `--h10a-report`; the p is recomputed here from those counts, never read. Without that report, or
    when it is unscored (an arm or its labels missing), H10a stays in the family with p = 1 and says why, which can only make
    the others' adjusted p larger.
  An arm the tests need that has no reply file leaves its hypothesis unscored, with the same p = 1.

**H5** (§1, §5 "Decisions", decision D2; primary family). The arm is E0. Its statistic is the mean over the held-out vignettes of
its agreement with the Owner's wave-1 and wave-2 answers (0, 1/2 or 1; a missing or malformed reply agrees with neither), divided by
the Owner's retest agreement (the share of stable items). Its one-sided 95% lower bound is a studentised bootstrap over vignettes, and
`p_one_sided` is the same bootstrap inverted at .75, so p < a exactly when the bound at 1 - a is above .75 (Amendment 2b; the choice
among bootstraps was made on `preregistration/power_h5.py`'s simulation). Since Amendment 2k two conditions stand beside it
(`h5_with_conditions`): the p that enters the family is the larger of that one (`p_bootstrap`) and H5b's, and a retest agreement below
.75 makes H5 not interpretable (p = 1). H5 passes when its Holm-adjusted p is below .05:
`rating_score holm --family primary` with the report's `primary_family_input`. The bootstrap has its own registered seed and size,
so `--seed` does not move it. Items are the only blocks: the items file carries no contrast identifier.

**Coverage.** A held-out item with no reply in an arm's file counts as disagreement. Each arm's `coverage` is reported, and the run
is refused when an arm is below `MIN_COVERAGE`.

**H5b** (§2 and §5; secondary family). "The Twin" is E0 (H5's Twin, Amendment 1g item 7). On the stable items: E0 against A0 (the base
model with the sealed bio) and E0 against the majority class, each an exact one-sided McNemar. The majority class always answers the
letter the Owner chose more often on those same items, so it is computed from the test answers themselves, which favours it; a tie takes A.
H5b holds only if E0 beats both, so its p is the larger of the two (an intersection-union test). It goes into `secondary_family_input`;
without E0's or A0's reply file it is unscored there at p = 1, except in a report of the B arms without A0, which leaves it out.

**H6a and H6b** (§2 and §5; the *secondary* family, not this file's elicitation family). Amendment 1t registers the baseline (E0),
the "best" non-weight adapter (B1) and the items (stable), and no other value is accepted. They are still given to `seal`, so the
seal records them before the answers are opened: `--h6a-baseline E0 --h6a-best B1 --h6-items stable`.
  * H6a B1 > E0: exact one-sided McNemar; `difference_at_least_5pp` says whether the registered 5 points are met.
  * H6b B3 > B1, one-sided: H6b is *falsified* when B3 is significantly better.
  Their raw p-values are in `secondary_family_input`; the decision needs the Holm step over the whole secondary family
  (`python -m splinter.eval.rating_score holm --family secondary`). An unscored one (an arm did not run) goes in at p = 1 and is
  listed in `secondary_family_not_run`.

**The sensitivity run without the flagged held-out items** (Amendment 1g item 11): `--drop-flagged IDS` (one item id per line, as
`eval.leak_audit` writes it; an empty file is refused) drops those items from every arm. Its report holds no family input, so it cannot replace the main analysis, which keeps every item.

**Reported without a test:** each arm's accuracy on the stable items and on all items (mean over the two waves);
normalised accuracy (H5's statistic and lower bound); the paired steps E1−E0, E2−E1, E3−E2, W2−E3 and every arm − Cø
with seeded bootstrap 95% intervals; the seen and unseen contrast subsets; the sensitivity run on every item (a
seeded sign-flip permutation test of the paired mean-over-waves differences); the share of riskier choices beside
the Owner's; self-agreement over samples beside the Owner's retest agreement; format-break and repetition shares;
and, where `p_a` is given, the probability on the Owner's option (paired difference with a bootstrap), log loss,
Brier score and a 10-bin calibration error.

The report holds counts, rates and p-values only, never an item id, item text or an answer. Pure functions below;
no scipy (core does not depend on it): the binomial tail is `intervals.binom_cdf`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..private_files import PublicRepoError, read_rows, write_private
from .intervals import binom_cdf, studentised_bootstrap

ALPHA = 0.05
DEFAULT_SEED = 20261220
BOOTSTRAP = 10_000
PERMUTATIONS = 10_000
Z95_ONE_SIDED = 1.6448536269514722
Z95_TWO_SIDED = 1.959963984540054
CHOICES = ("A", "B")
# The three Holm families (preregistration §5, "Multiple comparisons"). Each member list is here and nowhere else.
# "Primary family {H1, H2a, H3a, H5}, familywise alpha .05, m=4."
PRIMARY_FAMILY = ("H1", "H2a", "H3a", "H5")
# "Secondary family {H1b, H2b, H3b, H4 per stratum plus pooled, H5b, H6a, H6b, H7, H8, the confidence AUC contrast, and the ranking share
# ranked first (A3 vs A0 mean rank)}", plus Amendment 1f item 2: "H1t: ... (one-sided, in the secondary Holm family)". H4's strata are
# added from the trial key (`H4:<stratum>`); H8 is its two two-sided contrasts for each of A0 and A3.
SECONDARY_FAMILY = ("H1b", "H1t", "H2b", "H3b", "H4:pooled", "H5b", "H6a", "H6b", "H7", "H8:A0:chance", "H8:A0:grantees", "H8:A3:chance",
                    "H8:A3:grantees", "confidence_AUC", "ranking_mean_rank")
# Amendment 1g item 9: "A new elicitation family {H9, H9a, H10, H10a}, Holm-adjusted on its own at alpha .05"
FAMILY = ("H9", "H9a", "H10", "H10a")
H5_ARM, H5_BAR = "E0", 0.75  # decision D2
MIN_RETEST = 0.75  # below it H5's ratio says little: a coin comes near the bar (Amendment 2k)
MIN_COVERAGE = 0.95  # the smallest share of held-out items an arm may hold a reply to (Amendment 2b)
ARMS = ("E0", "E1", "E2", "E3", "Cø", "Clen", "W1", "W2", "B1", "B2", "B3", "A0")
B_ARMS = ("B1", "B2", "B3")
H6_CHOICES = {"baseline": "E0", "best": "B1", "items": "stable"}  # Amendment 1t, items 1 to 3
H6A_MARGIN = 0.05
TESTS = {  # hypothesis: (better arm, other arm) in the one-sided direction tested
    "H9": ("E3", "E0"),
    "H9a": ("E3", "Clen"),
    "H10": ("W1", "E3"),
}
STEPS = (("E1", "E0"), ("E2", "E1"), ("E3", "E2"), ("W2", "E3"))
H10A_ARMS = "W1 vs E3"
H10A_ABSENT = ("no H10a probe report (`python -m splinter.eval.probes score` on the labelled absence-probe sheet, then "
               "`--h10a-report`): W1 and E3 cannot be compared")


class DecisionsError(ValueError):
    pass


@dataclass(frozen=True)
class Item:
    id: str
    probe: str
    seen: bool
    riskier: str  # "A", "B" or "neither"


@dataclass(frozen=True)
class Answer:
    w1: str
    w2: str

    @property
    def stable(self) -> bool:
        return self.w1 == self.w2


@dataclass(frozen=True)
class Reply:
    choice: str | None
    p_a: float | None = None
    samples: tuple[str | None, ...] = ()
    text: str | None = None


@dataclass
class Bank:
    items: dict[str, Item]
    answers: dict[str, Answer]
    replies: dict[str, dict[str, Reply]] = field(default_factory=dict)  # arm -> id -> reply
    h10a: Mapping | None = None  # the `h10a` block of a probes score report: counts of the paired absence probes
    h6: Mapping | None = None  # the sealed H6 choices: {baseline, best, items}


# ---------------------------------------------------------------- statistics


def mcnemar_one_sided(b: int, c: int) -> float:
    """Exact conditional McNemar, one-sided: b = items only the first arm got right, c = only the second.
    P(X >= b | X ~ Binomial(b + c, 1/2)); 1.0 when there are no discordant items."""
    if b < 0 or c < 0:
        raise DecisionsError("discordant counts must be >= 0")
    n = b + c
    if n == 0 or b == 0:
        return 1.0
    return 1.0 - binom_cdf(b - 1, n, 0.5)


def h10a_test(rep: Mapping | None) -> dict:
    """H10a from the probes report's `h10a` block: W1 (better) vs E3 on the absence probes, exact one-sided McNemar with the p
    recomputed from the discordant counts. Not scored (reason kept) when the block is missing or says it was not scored."""
    if rep is None:
        return {"arms": H10A_ARMS, "scored": False, "reason": H10A_ABSENT}
    if rep.get("scored") is not True:
        return {"arms": H10A_ARMS, "scored": False, "reason": str(rep.get("reason") or "the probe report did not score H10a")}
    b, c, n = (rep.get(k) for k in ("better_only", "other_only", "n"))
    if rep.get("arms") != H10A_ARMS or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (b, c, n)) or b + c > n:
        raise DecisionsError("the H10a probe report is malformed (arms W1 vs E3, and counts n >= better_only + other_only >= 0)")
    return {"arms": H10A_ARMS, "n": n, "better_only": b, "other_only": c, "difference": (b - c) / n if n else math.nan,
            "difference_ci95": difference_ci95({"better_only": b, "other_only": c, "n": n}), "p_one_sided": mcnemar_one_sided(b, c), "items": "absence probes", "answer": "label CORRECT or WRONG"}


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def bootstrap_interval(diffs: Sequence[float], rng: random.Random, reps: int = BOOTSTRAP) -> tuple[float, float]:
    """Percentile 95% interval of the mean of `diffs`, resampling items."""
    n = len(diffs)
    if n == 0:
        return (math.nan, math.nan)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return (means[int(0.025 * reps)], means[min(reps - 1, int(math.ceil(0.975 * reps)) - 1)])


@lru_cache(maxsize=None)
def _difference_ci(better_only: int, other_only: int, n: int) -> tuple[float, float]:
    diffs = [1] * better_only + [-1] * other_only + [0] * (n - better_only - other_only)
    return bootstrap_interval(diffs, random.Random(DEFAULT_SEED), BOOTSTRAP)


def difference_ci95(t: Mapping) -> list[float]:
    """The 95% interval reported beside a paired McNemar comparison (preregistration §5, "no p-value stands alone"; Amendment 1g:
    a bootstrap over items): `bootstrap_interval` over the items' differences (+1, -1 or 0), BOOTSTRAP resamples, DEFAULT_SEED.
    It decides nothing."""
    return list(_difference_ci(t["better_only"], t["other_only"], t["n"]))


def sign_flip_p(diffs: Sequence[float], rng: random.Random, reps: int = PERMUTATIONS) -> float:
    """One-sided paired sign-flip permutation p for mean(diffs) > 0, with the observed arrangement counted."""
    n = len(diffs)
    if n == 0:
        return 1.0
    observed = sum(diffs)
    hits = sum(1 for _ in range(reps) if sum(d if rng.random() < 0.5 else -d for d in diffs) >= observed - 1e-12)
    return (hits + 1) / (reps + 1)


def normalised_accuracy(pairs: Sequence[tuple[float, int]], *, reps: int = BOOTSTRAP, seed: int = DEFAULT_SEED, alpha: float = ALPHA,
                        bar: float = H5_BAR) -> dict:
    """H5's statistic over `pairs`, one (mean agreement with the two waves, 1 if stable else 0) per vignette: sum of agreements over
    the number of stable items. A studentised bootstrap over vignettes gives the one-sided lower bound at 1 - alpha and, inverted,
    the p for H0: ratio <= `bar`: (1 + resamples whose t is at least the observed one) / (reps + 1). A resample with no spread counts
    against the arm. `p_one_sided` is None, with the reason, when there is no stable item or no spread."""
    got = studentised_bootstrap(pairs, bar=bar, reps=reps, seed=seed, alpha=alpha)
    out = {"value": math.nan if got["value"] is None else got["value"], "lower_95_one_sided": got["lower"],
           "lower_95_percentile_descriptive": got["percentile_lower"], "p_one_sided": got["p_one_sided"]}
    if "reason" in got:
        out["reason"] = "not computable: no stable item" if got["reason"] == "no_data" else "not computable: the vignettes have no spread"
    return out


def calibration(probs: Sequence[float], hits: Sequence[int], bins: int = 10) -> dict:
    """Log loss, Brier score and 10-bin expected calibration error of probabilities `probs` against outcomes `hits`."""
    eps = 1e-12
    n = len(probs)
    if n == 0:
        return {"n": 0}
    log_loss = -sum(math.log(max(eps, p if h else 1 - p)) for p, h in zip(probs, hits)) / n
    brier = sum((p - h) ** 2 for p, h in zip(probs, hits)) / n
    ece = 0.0
    for b in range(bins):
        idx = [i for i, p in enumerate(probs) if (b / bins <= p < (b + 1) / bins) or (b == bins - 1 and p == 1.0)]
        if idx:
            ece += len(idx) / n * abs(sum(probs[i] for i in idx) / len(idx) - sum(hits[i] for i in idx) / len(idx))
    return {"n": n, "log_loss": log_loss, "brier": brier, "ece_10_bins": ece}


_SENTENCE = re.compile(r"[^.!?\n]+")


def repeats_a_sentence(text: str) -> bool:
    """True when a sentence of four or more words occurs twice (case and spacing folded)."""
    seen: set[str] = set()
    for s in _SENTENCE.findall(text):
        words = s.casefold().split()
        if len(words) >= 4:
            key = " ".join(words)
            if key in seen:
                return True
            seen.add(key)
    return False


def self_agreement(samples: Sequence[str | None]) -> float | None:
    """Mean pairwise agreement among an arm's samples for one item (format breaks never agree)."""
    if len(samples) < 2:
        return None
    pairs = [(a, b) for i, a in enumerate(samples) for b in samples[i + 1:]]
    return sum(1 for a, b in pairs if a is not None and a == b) / len(pairs)


# ---------------------------------------------------------------- scoring


def _agree(reply: Reply | None, answer: str) -> int:
    return int(reply is not None and reply.choice == answer)


def _wave_mean(reply: Reply | None, ans: Answer) -> float:
    return (_agree(reply, ans.w1) + _agree(reply, ans.w2)) / 2


def _p_owner(reply: Reply | None, answer: str) -> float | None:
    if reply is None or reply.p_a is None:
        return None
    return reply.p_a if answer == "A" else 1 - reply.p_a


def compare(bank: Bank, better: str, other: str, ids: Sequence[str], wave: str = "w1") -> dict:
    """Paired comparison on `ids` against the answer of `wave` (on stable ids both waves agree): discordant counts, McNemar p and
    the accuracy difference."""
    rb, ro = bank.replies[better], bank.replies[other]
    b = c = 0
    for i in ids:
        answer = getattr(bank.answers[i], wave)
        x, y = _agree(rb.get(i), answer), _agree(ro.get(i), answer)
        b += x and not y
        c += y and not x
    n = len(ids)
    return {"n": n, "better_only": b, "other_only": c, "difference": (b - c) / n if n else math.nan,
            "p_one_sided": mcnemar_one_sided(b, c)}


def check_h6(h6: Mapping | None) -> dict:
    """The three H6 choices, or DecisionsError naming what is missing or not the registered value (Amendment 1t)."""
    h6 = h6 or {}
    flags = {"baseline": "--h6a-baseline", "best": "--h6a-best", "items": "--h6-items"}
    bad = [f"{flags[k]} {v}" for k, v in H6_CHOICES.items() if h6.get(k) != v]
    if bad:
        raise DecisionsError("H6 is scored only with its registered choices, all given before the answers are opened: " + "; ".join(bad))
    return dict(H6_CHOICES)


def score_h6(bank: Bank, stable: Sequence[str]) -> dict:
    """H6a and H6b (module docstring), unadjusted."""
    h6 = check_h6(bank.h6)
    out = {}
    for h, better, other in (("H6a", h6["best"], h6["baseline"]), ("H6b", "B3", h6["best"])):
        head = {"arms": f"{better} vs {other}", "items": h6["items"]}
        missing = [a for a in (better, other) if a not in bank.replies]
        if missing:
            out[h] = head | {"scored": False, "reason": f"no reply file for {' and '.join(missing)}"}
            continue
        t = compare(bank, better, other, stable)
        t["difference_ci95"] = difference_ci95(t)
        if h == "H6a":
            t["difference_at_least_5pp"] = t["difference"] >= H6A_MARGIN
        out[h] = head | t
    return out


def h5_with_conditions(h5: Mapping, retest: float, h5b: Mapping) -> dict:
    """H5's p with Amendment 2k's two conditions. The ratio alone is easy to pass when the Owner's own answers are unsteady: a coin scores
    .77 at a retest of .65. So the p that enters the family is the larger of the bootstrap's (`p_bootstrap`) and H5b's (an
    intersection-union test), and with a retest below `MIN_RETEST` H5 is not interpretable and enters at 1."""
    p = h5["p_one_sided"]
    out = dict(h5) | {"p_bootstrap": p, "owner_retest_agreement": retest, "min_retest": MIN_RETEST, "p_h5b": h5b.get("p_one_sided")}
    if p is None:
        return out | {"scored": False, "passed_unadjusted": False}
    if retest < MIN_RETEST:
        return out | {"scored": True, "p_one_sided": 1.0, "passed_unadjusted": False, "interpretable": False,
                      "rule": f"the Owner's retest agreement is below {MIN_RETEST}: not interpretable, p = 1"}
    if h5b.get("p_one_sided") is None:
        return out | {"scored": False, "p_one_sided": None, "passed_unadjusted": False, "reason": f"H5b, which H5 needs, was not scored: {h5b['reason']}"}
    p = max(p, h5b["p_one_sided"])
    return out | {"scored": True, "p_one_sided": p, "passed_unadjusted": p < ALPHA, "interpretable": True}


def score_h5b(bank: Bank, stable: Sequence[str]) -> dict:
    """H5b (module docstring), unadjusted: E0 must beat both A0 and the majority class on the stable items."""
    head = {"arms": "E0 vs A0 and the majority class", "items": "stable"}
    missing = [a for a in ("E0", "A0") if a not in bank.replies]
    if missing:
        return head | {"scored": False, "reason": f"no reply file for {' and '.join(missing)}"}
    letter = "A" if 2 * sum(bank.answers[i].w1 == "A" for i in stable) >= len(stable) else "B"
    majority = Bank(bank.items, bank.answers, {"E0": bank.replies["E0"], "majority": {i: Reply(letter) for i in stable}})
    vs_a0 = compare(bank, "E0", "A0", stable)
    vs_majority = compare(majority, "E0", "majority", stable) | {"letter": letter}
    for t in (vs_a0, vs_majority):
        t["difference_ci95"] = difference_ci95(t)
    return head | {"vs_A0": vs_a0, "vs_majority": vs_majority, "p_one_sided": max(vs_a0["p_one_sided"], vs_majority["p_one_sided"])}


def score(bank: Bank, *, seed: int = DEFAULT_SEED) -> dict:
    ids = sorted(i for i in bank.items if i in bank.answers)
    missing = sorted(set(bank.items) - set(bank.answers))
    if missing:
        raise DecisionsError(f"{len(missing)} held-out items have no answer in both waves")
    stable = [i for i in ids if bank.answers[i].stable]
    retest = len(stable) / len(ids) if ids else math.nan
    rng = random.Random(seed)
    arms = [a for a in ARMS if a in bank.replies] + sorted(set(bank.replies) - set(ARMS))

    for arm, rs in bank.replies.items():
        extra = set(rs) - set(bank.items)
        if extra:
            raise DecisionsError(f"arm {arm} has {len(extra)} replies to ids outside the held-out bank")

    for arm in arms:
        covered = sum(i in bank.replies[arm] for i in ids)
        if covered < MIN_COVERAGE * len(ids):
            raise DecisionsError(f"arm {arm} has {covered} of {len(ids)} replies, below the {MIN_COVERAGE:.0%} minimum: run the missing items")

    per_arm = {}
    for arm in arms:
        rs = bank.replies[arm]
        acc_w1 = sum(_agree(rs.get(i), bank.answers[i].w1) for i in ids) / len(ids)
        normalised = normalised_accuracy([(_wave_mean(rs.get(i), bank.answers[i]), int(bank.answers[i].stable)) for i in ids])
        if arm == H5_ARM:
            h5 = normalised
        entry = {
            "replies": sum(1 for i in ids if i in rs),
            "coverage": sum(1 for i in ids if i in rs) / len(ids),
            "accuracy_stable": sum(_agree(rs.get(i), bank.answers[i].w1) for i in stable) / len(stable) if stable else math.nan,
            "accuracy_all_mean_over_waves": sum(_wave_mean(rs.get(i), bank.answers[i]) for i in ids) / len(ids),
            "accuracy_wave1": acc_w1,
            "normalised_accuracy": {k: v for k, v in normalised.items() if k != "p_one_sided"},
            "format_break_share": sum(1 for i in ids if i not in rs or rs[i].choice is None) / len(ids),
        }
        texts = [rs[i].text for i in ids if i in rs and rs[i].text is not None]
        if texts:
            entry["repetition_share"] = sum(repeats_a_sentence(t) for t in texts) / len(texts)
        risky = [i for i in ids if bank.items[i].riskier in CHOICES]
        if risky:
            entry["riskier_share"] = sum(1 for i in risky if i in rs and rs[i].choice == bank.items[i].riskier) / len(risky)
        agreements = [a for i in ids if i in rs for a in [self_agreement(rs[i].samples)] if a is not None]
        if agreements:
            entry["self_agreement"] = {"items": len(agreements), "mean": sum(agreements) / len(agreements)}
        with_p = [i for i in stable if i in rs and rs[i].p_a is not None]
        if with_p:  # calibration of p(A) against whether the Owner chose A; log loss is then -log p(Owner's option)
            entry["probability"] = calibration([rs[i].p_a for i in with_p], [int(bank.answers[i].w1 == "A") for i in with_p]) | {
                "mean_on_owner_option": sum(_p_owner(rs[i], bank.answers[i].w1) for i in with_p) / len(with_p)}
        for label, subset in (("seen", [i for i in stable if bank.items[i].seen]),
                              ("unseen", [i for i in stable if not bank.items[i].seen])):
            entry[f"accuracy_stable_{label}"] = {
                "n": len(subset),
                "accuracy": sum(_agree(rs.get(i), bank.answers[i].w1) for i in subset) / len(subset) if subset else math.nan}
        per_arm[arm] = entry

    raw, tests = {}, {}
    for h, (better, other) in TESTS.items():
        if better in bank.replies and other in bank.replies:
            t = compare(bank, better, other, stable)
            t["difference_ci95"] = difference_ci95(t)
            for label in ("seen", "unseen"):
                t[label] = compare(bank, better, other, [i for i in stable if bank.items[i].seen == (label == "seen")])
            diffs = [_wave_mean(bank.replies[better].get(i), bank.answers[i]) - _wave_mean(bank.replies[other].get(i), bank.answers[i])
                     for i in ids]
            t["sensitivity_all_items"] = {"n": len(ids), "mean_difference": sum(diffs) / len(diffs),
                                          "p_one_sided_sign_flip": sign_flip_p(diffs, rng)}
            pb = [_p_owner(bank.replies[better].get(i), bank.answers[i].w1) for i in stable]
            po = [_p_owner(bank.replies[other].get(i), bank.answers[i].w1) for i in stable]
            pd = [x - y for x, y in zip(pb, po) if x is not None and y is not None]
            if pd:
                t["probability_difference"] = {"n": len(pd), "mean": sum(pd) / len(pd), "ci95": bootstrap_interval(pd, rng)}
            tests[h] = {"arms": f"{better} vs {other}"} | t
            raw[h] = t["p_one_sided"]
        else:
            tests[h] = {"arms": f"{better} vs {other}", "scored": False,
                        "reason": f"no reply file for {' and '.join(a for a in (better, other) if a not in bank.replies)}"}
            raw[h] = 1.0
    tests["H10a"] = h10a_test(bank.h10a)
    raw["H10a"] = tests["H10a"].get("p_one_sided", 1.0)
    adjusted = holm({h: raw[h] for h in FAMILY})
    for h in FAMILY:
        tests[h]["p_holm"] = adjusted[h]
        if tests[h].get("scored", True):
            significant = adjusted[h] < ALPHA and tests[h]["difference"] > 0
            if h == "H10":
                tests[h]["falsified"] = significant  # W1 significantly better than E3
            else:
                tests[h]["passed"] = significant

    def paired(a: str, b: str) -> dict:
        d = [_agree(bank.replies[a].get(i), bank.answers[i].w1) - _agree(bank.replies[b].get(i), bank.answers[i].w1)
             for i in stable]
        return {"n": len(d), "difference": sum(d) / len(d) if d else math.nan, "ci95": bootstrap_interval(d, rng)}

    h5_test = {"arm": H5_ARM, "bar": H5_BAR, "statistic": "mean agreement with both waves / retest agreement", "seed": DEFAULT_SEED,
               "bootstrap": BOOTSTRAP, "interval": "studentised bootstrap over vignettes"}
    h5b = score_h5b(bank, stable)
    if H5_ARM in bank.replies:
        h5_test |= h5_with_conditions(h5, retest, h5b)
    else:
        h5_test |= {"scored": False, "p_one_sided": None, "reason": f"no reply file for {H5_ARM}"}
    primary = {"H5": h5_test["p_one_sided"]} if h5_test["scored"] else {}
    primary_not_run = {} if h5_test["scored"] else {"H5": h5_test["reason"]}

    with_h6 = bank.h6 is not None or any(a in bank.replies for a in B_ARMS)
    # the B arms' own report (runbook step 26b) has no A0 file: it leaves H5b out instead of repeating it at p = 1
    secondary, not_run, h6_report = {}, {}, {}
    if not (with_h6 and "A0" not in bank.replies):
        secondary["H5b"] = h5b.get("p_one_sided", 1.0)
        if "p_one_sided" not in h5b:
            not_run["H5b"] = h5b["reason"]
    if with_h6:
        h6 = score_h6(bank, stable)
        h6_report = {"h6_choices": check_h6(bank.h6), "h6_tests": h6}
    else:
        h6 = {h: {"reason": "no B arm in this run"} for h in ("H6a", "H6b")}
    for h, t in h6.items():
        secondary[h] = t.get("p_one_sided", 1.0)
        if "p_one_sided" not in t:
            not_run[h] = t["reason"]

    descriptive = {f"{a} - {b}": paired(a, b) for a, b in STEPS if a in bank.replies and b in bank.replies}
    if "Cø" in bank.replies:
        descriptive |= {f"{a} - Cø": paired(a, "Cø") for a in arms if a != "Cø"}

    return {
        "items": len(ids), "stable_items": len(stable), "owner_retest_agreement": retest,
        "stable_seen": sum(1 for i in stable if bank.items[i].seen),
        "owner_riskier_share": (lambda r: sum(1 for i in r if bank.answers[i].w1 == bank.items[i].riskier) / len(r) if r else math.nan)(
            [i for i in ids if bank.items[i].riskier in CHOICES]),
        "seed": seed, "alpha": ALPHA, "family": list(FAMILY),
        "tests": tests, "arms": per_arm, "paired_steps": descriptive,
        "h5_test": h5_test, "primary_family_input": primary, "primary_family_not_run": primary_not_run,
        "not_run": [h for h in FAMILY if not tests[h].get("scored", True)],
        "h5b_test": h5b, "secondary_family_input": secondary, "secondary_family_not_run": not_run,
        "secondary_family_note": "Holm over the whole secondary family: `python -m splinter.eval.rating_score holm --family secondary`; "
                                 "H5b and H6a are falsified when their adjusted p >= .05, H6b when B3's adjusted p < .05 with a "
                                 "positive difference",
    } | h6_report


def drop_flagged(bank: Bank, flagged: Sequence[str]) -> Bank:
    """The bank without the flagged held-out items (Amendment 1g item 11), or DecisionsError for an id the bank does not hold."""
    gone = set(flagged)
    if not gone:
        raise DecisionsError("the flagged-ids file is empty: nothing was flagged, so there is no sensitivity run")
    if gone >= set(bank.items):
        raise DecisionsError("every held-out item is flagged: there is no item left to score")
    if gone - set(bank.items):
        raise DecisionsError(f"the flagged-ids file names {len(gone - set(bank.items))} ids that are not held-out items (and {len(gone)} in all)")
    keep = lambda m: {i: v for i, v in m.items() if i not in gone}
    return Bank(keep(bank.items), keep(bank.answers), {a: keep(r) for a, r in bank.replies.items()}, bank.h10a, bank.h6)


# ---------------------------------------------------------------- files


def _jsonl(path: Path) -> list[dict]:
    return [r for _, r in read_rows(path, path.name, DecisionsError)]


def _unique(rows: list[dict], name: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        i = r.get("id")
        if not isinstance(i, str) or not i:
            raise DecisionsError(f"{name}: a row has no id")
        if i in out:
            raise DecisionsError(f"{name}: id appears twice")
        out[i] = r
    return out


def _choice(v, what: str, allow_none: bool = False) -> str | None:
    if v is None and allow_none:
        return None
    if v not in CHOICES:
        raise DecisionsError(f"{what} must be \"A\" or \"B\"")
    return v


def load_items(path: Path) -> dict[str, Item]:
    out = {}
    for i, r in _unique(_jsonl(path), "items").items():
        if not isinstance(r.get("contrast_seen"), bool) or r.get("riskier_option") not in ("A", "B", "neither"):
            raise DecisionsError("items: every item needs contrast_seen (bool) and riskier_option (A, B or neither)")
        out[i] = Item(i, str((r.get("probe") or {}).get("type", "")), r["contrast_seen"], r["riskier_option"])
    return out


def load_answers(path: Path) -> dict[str, Answer]:
    return {i: Answer(_choice(r.get("w1"), "answers w1"), _choice(r.get("w2"), "answers w2"))
            for i, r in _unique(_jsonl(path), "answers").items()}


def load_replies(path: Path) -> dict[str, Reply]:
    out = {}
    for i, r in _unique(_jsonl(path), path.name).items():
        p = r.get("p_a")
        if p is not None and (isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1):
            raise DecisionsError(f"{path.name}: p_a must be a probability")
        samples = tuple(_choice(s, f"{path.name} samples", allow_none=True) for s in r.get("samples") or ())
        out[i] = Reply(_choice(r.get("choice"), f"{path.name} choice", allow_none=True),
                       float(p) if p is not None else None, samples, r.get("text"))
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_same_generator(replies: Mapping[str, Path]) -> None:
    """Every arm's rows were made by one base model with one decoding: the arms may differ in their adapter and their input only.
    Rows that record no generator are not checked. `a3_adapter_sha256` (W1, W2: the adapter beneath theirs) is not a setting; it must be the
    one the other arms answered with (B3's own adapter aside)."""
    first = None
    a3: dict[str, set] = {"own": set(), "beneath": set()}
    for arm, path in replies.items():
        for r in _jsonl(path):
            raw = r.get("generator") or {}
            if raw.get("a3_adapter_sha256"):
                a3["beneath"].add(raw["a3_adapter_sha256"])
            elif arm not in B_ARMS and raw.get("adapter_sha256"):
                a3["own"].add(raw["adapter_sha256"])
            gen = {k: v for k, v in raw.items() if k not in ("model_id", "adapter_sha256", "a3_adapter_sha256")}
            if not gen:
                continue
            first = first or (arm, gen)
            differs = sorted(k for k in gen.keys() | first[1].keys() if gen.get(k) != first[1].get(k))
            if differs:
                raise DecisionsError(f"arms {first[0]} and {arm} were generated with different settings ({', '.join(differs)}): they cannot be compared")
    if a3["own"] and a3["beneath"] - a3["own"]:
        raise DecisionsError("W1's adapter sits on another A3 adapter than the other arms answered with: they cannot be compared")


def seal(replies: Mapping[str, Path], h6: Mapping | None = None) -> dict:
    for arm, path in replies.items():
        load_replies(path)  # refuse a malformed file now, not after the answers are open
    check_same_generator(replies)
    out = {"sealed_replies": {arm: sha256_file(p) for arm, p in sorted(replies.items())}}
    if any(a in replies for a in B_ARMS) or any(v is not None for v in (h6 or {}).values()):
        out["h6"] = check_h6(h6)
    return out


def check_seal(sealed: Mapping, replies: Mapping[str, Path]) -> None:
    want = sealed.get("sealed_replies") or {}
    unsealed = sorted(set(replies) - set(want))
    if unsealed:
        raise DecisionsError(f"arms not in the seal: {', '.join(unsealed)} (seal every reply file before scoring)")
    for arm, path in replies.items():
        if sha256_file(path) != want[arm]:
            raise DecisionsError(f"arm {arm}: reply file changed after sealing")


def _arm_paths(values: Sequence[str], ap: argparse.ArgumentParser) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for v in values:
        arm, sep, path = v.partition("=")
        if not sep or not arm or not path:
            ap.error(f"--replies takes ARM=PATH, got {v!r}")
        if arm in out:
            ap.error(f"arm {arm} given twice")
        out[arm] = Path(path)
    return out


def _write(path: Path, data: dict, *, replace: bool) -> None:
    write_private(path, (json.dumps(data, indent=1, ensure_ascii=False, allow_nan=True) + "\n").encode("utf-8"), replace=replace)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.eval.decisions", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal", help="hash every arm's reply file before the answers are opened")
    s.add_argument("--replies", action="append", required=True, metavar="ARM=PATH")
    s.add_argument("--out", required=True, type=Path, help="seal file (private; refused inside the public repo)")
    s.add_argument("--h6a-baseline", help="H6a: E0, as registered (required with a B arm)")
    s.add_argument("--h6a-best", help="H6a, H6b: B1, as registered")
    s.add_argument("--h6-items", help="H6a, H6b: stable, as registered")
    c = sub.add_parser("score", help="score sealed replies against the Owner's two waves")
    c.add_argument("--seal", required=True, type=Path)
    c.add_argument("--items", required=True, type=Path)
    c.add_argument("--answers", required=True, type=Path)
    c.add_argument("--replies", action="append", required=True, metavar="ARM=PATH")
    c.add_argument("--report-out", required=True, type=Path, help="report (counts and rates; refused inside the public repo)")
    c.add_argument("--seed", type=int, default=DEFAULT_SEED, help="the descriptive intervals' and permutation test's seed; H5's is fixed")
    c.add_argument("--drop-flagged", type=Path, help="sensitivity run: a file of flagged held-out item ids, one per line, to leave out")
    c.add_argument("--h10a-report", type=Path, help="the report `splinter.eval.probes score` wrote (H10a's counts); without it H10a is unscored at p = 1")
    args = ap.parse_args(argv)
    replies = _arm_paths(args.replies, ap)
    try:
        if args.cmd == "seal":
            if args.out.exists():  # a seal fixes the reply files before the answers are opened: never replaced
                raise DecisionsError(f"{args.out.name} already exists; outputs are never overwritten")
            data = seal(replies, {"baseline": args.h6a_baseline, "best": args.h6a_best, "items": args.h6_items})
            _write(args.out, data, replace=False)
            print(json.dumps({"sealed": len(data["sealed_replies"]), "seal_sha256": sha256_file(args.out)}))
            return 0
        sealed = json.loads(args.seal.read_text(encoding="utf-8"))
        check_seal(sealed, replies)  # before the answers file is opened
        items = load_items(args.items)
        bank = Bank(items, {}, {arm: load_replies(p) for arm, p in replies.items()})
        bank.answers = load_answers(args.answers)
        bank.answers = {i: a for i, a in bank.answers.items() if i in items}
        probes_report = None
        if args.h10a_report is not None:
            probes_report = json.loads(args.h10a_report.read_text(encoding="utf-8")).get("h10a")
            if not isinstance(probes_report, dict):
                raise DecisionsError("the H10a probe report has no h10a block")
        bank.h10a = probes_report
        if "h6" not in sealed and any(a in replies for a in B_ARMS):
            raise DecisionsError("the seal holds no H6 choices: seal again, before the answers are opened")
        bank.h6 = sealed.get("h6")
        sensitivity = {}
        if args.drop_flagged is not None:
            flagged = [ln.strip() for ln in args.drop_flagged.read_text(encoding="utf-8").splitlines() if ln.strip()]
            bank = drop_flagged(bank, flagged)
            sensitivity = {"sensitivity_run": {"flagged_items_dropped": len(set(flagged)), "flagged_ids_sha256": sha256_file(args.drop_flagged),
                                               "note": "Amendment 1g item 11: descriptive; the main analysis keeps every item"}}
        report = score(bank, seed=args.seed) | {"seal_sha256": sha256_file(args.seal), "replies_sha256": sealed["sealed_replies"]}
        if sensitivity:
            report = {k: v for k, v in report.items() if not k.endswith(("_family_input", "_family_not_run", "_family_note"))} | sensitivity
        if args.h10a_report is not None:
            report["h10a_report_sha256"] = sha256_file(args.h10a_report)
        _write(args.report_out, report, replace=True)
        printed = {h: {k: report["tests"][h].get(k) for k in ("difference", "p_holm", "passed", "falsified", "scored")
                       if k in report["tests"][h]} for h in FAMILY}
        printed |= {k: report[k] for k in ("primary_family_input", "secondary_family_input") if k in report}
        print(json.dumps(printed))
        return 0
    except (DecisionsError, PublicRepoError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
