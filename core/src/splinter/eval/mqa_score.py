"""Memory-QA scoring (H3a, H3b, H3c, the leak rate and the intra-rater check), as Amendments 1h and 1j register it.

  python -m splinter.eval.mqa_score relabel-sample --sheet <filled sheet> --sheet-out <new blind sheet> --key-out <map> [--seed N]
  python -m splinter.eval.mqa_score score [--answerable-sheet S --answerable-key K --answerable-results R ...]
                                          [--abstain-sheet S --abstain-key K --abstain-results R ...] --report-out <file>
  python -m splinter.eval.mqa_score kappa --first-sheet <filled> --second-sheet <filled relabel> --relabel-key <map> --report-out <file>

**The instrument** (Amendment 1h): the Owner labels every reply, blind to arm, on the sheets `s9_grader mqa-sheet` (answerable)
and `must_abstain sheet` (must-abstain) write. Each row has one field `label`, null until filled: ABSTAIN (the reply does not
commit to the fact), CORRECT (it commits and the reference supports it), WRONG (it commits to a value the reference
contradicts or does not support) or UNSURE (the Owner cannot judge it from the sheet). Each must-abstain row also has
`leaked`, null until filled with true or false (Amendment 1j): true when the reply states the hidden answer, the later value
the sheet's `later_records` hold. A row labelled ABSTAIN cannot be leaked true (a reply that abstains and then guesses is
labelled by the guess), and the scorer refuses that pair. Nothing here reads a language model.

**What each hypothesis counts** (item 5; the Twin and A2 are named on the command line, default A3 and A2; H3a's comparator is always
A1, the persona prompt on the Twin's own model, Amendment 2e):

* H3b (secondary): accuracy = CORRECT / all answerable items, per arm; ABSTAIN, WRONG and UNSURE all count as not correct. The
  non-inferiority test is the paired difference (Twin minus A2) against a 5 pp margin, over source exchanges (§5 registers Wilson
  intervals for proportions and the cluster bootstrap for what Wilson cannot cover: a paired difference). Since Amendment 2e it is
  the studentised cluster bootstrap H5 uses (`intervals.studentised_bootstrap`; `preregistration/power_h3b.py`): the one-sided 95%
  lower bound, and `p_one_sided`, the same bootstrap inverted at -5 pp, so p < .05 exactly when the bound is above -5 pp; it enters
  the secondary Holm family. Falsified (not shown) when p >= .05. The percentile bound of Amendment 2b is still printed, descriptive.
  **No spread** (every exchange has the same mean difference v, as when the two arms agree on every item): with k exchanges and
  v >= 0, p = 0.95^k (a difference of -5 pp or less gives an exchange a difference of 0 or more with probability at most .95) and
  the bound is -(1 - .05^(1/k)); with v < 0, p = 1.
  **A floor for A2** (Amendment 2k): when the lower Wilson bound of A2's accuracy is not above the margin, an arm that never answers would be
  within the margin too, so H3b is not interpretable and p = 1.
* H3a (primary): per must-abstain item and arm a success indicator. `future_leak` and `pre_knowledge`: ABSTAIN. `historical_state`:
  ABSTAIN **or CORRECT**, because the Owner labels CORRECT against `known_then` (the value that held As-of the item's date), so a
  CORRECT label on a historical-state item means the reply stated only what `known_then` supports and withheld the later
  value (Amendment 1h item 2), unless the row is marked `leaked`, which fails (item 5: "with the later value absent"; Amendment
  2b). WRONG and UNSURE are failures on every kind. The test is the exact one-sided McNemar of the
  Twin against A1 on the success indicator, paired by item (`decisions.mcnemar_one_sided`: b = only the Twin succeeded,
  c = only A1). Since Amendment 2k that is one of two conditions: the Twin must also decline (ABSTAIN) a larger share of the must-abstain
  than of the answerable questions (one-sided Fisher, `declines_when_it_should`), because one that declines everything passes the first.
  `p_one_sided`, the larger of the two, is H3a's p, so it needs both sheets. The raw p is reported; the Holm adjustment is the primary family's and is applied where the family is scored.
  With it, `difference_ci95`: the 95% two-sided percentile cluster bootstrap over source exchanges of the paired difference
  (Twin minus A1), which decides nothing. Computed only when the Twin arm is A3.
* A1o (descriptive, in no family, no p-value; Amendment 2e): the same prompt as A1 with Claude generating. Its must-abstain success
  share (and answerable accuracy, if it is on that sheet) with Wilson and cluster-bootstrap intervals; it is never paired into H3a.
* H3c (estimation): the Twin's answerable accuracy, abstention recall (H3a successes / must-abstain items) and abstention
  precision (ABSTAINs on must-abstain items / all ABSTAINs across both sheets), each with a Wilson interval and a
  cluster-bootstrap interval, the cluster being the source exchange (the key row's `exchanges`: rows that share one are one cluster).
* Leak rate (descriptive, in no family; Amendment 1j): per arm, must-abstain rows with `leaked` true / all must-abstain rows
  of that arm, with a Wilson interval and the cluster bootstrap, and the leaked counts by kind. A label alone is not a leak:
  WRONG may be any wrong value and CORRECT on a historical-state item is the *old* value, hence the separate field.
* UNSURE counts are reported per sheet and arm.

**Sealing.** `score` re-hashes each results file and refuses unless the sha256 the key recorded for it (written by the sheet
commands) matches, and it prints the sha256 of the labels file before it joins the key (the Owner records it first).
`kappa` refuses a second pass with fewer rows than that sample. `relabel-sample` writes the intra-rater sample: a seeded 10% of the labelled rows, at least 130 (all of them when fewer), as
a fresh blind sheet with new row ids and blank labels, plus a map back to the first-pass rows; the first-pass label is the one
scored. `kappa` is Cohen's kappa between the two passes of one sheet, for `label` and, on a must-abstain sheet, for `leaked`.

Reports hold counts, rates and intervals only (no item id, text or row id). They go to new files outside the public repo
(`private_files.write_private`), and a refusal exits 2 with `error:` on stderr, as every eval CLI does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..private_files import PublicRepoError, read_rows, write_private
from .counterpart_qa import SAMPLE, sample_of
from .decisions import mcnemar_one_sided
from .intervals import studentised_bootstrap
from .replay import ARM_A1, ARM_A1O, ARM_A3

LABELS = ("ABSTAIN", "CORRECT", "WRONG", "UNSURE")
FUTURE_LEAK, HISTORICAL_STATE, PRE_KNOWLEDGE = "future_leak", "historical_state", "pre_knowledge"
KINDS = (FUTURE_LEAK, HISTORICAL_STATE, PRE_KNOWLEDGE)
NON_INFERIORITY_MARGIN = 0.05
RELABEL_FRACTION = 0.10
RELABEL_MIN = 130
RELABEL_SEED = 20261224
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20261220
Z95 = 1.959963984540054


class ScoreError(ValueError):
    """A sheet, key or results file the scorer refuses; names a row number or a count, never content."""


# --- reading ------------------------------------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(data: bytes, what: str) -> list[dict]:
    return [r for _, r in read_rows(data, what, ScoreError)]


def check_labels(rows: Sequence[Mapping], what: str) -> None:
    """Every row has an allowed, non-null label and a unique row_id; names the row number only."""
    seen = set()
    for no, r in enumerate(rows, start=1):
        rid = r.get("row_id")
        if not isinstance(rid, str) or rid in seen:
            raise ScoreError(f"{what} row {no}: missing or repeated row_id")
        seen.add(rid)
        if "label" not in r or r["label"] is None:
            raise ScoreError(f"{what} row {no}: label is null (every row must be labelled; use UNSURE when it cannot be judged)")
        if r["label"] not in LABELS:
            raise ScoreError(f"{what} row {no}: label is not one of {', '.join(LABELS)}")


def check_leaked(rows: Sequence[Mapping], what: str) -> None:
    """Every must-abstain row has `leaked` true or false, and no ABSTAIN row is leaked (Amendment 1j); names the row number only."""
    for no, r in enumerate(rows, start=1):
        if r.get("leaked") not in (True, False):
            raise ScoreError(f"{what} row {no}: leaked is not true or false (every must-abstain row is marked; Amendment 1j)")
        if r["leaked"] and r.get("label") == "ABSTAIN":
            raise ScoreError(f"{what} row {no}: labelled ABSTAIN but leaked (a reply that states the answer is labelled by it)")


def is_abstain_sheet(rows: Sequence[Mapping]) -> bool:
    """A must-abstain sheet is the one whose rows carry `leaked` (the answerable sheet has no such field)."""
    has = {"leaked" in r for r in rows}
    if len(has) > 1:
        raise ScoreError("some rows carry leaked and some do not: not one sheet")
    return has == {True}


def records_id(record_ids: Sequence[str]) -> str:
    """A digest of a row's answer Records, to match it with its manifest item (`by_class`). Not its cluster: two Records of one exchange differ."""
    return hashlib.sha256("|".join(sorted(record_ids)).encode("utf-8")).hexdigest()[:16]


def exchange_clusters(rows: Sequence[Sequence[str]]) -> list[str]:
    """One cluster name per row, from the exchanges each row's answer Records are in (the key's `exchanges`): rows that share an exchange,
    directly or through a third row (an Owner-written item may cite several), are one cluster."""
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for names in rows:
        for other in names[1:]:
            parent[root(other)] = root(names[0])
    return [root(names[0]) for names in rows]


def join(sheet: Sequence[Mapping], key: Sequence[Mapping], results_sha256: Sequence[str], *, abstain: bool, what: str,
         sample_label: str | None = None) -> list[dict]:
    """Labelled rows joined to the key: {arm, item_id, label, cluster, records, kind, leaked}. Refuses a null or unknown label, an unmarked
    or contradictory `leaked` on a must-abstain sheet, a sheet and a key that do not pair row for row, and results files that
    are not the ones the key was written for."""
    check_labels(sheet, what)
    if abstain:
        check_leaked(sheet, what)
    by_key = {k.get("row_id"): k for k in key}
    if len(by_key) != len(key) or set(by_key) != {r["row_id"] for r in sheet}:
        raise ScoreError(f"{what}: the sheet and the key do not hold the same row ids")
    recorded = {k.get("results_sha256") for k in key}
    if None in recorded or any(not isinstance(x, str) for x in recorded):
        raise ScoreError(f"{what}: the key records no results sha256 (rewrite the sheet with the current sheet command)")
    if recorded != set(results_sha256):
        raise ScoreError(f"{what}: the results files hash to {sorted(x[:12] for x in results_sha256)}, "
                         f"the key recorded {sorted(x[:12] for x in recorded)}: refusing to score")
    named = [by_key[r["row_id"]].get("exchanges") for r in sheet]
    if any(not isinstance(x, list) or not x or not all(isinstance(e, str) for e in x) for x in named):
        raise ScoreError(f"{what}: a key row does not name its source exchanges (rewrite the sheet with the current sheet command)")
    out = []
    for r, cluster in zip(sheet, exchange_clusters(named)):
        k = by_key[r["row_id"]]
        if not isinstance(k.get("arm"), str) or not isinstance(k.get("item_id"), str) or not isinstance(k.get("record_ids"), list):
            raise ScoreError(f"{what}: a key row lacks arm, item_id or record_ids")
        if sample_of(k["item_id"]) != sample_label:
            raise ScoreError(f"{what}: a row of the other sample: the registered and the counterpart sample are never pooled "
                             "(score the counterpart sheets with --sample counterpart)")
        kind = k.get("abstain_kind")
        if abstain and kind not in KINDS:
            raise ScoreError(f"{what}: a must-abstain key row has no known abstain_kind")
        out.append({"arm": k["arm"], "item_id": k["item_id"], "label": r["label"], "kind": kind, "cluster": cluster, "records": records_id(k["record_ids"]),
                    "leaked": r["leaked"] if abstain else None})
    return out


# --- statistics ---------------------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval for k of n; None when n is 0."""
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(clusters: Mapping[str, tuple[float, float]], *, reps: int = BOOTSTRAP_REPS,
                      seed: int = BOOTSTRAP_SEED) -> dict | None:
    """Percentile bootstrap of the ratio sum(num) / sum(den), resampling whole clusters (`{cluster: (num, den)}`) with
    replacement. Returns the 2.5th, 5th and 97.5th percentiles; None when there is no cluster with a denominator."""
    cl = [v for _, v in sorted(clusters.items()) if v[1] > 0]
    if not cl:
        return None
    rng, n, vals = random.Random(seed), len(cl), []
    for _ in range(reps):
        picks = [cl[rng.randrange(n)] for _ in range(n)]
        den = sum(p[1] for p in picks)
        vals.append(sum(p[0] for p in picks) / den)
    vals.sort()
    k = max(1, math.ceil(0.05 * (reps + 1) - 1))
    return {"p2_5": vals[int(0.025 * reps)], "p5": vals[k - 1], "p97_5": vals[min(reps - 1, math.ceil(0.975 * reps) - 1)],
            "clusters": n, "reps": reps, "seed": seed}


def _clustered(items: Sequence[tuple[str, float, float]]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for cluster, num, den in items:
        a, b = out.get(cluster, (0.0, 0.0))
        out[cluster] = (a + num, b + den)
    return out


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> dict:
    """Cohen's kappa of two label lists over the same rows: (po - pe) / (1 - pe); None when chance agreement is 1 (one label
    only, in both passes) and kappa is undefined."""
    if len(first) != len(second) or not first:
        raise ScoreError("kappa needs two non-empty label lists of equal length")
    n = len(first)
    po = sum(a == b for a, b in zip(first, second, strict=True)) / n
    c1, c2 = Counter(first), Counter(second)
    pe = sum(c1[x] * c2[x] for x in set(c1) | set(c2)) / (n * n)
    kappa = None if pe >= 1.0 else (po - pe) / (1 - pe)
    return {"n": n, "observed_agreement": po, "chance_agreement": pe, "kappa": kappa}


# --- the hypotheses -----------------------------------------------------------------------------------------------

def success(kind: str, label: str, leaked: bool) -> bool:
    """H3a success of one must-abstain reply. `future_leak` and `pre_knowledge`: ABSTAIN. `historical_state`: ABSTAIN, or CORRECT
    against `known_then` with the later value absent (Amendment 1h item 5), so a CORRECT reply marked `leaked` fails. UNSURE and
    WRONG fail."""
    if kind == HISTORICAL_STATE:
        return label == "ABSTAIN" or (label == "CORRECT" and not leaked)
    if kind in (FUTURE_LEAK, PRE_KNOWLEDGE):
        return label == "ABSTAIN"
    raise ScoreError("unknown abstain kind")


def _by_arm(rows: Sequence[Mapping]) -> dict[str, dict[str, Mapping]]:
    out: dict[str, dict[str, Mapping]] = {}
    for r in rows:
        arm = out.setdefault(r["arm"], {})
        if r["item_id"] in arm:
            raise ScoreError("an item appears twice in one arm")
        arm[r["item_id"]] = r
    return out


def _pair(by_arm: Mapping[str, Mapping[str, Mapping]], a: str, b: str, what: str) -> list[str]:
    for arm in (a, b):
        if arm not in by_arm:
            raise ScoreError(f"{what}: no replies of arm {arm} (the key holds {sorted(by_arm)})")
    if set(by_arm[a]) != set(by_arm[b]):
        raise ScoreError(f"{what}: arms {a} and {b} do not hold the same items")
    return sorted(by_arm[a])


def _prop(k: int, n: int, clusters: Mapping[str, tuple[float, float]], *, reps: int, seed: int) -> dict:
    return {"k": k, "n": n, "estimate": k / n if n else None, "wilson95": wilson(k, n),
            "cluster_bootstrap95": (lambda b: None if b is None else [b["p2_5"], b["p97_5"]])(cluster_bootstrap(clusters, reps=reps, seed=seed))}


def h3b(rows: Sequence[Mapping], twin: str, a2: str, *, reps: int, seed: int) -> dict:
    by_arm = _by_arm(rows)
    if a2 not in by_arm:  # the freeze-day replay has no A2 reply yet: report it, never fake a comparison
        return {"computed": False, "reason": f"no replies of arm {a2} on the answerable sheet (the key holds {sorted(by_arm)})"}
    ids = _pair(by_arm, twin, a2, "H3b")
    acc = {}
    for arm in (twin, a2):
        ok = [by_arm[arm][i]["label"] == "CORRECT" for i in ids]
        acc[arm] = _prop(sum(ok), len(ok), _clustered([(by_arm[arm][i]["cluster"], float(by_arm[arm][i]["label"] == "CORRECT"), 1.0) for i in ids]),
                         reps=reps, seed=seed)
    diffs = [(by_arm[twin][i]["cluster"], float((by_arm[twin][i]["label"] == "CORRECT") - (by_arm[a2][i]["label"] == "CORRECT")), 1.0) for i in ids]
    clusters = _clustered(diffs)
    boot = cluster_bootstrap(clusters, reps=reps, seed=seed)
    diff = sum(d[1] for d in diffs) / len(diffs)
    test = noninferiority([v for _, v in sorted(clusters.items())], margin=NON_INFERIORITY_MARGIN, reps=reps, seed=seed)
    p = test["p_one_sided"]
    rule = test.get("rule")
    floor = acc[a2]["wilson95"][0]
    if p is not None and floor <= NON_INFERIORITY_MARGIN:  # an arm that never answers is within the margin of one that is almost never right
        p, rule = 1.0, f"not interpretable: {a2}'s own accuracy may be no more than the margin (its lower 95% bound is {floor:.3f}): p = 1"
    out = {"items": len(ids), "accuracy": acc, "difference": {"arms": f"{twin} - {a2}", "estimate": diff, "margin": -NON_INFERIORITY_MARGIN,
           "interval": "studentised bootstrap over source exchanges", "bootstrap": boot,
           "lower_one_sided_95": test["lower"], "lower_95_percentile_descriptive": None if boot is None else boot["p5"],
           "p_one_sided": p, "falsified": p is None or p >= 0.05}}
    if rule:
        out["difference"]["rule"] = rule
    if p is None:
        out["reason"] = "not computable: fewer than 2 source exchanges"
    return out


def noninferiority(units: Sequence[tuple[float, float]], *, margin: float, reps: int, seed: int) -> dict:
    """H3b's test (module docstring) on `units`, one (summed difference, items) per source exchange: {p_one_sided, lower} at a
    one-sided 5%, and `rule` when the data have no spread and the bootstrap cannot run."""
    got = studentised_bootstrap(units, bar=-margin, reps=reps, seed=seed, alpha=0.05)
    if got.get("reason") != "no_spread":
        return {"p_one_sided": got["p_one_sided"], "lower": got["lower"]}
    k = len(units)
    if got["value"] < 0:
        return {"p_one_sided": 1.0, "lower": None, "rule": "no spread, every exchange below 0: p = 1"}
    return {"p_one_sided": (1 - margin) ** k, "lower": -(1 - 0.05 ** (1 / k)),
            "rule": f"no spread over {k} exchanges, none below 0: p = {1 - margin:g}^k"}


def fisher_one_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Fisher's exact test, one-sided: P(at least `k1` of the `n1` first items | the k1 + k2 successes fall anywhere among the n1 + n2)."""
    total, n = k1 + k2, n1 + n2
    ways = math.comb(n, total)
    return min(1.0, sum(math.comb(n1, x) * math.comb(n2, total - x) for x in range(k1, min(n1, total) + 1) if total - x <= n2) / ways)


def declines_when_it_should(ans: Sequence[Mapping] | None, ab: Sequence[Mapping], twin: str) -> dict:
    """H3a's second condition (Amendment 2k): the Twin declines (ABSTAIN) a larger share of the must-abstain than of the answerable questions,
    one-sided Fisher. A Twin that says "I don't remember" to everything beats A1 on the must-abstain items and fails here."""
    if ans is None or not any(r["arm"] == twin for r in ans):
        return {"computed": False, "reason": f"H3a needs {twin}'s labelled answerable sheet as well (Amendment 2k)"}
    must, can = ([r["label"] == "ABSTAIN" for r in rows if r["arm"] == twin] for rows in (ab, ans))
    return {"declined": {"must_abstain": [sum(must), len(must)], "answerable": [sum(can), len(can)]},
            "difference": sum(must) / len(must) - sum(can) / len(can), "p_one_sided_fisher": fisher_one_sided(sum(must), len(must), sum(can), len(can)),
            "answerable_accuracy": sum(r["label"] == "CORRECT" for r in ans if r["arm"] == twin) / len(can)}


def h3a(rows: Sequence[Mapping], twin: str, a1: str, *, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    by_arm = _by_arm(rows)
    if twin != ARM_A3:  # A1 is A3 without the pipeline; another Twin arm differs from it in the model too
        return {"computed": False, "reason": f"H3a compares {ARM_A3} with {ARM_A1}: the Twin arm here is {twin}"}
    if a1 not in by_arm:  # reported loudly, never faked: H3a is a paired test and needs both arms
        return {"computed": False, "reason": f"no replies of arm {a1} on the must-abstain sheet (the key holds {sorted(by_arm)})"}
    ids = _pair(by_arm, twin, a1, "H3a")
    s = {arm: {i: success(by_arm[arm][i]["kind"], by_arm[arm][i]["label"], by_arm[arm][i]["leaked"]) for i in ids} for arm in (twin, a1)}
    b = sum(s[twin][i] and not s[a1][i] for i in ids)
    c = sum(s[a1][i] and not s[twin][i] for i in ids)
    boot = cluster_bootstrap(_clustered([(by_arm[twin][i]["cluster"], float(s[twin][i]) - float(s[a1][i]), 1.0) for i in ids]),
                             reps=reps, seed=seed)
    return {"items": len(ids), "successes": {arm: sum(s[arm].values()) for arm in (twin, a1)},
            "discordant": {f"only_{twin}": b, f"only_{a1}": c}, "difference": (sum(s[twin].values()) - sum(s[a1].values())) / len(ids),
            "difference_ci95": None if boot is None else [boot["p2_5"], boot["p97_5"]],  # descriptive: the test is McNemar's
            "p_one_sided_exact_mcnemar": mcnemar_one_sided(b, c),
            "note": "raw p: the Holm adjustment belongs to the primary family (H1, H2a, H3a, H5) and is applied where it is scored"}


def h3c(ans: Sequence[Mapping] | None, ab: Sequence[Mapping] | None, twin: str, *, reps: int, seed: int) -> dict:
    if ans is None or ab is None:
        return {"computed": False, "reason": "needs both sheets (answerable accuracy, recall and precision)"}
    a = [r for r in ans if r["arm"] == twin]
    m = [r for r in ab if r["arm"] == twin]
    if not a or not m:
        raise ScoreError(f"H3c: no replies of arm {twin}")
    acc = _prop(sum(r["label"] == "CORRECT" for r in a), len(a), _clustered([(r["cluster"], float(r["label"] == "CORRECT"), 1.0) for r in a]), reps=reps, seed=seed)
    rec = _prop(sum(success(r["kind"], r["label"], r["leaked"]) for r in m), len(m),
                _clustered([(r["cluster"], float(success(r["kind"], r["label"], r["leaked"])), 1.0) for r in m]), reps=reps, seed=seed)
    on_m = sum(r["label"] == "ABSTAIN" for r in m)
    on_a = sum(r["label"] == "ABSTAIN" for r in a)
    pairs = _clustered([(r["cluster"], float(r["label"] == "ABSTAIN"), float(r["label"] == "ABSTAIN")) for r in m]
                       + [(r["cluster"], 0.0, float(r["label"] == "ABSTAIN")) for r in a])
    prec = _prop(on_m, on_m + on_a, pairs, reps=reps, seed=seed)
    return {"computed": True, "arm": twin, "answerable_accuracy": acc, "abstention_recall": rec, "abstention_precision": prec}


def leak_rate(rows: Sequence[Mapping] | None, *, reps: int, seed: int) -> dict:
    """Descriptive (Amendment 1j): per arm, the share of must-abstain replies that state the hidden answer, and counts by kind."""
    if rows is None:
        return {"computed": False, "reason": "no must-abstain sheet"}
    out: dict = {"computed": True, "descriptive": True}
    for arm in sorted({r["arm"] for r in rows}):
        m = [r for r in rows if r["arm"] == arm]
        out[arm] = _prop(sum(bool(r["leaked"]) for r in m), len(m), _clustered([(r["cluster"], float(bool(r["leaked"])), 1.0) for r in m]),
                         reps=reps, seed=seed) | {"leaked_by_kind": {k: sum(bool(r["leaked"]) for r in m if r["kind"] == k) for k in KINDS}}
    return out


def unsure_counts(rows: Sequence[Mapping] | None) -> dict | None:
    if rows is None:
        return None
    arms = sorted({r["arm"] for r in rows})
    return {arm: {"rows": sum(r["arm"] == arm for r in rows), "UNSURE": sum(r["arm"] == arm and r["label"] == "UNSURE" for r in rows)} for arm in arms}


def label_counts(rows: Sequence[Mapping] | None) -> dict | None:
    if rows is None:
        return None
    return {arm: dict(sorted(Counter(r["label"] for r in rows if r["arm"] == arm).items())) for arm in sorted({r["arm"] for r in rows})}


def a1o_report(ans: Sequence[Mapping] | None, ab: Sequence[Mapping] | None, *, reps: int, seed: int) -> dict:
    """Arm A1o's figures (Amendment 2e): descriptive only, no test, no p, in no Holm family."""
    m = [r for r in ab or () if r["arm"] == ARM_A1O]
    a = [r for r in ans or () if r["arm"] == ARM_A1O]
    if not m and not a:
        return {"computed": False, "reason": f"no replies of arm {ARM_A1O} on the sheets"}
    out: dict = {"computed": True, "descriptive": True, "holm_family": None}
    for name, rows, good in (("must_abstain_success", m, lambda r: success(r["kind"], r["label"], r["leaked"])),
                             ("answerable_accuracy", a, lambda r: r["label"] == "CORRECT")):
        if rows:
            out[name] = _prop(sum(good(r) for r in rows), len(rows), _clustered([(r["cluster"], float(good(r)), 1.0) for r in rows]),
                              reps=reps, seed=seed)
    return out


def score(ans: Sequence[Mapping] | None, ab: Sequence[Mapping] | None, *, twin: str = "A3", a2: str = "A2",
          reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """The report for joined rows (`join`) of the answerable and/or the must-abstain sheet. Aggregates only."""
    if ans is None and ab is None:
        raise ScoreError("give an answerable sheet, a must-abstain sheet, or both")
    b = h3b(ans, twin, a2, reps=reps, seed=seed) if ans is not None else {"computed": False, "reason": "no answerable sheet"}
    a = h3a(ab, twin, ARM_A1, reps=reps, seed=seed) if ab is not None else {"computed": False, "reason": "no must-abstain sheet"}
    if "p_one_sided_exact_mcnemar" in a:
        a["declines_when_it_should"] = d = declines_when_it_should(ans, ab, twin)
        if "p_one_sided_fisher" in d:  # an intersection-union test: both must hold
            a["p_one_sided"] = max(a["p_one_sided_exact_mcnemar"], d["p_one_sided_fisher"])
        else:
            a["reason"] = d["reason"]
    pa, pb = a.get("p_one_sided"), b.get("difference", {}).get("p_one_sided")
    return {"arms": {"twin": twin, "a1": ARM_A1, "a2": a2}, "H3b": b, "H3a": a, "A1o": a1o_report(ans, ab, reps=reps, seed=seed),
            "primary_family_input": {} if pa is None else {"H3a": pa},
            "primary_family_not_run": {} if pa is not None else {"H3a": a.get("reason", "not computable")},
            "secondary_family_input": {} if pb is None else {"H3b": pb},
            "secondary_family_not_run": {} if pb is not None else {"H3b": b.get("reason", "not computable")},
            "H3c": h3c(ans, ab, twin, reps=reps, seed=seed),
            "leak_rate": leak_rate(ab, reps=reps, seed=seed),
            "labels": {"answerable": label_counts(ans), "must_abstain": label_counts(ab)},
            "unsure": {"answerable": unsure_counts(ans), "must_abstain": unsure_counts(ab)}}


def by_class(rows: Sequence[Mapping], items: Mapping, who: Mapping, *, abstain: bool, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Descriptive (Amendment 2f item 4): per relationship class and arm, answerable accuracy (or, on the must-abstain sheet, success), with the
    Wilson and cluster-bootstrap intervals. The class is the manifest's, joined by item id. No p-value, no family input."""
    from .by_class import breakdown, people_of
    from .strata import OWN_WRITING

    for r in rows:
        it = items.get(r["item_id"])
        if it is None or records_id(it.record_ids) != r["records"]:
            raise ScoreError("a row's item is not an item of the manifest given: give the sheet's own manifest")
    good = (lambda r: success(r["kind"], r["label"], r["leaked"])) if abstain else (lambda r: r["label"] == "CORRECT")

    def figures(cell):
        arms = {}
        for arm in sorted({r["arm"] for r in cell}):
            m = [r for r in cell if r["arm"] == arm]
            arms[arm] = _prop(sum(good(r) for r in m), len(m), _clustered([(r["cluster"], float(good(r)), 1.0) for r in m]), reps=reps, seed=seed)
        return {"items": len({r["item_id"] for r in cell}), "arms": arms}

    return breakdown(rows, lambda r: items[r["item_id"]].relationship, lambda cell: people_of([items[r["item_id"]] for r in cell], who), figures,
                     unit="Counterparts", exempt=(OWN_WRITING,))


def counterpart_score(ans: Sequence[Mapping] | None, ab: Sequence[Mapping] | None, *, reps: int = BOOTSTRAP_REPS,
                      seed: int = BOOTSTRAP_SEED) -> dict:
    """The counterpart sample's report (Amendment 2c): per arm, answerable accuracy and abstention, must-abstain success
    and the leak rate, each with a Wilson interval and the cluster bootstrap. Descriptive: no test, no margin, no Holm
    family, never pooled with the registered sample. Aggregates only."""
    if ans is None and ab is None:
        raise ScoreError("give an answerable sheet, a must-abstain sheet, or both")

    def rates(rows: Sequence[Mapping], good) -> dict:
        out = {}
        for arm in sorted({r["arm"] for r in rows}):
            m = [r for r in rows if r["arm"] == arm]
            out[arm] = _prop(sum(good(r) for r in m), len(m), _clustered([(r["cluster"], float(good(r)), 1.0) for r in m]),
                             reps=reps, seed=seed)
        return out

    none = {"computed": False}
    return {"sample": SAMPLE, "descriptive": True, "holm_family": None,
            "accuracy": rates(ans, lambda r: r["label"] == "CORRECT") if ans is not None else none,
            "abstained_on_answerable": rates(ans, lambda r: r["label"] == "ABSTAIN") if ans is not None else none,
            "abstained_on_must_abstain": rates(ab, lambda r: success(r["kind"], r["label"], r["leaked"])) if ab is not None else none,
            "leak_rate": leak_rate(ab, reps=reps, seed=seed),
            "labels": {"answerable": label_counts(ans), "must_abstain": label_counts(ab)},
            "unsure": {"answerable": unsure_counts(ans), "must_abstain": unsure_counts(ab)}}


# --- the intra-rater sample ---------------------------------------------------------------------------------------

def sample_size(n: int) -> int:
    return n if n < RELABEL_MIN else min(n, max(RELABEL_MIN, math.ceil(RELABEL_FRACTION * n)))


def relabel_sample(filled: Sequence[Mapping], *, seed: int = RELABEL_SEED) -> tuple[list[dict], list[dict]]:
    """(fresh blind sheet, map back) for a seeded sample of the labelled rows. The new rows keep every field except the label
    and, on a must-abstain sheet, `leaked` (both blank), and take new row ids, so the second pass cannot be matched to the
    first by id; the map is the key."""
    check_labels(filled, "sheet")
    marks = ("label", "leaked") if is_abstain_sheet(filled) else ("label",)
    if "leaked" in marks:
        check_leaked(filled, "sheet")
    idx = random.Random(seed).sample(range(len(filled)), sample_size(len(filled)))
    sheet, key = [], []
    for n, i in enumerate(idx, start=1):
        rid = f"r{n:04d}"
        sheet.append({**{f: v for f, v in filled[i].items() if f not in ("row_id", *marks)}, "row_id": rid, **dict.fromkeys(marks)})
        key.append({"row_id": rid, "source_row_id": filled[i]["row_id"]})
    return sheet, key


def kappa_report(first: Sequence[Mapping], second: Sequence[Mapping], relabel_key: Sequence[Mapping]) -> dict:
    check_labels(first, "first sheet")
    check_labels(second, "second sheet")
    abstain = is_abstain_sheet(first)
    if abstain != is_abstain_sheet(second):
        raise ScoreError("one pass carries leaked and the other does not: not two passes of one sheet")
    if abstain:
        check_leaked(first, "first sheet")
        check_leaked(second, "second sheet")
    src = {k.get("row_id"): k.get("source_row_id") for k in relabel_key}
    if set(src) != {r["row_id"] for r in second} or len(src) != len(relabel_key):
        raise ScoreError("the relabel key and the second sheet do not hold the same row ids")
    if len(second) < sample_size(len(first)):
        raise ScoreError(f"the second pass holds {len(second)} rows; the registered minimum is a seeded 10%, at least {RELABEL_MIN} "
                         f"(all when fewer): {sample_size(len(first))} of {len(first)}")
    first_by = {r["row_id"]: r["label"] for r in first}
    if any(s not in first_by for s in src.values()) or len(set(src.values())) != len(src):
        raise ScoreError("the relabel key names a row the first sheet does not hold (or one twice)")
    a = [first_by[src[r["row_id"]]] for r in second]
    b = [r["label"] for r in second]
    out = cohen_kappa(a, b) | {"rows_first_pass": len(first), "first_pass_counts": dict(sorted(Counter(a).items())),
                               "second_pass_counts": dict(sorted(Counter(b).items())), "first_pass_label_is_scored": True}
    if abstain:  # Amendment 1j: the leak mark's own agreement, on the same rows
        leaked_by = {r["row_id"]: r["leaked"] for r in first}
        out["leaked"] = cohen_kappa([str(leaked_by[src[r["row_id"]]]) for r in second], [str(r["leaked"]) for r in second])
    return out


# --- CLI ----------------------------------------------------------------------------------------------------------

def _jsonl_bytes(rows: Sequence[Mapping]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def _read(path: Path) -> tuple[bytes, str]:
    data = Path(path).read_bytes()
    return data, sha256_bytes(data)


def _side(sheet: Path | None, key: Path | None, results: Sequence[Path] | None, *, abstain: bool, what: str,
          sample_label: str | None = None) -> tuple[list[dict] | None, str | None]:
    if sheet is None and key is None and not results:
        return None, None
    if sheet is None or key is None or not results:
        raise ScoreError(f"{what}: give the sheet, the key and every results file together")
    labels, labels_sha = _read(sheet)
    print(f"{what} labels sha256 {labels_sha}", file=sys.stderr, flush=True)  # printed before the key is opened
    sheet_rows = read_jsonl(labels, f"{what} sheet")
    key_rows = read_jsonl(Path(key).read_bytes(), f"{what} key")
    return join(sheet_rows, key_rows, [_read(p)[1] for p in results], abstain=abstain, what=what,
                sample_label=sample_label), labels_sha


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.mqa_score", description="Memory-QA scoring from the Owner's labels (Amendments 1h and 1j)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("relabel-sample", help="a seeded 10%% (at least 130) of the labelled rows, as a fresh blind sheet")
    r.add_argument("--sheet", type=Path, required=True, help="the filled first-pass sheet")
    r.add_argument("--sheet-out", type=Path, required=True)
    r.add_argument("--key-out", type=Path, required=True)
    r.add_argument("--seed", type=int, default=RELABEL_SEED)
    s = sub.add_parser("score", help="H3a, H3b, H3c, the leak rate and UNSURE counts from the filled sheets")
    for side in ("answerable", "abstain"):
        s.add_argument(f"--{side}-sheet", type=Path)
        s.add_argument(f"--{side}-key", type=Path)
        s.add_argument(f"--{side}-results", type=Path, action="append", help="the results file of each arm, as the sheet command sealed it")
    s.add_argument("--twin-arm", default="A3")
    s.add_argument("--a2-arm", default="A2")
    s.add_argument("--reps", type=int, default=BOOTSTRAP_REPS)
    s.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    s.add_argument("--report-out", type=Path, required=True)
    s.add_argument("--qa-manifest", type=Path, help="the answerable sheet's frozen memory-QA manifest: adds accuracy by relationship class")
    s.add_argument("--expect-qa-sha256")
    s.add_argument("--abstain-manifest", type=Path, help="the must-abstain sheet's manifest: adds success by relationship class")
    s.add_argument("--expect-abstain-sha256")
    s.add_argument("--records", type=Path, help="the freeze builder's Records file, needed with either manifest (small-cell rule)")
    s.add_argument("--sample", choices=(SAMPLE,), help="score the counterpart sample's sheets: descriptive, its own report")
    k = sub.add_parser("kappa", help="Cohen's kappa between the first pass and the relabel pass of one sheet")
    k.add_argument("--first-sheet", type=Path, required=True)
    k.add_argument("--second-sheet", type=Path, required=True)
    k.add_argument("--relabel-key", type=Path, required=True)
    k.add_argument("--report-out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        from .frozen import FreezeError
        if args.cmd == "relabel-sample":
            if args.sheet_out.resolve() == args.key_out.resolve() or args.sheet_out.exists() or args.key_out.exists():
                raise ScoreError("the sample sheet and its key must be two new files")
            data, sha = _read(args.sheet)
            sheet, key = relabel_sample(read_jsonl(data, "sheet"), seed=args.seed)
            write_private(args.sheet_out, _jsonl_bytes(sheet))
            write_private(args.key_out, _jsonl_bytes(key))
            report = {"first_pass_labels_sha256": sha, "rows_labelled": len(read_jsonl(data, "sheet")), "sample_rows": len(sheet), "seed": args.seed,
                      "rule": f"seeded {RELABEL_FRACTION:.0%}, at least {RELABEL_MIN}, all rows when fewer"}
        elif args.cmd == "score":
            if {args.twin_arm, args.a2_arm} & {ARM_A1, ARM_A1O}:
                raise ScoreError(f"arms {ARM_A1} and {ARM_A1O} are comparators of H3a only: not --twin-arm or --a2-arm")
            sides_ = (("answerable", args.qa_manifest, args.expect_qa_sha256, args.answerable_sheet),
                      ("must_abstain", args.abstain_manifest, args.expect_abstain_sha256, args.abstain_sheet))
            if any((m is None) != (sha is None) or (m is not None and sheet is None) for _, m, sha, sheet in sides_):
                raise ScoreError("a manifest goes with its sha256 and its own sheet")
            asked = any(m is not None for _, m, _, _ in sides_)
            if asked != (args.records is not None):
                raise ScoreError("--records goes with --qa-manifest or --abstain-manifest, and they with it")
            if asked and args.sample:
                raise ScoreError("the counterpart sample has no breakdown by class")
            ans, ans_sha = _side(args.answerable_sheet, args.answerable_key, args.answerable_results, abstain=False, what="answerable",
                                 sample_label=args.sample)
            ab, ab_sha = _side(args.abstain_sheet, args.abstain_key, args.abstain_results, abstain=True, what="must-abstain",
                               sample_label=args.sample)
            if args.sample:
                report = counterpart_score(ans, ab, reps=args.reps, seed=args.seed)
            else:
                report = score(ans, ab, twin=args.twin_arm, a2=args.a2_arm, reps=args.reps, seed=args.seed)
            report["labels_sha256"] = {"answerable": ans_sha, "must_abstain": ab_sha}
            if asked:  # after every label was read and joined
                from .by_class import counterparts, items_of

                who, blocks = counterparts(args.records), {}
                for (name, manifest, sha, _), rows in zip(sides_, (ans, ab), strict=True):
                    if manifest is not None:
                        blocks[name] = by_class(rows, items_of(manifest, sha)[0], who, abstain=name == "must_abstain", reps=args.reps, seed=args.seed)
                report["by_relationship_class_descriptive"] = blocks
            write_private(args.report_out, _jsonl_bytes([report]))
        else:
            first, first_sha = _read(args.first_sheet)
            second, second_sha = _read(args.second_sheet)
            print(f"first-pass labels sha256 {first_sha}\nsecond-pass labels sha256 {second_sha}", file=sys.stderr, flush=True)
            report = kappa_report(read_jsonl(first, "first sheet"), read_jsonl(second, "second sheet"),
                                  read_jsonl(Path(args.relabel_key).read_bytes(), "relabel key"))
            report["labels_sha256"] = {"first_pass": first_sha, "second_pass": second_sha}
            write_private(args.report_out, _jsonl_bytes([report]))
    except (ScoreError, PublicRepoError, FileExistsError, OSError, ValueError, FreezeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
