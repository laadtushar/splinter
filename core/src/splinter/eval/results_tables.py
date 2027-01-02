"""The paper's results tables (docs/research/paper-draft.md section 6), from the scorers' reports.

  python -m splinter.eval.results_tables --rating rating_score.json --h2a h2a.json --h2b h2b.json --mqa mqa_score.json \\
      --decisions decisions_score.json --decisions-b decisions_b_score.json [other reports, see --help] --out results.md

**It computes no statistic.** Every number is copied from a scorer's report. The one thing done here is the Holm step over the
primary and secondary families, by the scorers' own `rating_score.holm_family` on the reports' `*_family_input`; the
elicitation family's adjusted p and verdicts are `decisions score`'s. The secondary family holds H4 once per stratum, and only
the rating report names the strata, so without it no secondary p is adjusted and no secondary verdict is given.

**Verdicts.** "held" needs the registered condition (the direction, or the scorer's own interval verdict) and, for a family
member, a Holm-adjusted p the family code rejects at its level. A hypothesis that did not run, or whose report is not given or
not found, is printed as "not run" with the reason.

**Aggregates only.** Fields are picked by name: nothing else of a report is read into the output, so a per-rater, per-item or text
field cannot reach it. A value used as a number must be a number; a reason must be worded as a scorer words it (otherwise it is
withheld); an arm or a stratum must be a known arm or a lower-case class name. A registered H4 stratum with fewer than
`data_counts.MIN_GROUP` raters shows its name and whether Holm rejects, and no figure. The output holds no path or file name, only each
input's sha256, so the same inputs give the same bytes. It may go in a public repository; it is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..twin.leak import FLAG_OUTCOMES, OWNER_CHAT_KINDS
from . import by_class, decisions, mqa_score
from .data_counts import ERASED, MIN_GROUP, RETEST_INSTRUMENTS, SOURCE_KINDS
from .h2a import NO_CHECK
from .rating_score import holm_family
from .strata import POOL_GROUPS

ARMS = tuple(sorted(set(decisions.ARMS) | {"A0o", "A1", "A1o", "A2", "A3", "A3o"}))
NOT_WRITTEN = "not written by any scorer"
POOLS = (*POOL_GROUPS, by_class.MIXED, by_class.UNKNOWN)
STYLE_AND_QA_KINDS = ("style_pairwise", "style_topic", "memory_qa")  # a manifest's item kinds; only these are printed
ABSTAIN_KINDS = ("future_leak", "historical_state", "pre_knowledge")

# flag: (what the report is, the command that writes it)
INPUTS = {
    "rating": ("rating report", "rating_score score"),
    "h2a": ("H2a report", "s9_grader h2a"),
    "h2a-a3o": ("A3o descriptive grounding report", "s9_grader h2a on A3o's replies"),
    "h2b": ("H2b report", "s9_grader h2b-score"),
    "mqa": ("memory-QA report", "mqa_score score"),
    "decisions": ("decision-arm report", "decisions score"),
    "decisions-b": ("B-arm decision report", "decisions score, B arms"),
    "decisions-sensitivity": ("flagged-items sensitivity report", "decisions score --drop-flagged"),
    "probes": ("probes report", "probes score"),
    "audit": ("A3 memorisation audit report", "voice.audit"),
    "w1-audit": ("W1 memorisation audit report", "voice.audit --a3-adapter"),
    "h2a-validation": ("H2a instrument validation report", "h2a validate"),
    "h2a-missed": ("missed-facts report", "h2a missed-score"),
    "mqa-kappa": ("answerable-sheet kappa report", "mqa_score kappa"),
    "abstain-kappa": ("must-abstain-sheet kappa report", "mqa_score kappa"),
    "counterpart": ("counterpart-sample report", "mqa_score score --sample counterpart"),
    "mixed-model": ("estimation-model report", "mixed_model.R"),
    "freeze-counts": ("frozen-set counts", "testset --counts-out"),
    "dev-counts": ("development-set counts", "devset build --counts-out"),
    "qa-counts": ("memory-QA counts", "frozen_qa build --counts-out"),
    "opinion-counts": ("opinion prompt counts", "opinions build --counts-out"),
    "abstain-manifest": ("must-abstain manifest (only its counts are read)", "must_abstain build"),
    "data-counts": ("data counts report", "data_counts"),
    "leak-audit": ("held-out leak audit report", "eval.leak_audit"),
    "real-decisions": ("real-Decisions report", "real_decisions score"),
    "habit-probe": ("habit-probe report", "habit_probe score"),
}

# Every wording a scorer gives a reason in. Anything else is withheld: a reason is the only text a report could carry through.
_ARM = "(?:" + "|".join(re.escape(a) for a in sorted(ARMS, key=len, reverse=True)) + ")"
_ARMS_AND = rf"{_ARM}(?: and {_ARM})*"
_KEY_HOLDS = rf"\(the key holds \[(?:'{_ARM}'(?:, '{_ARM}')*)?\]\)"
REASONS = tuple(re.compile(p) for p in (
    r"not computable",
    r"not computable: fewer than 2 values",
    r"not computable: fewer than 2 source exchanges",
    r"not computable: the values have no spread",
    r"not computable: a group has fewer than 2 values",
    r"not computable: neither group has any spread",
    r"not computable: no stable item",
    r"not computable: the vignettes have no spread",
    r"not run: no topic trial was rated",
    r"not run: no topic trial was answered no",
    r"not run: no rated pair",
    r"not run: H8 needs at least \d+ strangers, this arm has \d+",
    r"H1 needs at least \d+ Grantees with \d+ completed trials in both A0 and A3, and this run has \d+: p = 1",
    r"no claim to score",
    re.escape(NO_CHECK),
    r"no flagged claim to score",
    r"incomplete: some replies have no extraction",
    rf"no replies of arm {_ARM} on the (?:answerable|must-abstain) sheet {_KEY_HOLDS}",
    r"no (?:answerable|must-abstain) sheet",
    rf"no reply file for {_ARMS_AND}",
    r"no B arm in this run",
    rf"no labelled absence-probe replies of arm {_ARMS_AND}",
    r"the probe report did not score H10a",
    re.escape(decisions.H10A_ABSENT),
))
WITHHELD = "reason withheld (not worded as a scorer words it)"


class TablesError(ValueError):
    """An input this command refuses; names the flag and a field, never a value."""


# --- safe values ---------------------------------------------------------------------------------------------------

def num(x, what: str = "a number"):
    """`x` when it is a number, a bool or None; anything else is refused, so no text reaches a numeric cell."""
    if x is None or (isinstance(x, (int, float)) and not isinstance(x, bool)):
        return x
    raise TablesError(f"{what} is not a number")


def fmt(x, what: str = "a number") -> str:
    x = num(x, what)
    if x is None:
        return "not computable"
    if isinstance(x, int):
        return str(x)
    return "not computable" if not math.isfinite(x) else f"{x:.4f}"


def fmt_p(x) -> str:
    x = num(x, "a p-value")
    return "not computable" if x is None or not math.isfinite(x) else f"{x:.4g}"


def interval(x, level: str) -> str:
    if x is None:
        return "not computable"
    if not isinstance(x, list) or len(x) != 2:
        raise TablesError("an interval is not a pair")
    return f"{level} [{fmt(x[0])}, {fmt(x[1])}]"


def reason(text) -> str:
    return text if isinstance(text, str) and any(r.fullmatch(text) for r in REASONS) else WITHHELD


def arm(x) -> str:
    if x not in ARMS:
        raise TablesError("an arm name is not a known arm")
    return x


def month(x) -> str:
    if not isinstance(x, str) or not re.fullmatch(r"\d{4}-\d{2}", x):
        raise TablesError("T is not a month")
    return x


def stratum(x) -> str:
    if not isinstance(x, str) or not re.fullmatch(r"[a-z_]{1,40}", x):
        raise TablesError("a stratum name is not a lower-case class name")
    return x


def sha(x) -> str:
    if not isinstance(x, str) or not re.fullmatch(r"[0-9a-f]{64}", x):
        raise TablesError("a sha256 is not 64 hex digits")
    return x


def count(x) -> str:
    if type(x) is not int:
        raise TablesError("a count is not a whole number")
    return str(x)


def day(x) -> str:
    if not isinstance(x, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", x):
        raise TablesError("E is not a date")
    return x


HIDDEN = f"not shown: below {MIN_GROUP} raters"


def small(raters_) -> bool:
    """Fewer raters than the repo's small-group minimum: no figure of the cell is printed."""
    return int(count(raters_)) < MIN_GROUP


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(r) + " |" for r in rows), ""]


# --- the reports ---------------------------------------------------------------------------------------------------

class Reports:
    def __init__(self, paths: Mapping[str, Path | None]):
        self.data: dict[str, dict] = {}
        self.sha: dict[str, str] = {}
        self.why: dict[str, str] = {}  # flag -> why there is no report
        for flag, (what, _) in INPUTS.items():
            path = paths.get(flag)
            if path is None:
                self.why[flag] = f"no {what} was given (--{flag})"
                continue
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                self.why[flag] = f"the {what} was not found (--{flag})"
                continue
            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError:
                raise TablesError(f"--{flag}: not one JSON object") from None
            if not isinstance(body, dict):
                raise TablesError(f"--{flag}: not one JSON object")
            self.data[flag], self.sha[flag] = body, hashlib.sha256(raw).hexdigest()
        d = self.data
        if "sensitivity_run" in d.get("decisions", {}) or "sensitivity_run" in d.get("decisions-b", {}):
            raise TablesError("a sensitivity run cannot be the main decision report (give it as --decisions-sensitivity)")
        if "h2a" in d and "h2a" not in d["h2a"]:  # `h2a score` prints the block itself
            d["h2a"] = {"h2a": d["h2a"]}
        for flag, expected in (("h2a", "A3"), ("h2b", "A3"), ("h2a-a3o", "A3o")):
            got = d.get(flag, {}).get("arm")
            if flag in d and (got != expected if flag == "h2a-a3o" else got not in (None, expected)):
                del d[flag]
                self.why[flag] = f"the {INPUTS[flag][0]} is not of arm {expected}"
        if "mqa" in d and d["mqa"].get("arms", {}).get("twin") != "A3":
            del d["mqa"]
            self.why["mqa"] = "the memory-QA report's Twin is not arm A3, the arm H3a to H3c are registered on"
        for flag, item_set in (("real-decisions", "real_decisions"), ("habit-probe", "habit_probe")):
            if flag in d and d[flag].get("item_set") != item_set:
                raise TablesError(f"--{flag}: not a report of the {item_set} set")
        if "leak-audit" in d and "decisions-sensitivity" in d:
            audited, dropped = d["leak-audit"]["sha256"]["flagged_ids"], d["decisions-sensitivity"]["sensitivity_run"]["flagged_ids_sha256"]
            if sha(audited) != sha(dropped):
                raise TablesError("--decisions-sensitivity did not drop the ids --leak-audit flagged (flagged_ids sha256 differs)")
        if d.get("h2a", {}).get("route", "owner") != "owner":  # only `h2a fallback-score` writes a route
            raise TablesError("--h2a: its route is not one `h2a` writes")
        if "h2a" in d and "h2a-validation" in d:
            want = d["h2a-validation"].get("h2a_scoring_route")
            if want not in ("instrument", "owner"):
                raise TablesError("--h2a-validation: h2a_scoring_route is neither instrument nor owner")
            if want != ("owner" if self.owner_marked() else "instrument"):
                raise TablesError("--h2a was not made by the route --h2a-validation names (h2a_scoring_route)")

    def get(self, flag: str) -> dict | None:
        return self.data.get(flag)

    def owner_marked(self) -> bool:
        """H2a from the Owner's own verdicts (`h2a fallback-score`): the instrument failed its gate."""
        return self.data.get("h2a", {}).get("route") == "owner"


# --- the families --------------------------------------------------------------------------------------------------

# family: the reports that can put a member in it, and the block that holds the lists
SOURCES = {
    "primary": {"H1": ("rating", None), "H2a": ("h2a", "h2a"), "H3a": ("mqa", None), "H5": ("decisions", None)},
    "secondary": {"H2b": ("h2b", "h2b"), "H3b": ("mqa", None), "H5b": ("decisions", None), "H6a": ("decisions-b", None),
                  "H6b": ("decisions-b", None)},  # every other secondary member is the rating report's
}


def member(rep: Reports, family: str, name: str) -> tuple[float | None, str | None]:
    """(the member's unadjusted p, None) or (None, why it did not run)."""
    flag, block = SOURCES[family].get(name, ("rating", None))
    if flag == "decisions-b" and rep.get(flag) is None and "h6_tests" in (rep.get("decisions") or {}):
        flag = "decisions"  # one seal and one run held the B arms too
    report = rep.get(flag)
    if report is None:
        return None, rep.why[flag]
    if block:
        report = report[block]
    not_run = report.get(f"{family}_family_not_run", {})
    if name in not_run:
        return None, reason(not_run[name])
    p = report.get(f"{family}_family_input", {}).get(name)
    if p is None:
        return None, f"the {INPUTS[flag][0]} holds no p for it"
    return num(p, f"--{flag}: the p of a family member"), None


class Family:
    def __init__(self, rep: Reports, name: str, members: Sequence[str], strata: Sequence[str] | None):
        self.p, self.why = {}, {}
        for m in members:
            p, why = member(rep, name, m)
            if why is None:
                self.p[m] = p
            else:
                self.why[m] = why
        self.holm = holm_family(self.p, name, strata) if strata is not None else None

    def adjusted(self, m: str) -> str:
        return "not adjusted (no rating report)" if self.holm is None else fmt_p(self.holm["adjusted"][m])

    def rejects(self, m: str) -> bool | None:
        return None if self.holm is None else m in self.holm["reject_at_0.05"]


def verdict(condition: bool, rejects: bool | None, *, held: str = "held") -> str:
    if rejects is None:
        return "undecided (no rating report)"
    if condition and rejects:
        return held
    if condition:
        return f"not {held} (adjusted p not rejected)"
    return f"not {held} (registered condition not met)" if rejects else f"not {held}"


# --- the test rows -------------------------------------------------------------------------------------------------

TEST_HEADER = ("Id", "Registered rule", "Estimate", "Interval", "Test statistic", "n", "p (unadjusted)", "p (Holm)", "Verdict")

RULES = {
    "H1": "A0 detected more often than A3; adjusted p < .05",
    "H1b": "90% CI of A3 accuracy inside 40% to 60% (TOST)",
    "H1t": "H1's contrast on own-writing topic trials; adjusted p < .05",
    "H2a": "upper bound of the ungrounded-fact rate <= 5%; Holm-adjusted decision",
    "H2b": "lower bound of claim-check precision >= .90",
    "H3a": "A3 abstains correctly more often than A1, and declines must-abstain items more often than answerable ones; adjusted p < .05, difference > 0",
    "H3b": "lower bound of A3 - A2 >= -5 pp; A2's own accuracy above 5%",
    "H4": "A3 preferred over A2 in > 50% of pairs; adjusted p < .05",
    "H5": "normalised accuracy above 0.75, H5b holds, retest at least .75; adjusted p < .05",
    "H5b": "E0 beats A0 and the majority class; adjusted p < .05",
    "H6a": "B1 beats E0 by >= 5 pp; adjusted p < .05",
    "H6b": "B3 does not beat B1; falsified if significantly better",
    "H7": "A3o and A3 differ (two-sided); adjusted p < .05",
    "H8": "two-sided; adjusted p < .05",
    "confidence_AUC": "A0 against A3, two-sided",
    "ranking_mean_rank": "A0 against A3, two-sided",
    "H9": "E3 agrees more than E0; adjusted p < .05",
    "H9a": "E3 agrees more than Clen; adjusted p < .05",
    "H10": "W1 does not beat E3; falsified if significantly better",
    "H10a": "W1 answers absence probes more often than E3; adjusted p < .05",
}


def rule(h: str) -> str:
    return RULES[h.split(":")[0]]


def not_run_row(h: str, why: str) -> list[str]:
    return [h, rule(h), f"not run: {why.removeprefix('not run: ')}", "-", "-", "-", "-", "-", "not run"]


def row(fam: Family, h: str, estimate: str, ci: str, n: str, condition: bool, *, stat: str = NOT_WRITTEN, **kw) -> list[str]:
    return [h, rule(h), estimate, ci, stat, n, fmt_p(fam.p[h]), fam.adjusted(h), verdict(condition, fam.rejects(h), **kw)]


def t_stat(r: Mapping) -> str:
    return f"t {fmt(r['t'])}" + (f", df {fmt(r['df'])}" if "df" in r else "")


def discordant(r: Mapping) -> str:
    return f"discordant {fmt(r['better_only'])} and {fmt(r['other_only'])}"


def diff_interval(t: Mapping) -> str:
    """A scorer's 95% interval of a paired difference; an older report holds none."""
    return interval(t["difference_ci95"], "95%") if "difference_ci95" in t else NOT_WRITTEN


def raters(n) -> str:
    return f"{fmt(n)} raters"


def paired(r: Mapping, names: tuple[str, str], diff_key: str) -> str:
    a, b = names
    return f"{a} {fmt(r['accuracy_' + a])}, {b} {fmt(r['accuracy_' + b])}, {a} - {b} {fmt(r[diff_key])}"


def above(x, bar: float = 0.0) -> bool:
    return num(x) is not None and x > bar


def test_row(rep: Reports, fam: Family, h: str) -> list[str]:
    """One family member's row (the primary and secondary families)."""
    if h in fam.why:
        return not_run_row(h, fam.why[h])
    rating, h2a, mqa, dec = rep.get("rating"), rep.get("h2a"), rep.get("mqa"), rep.get("decisions")
    if h in ("H1", "H1t"):
        r = rating[h]
        if h == "H1" and small(r["raters"]):  # with the minimum of 5, H1 has a row with one or two Grantees: no figure of theirs
            return [h, rule(h), HIDDEN, HIDDEN, "-", HIDDEN, fmt_p(fam.p[h]), fam.adjusted(h), verdict(False, fam.rejects(h))]
        return row(fam, h, paired(r, ("A0", "A3"), "mean_difference_A0_minus_A3"), interval(r["ci95_two_sided"], "95%"), raters(r["raters"]),
                   above(r["mean_difference_A0_minus_A3"]), stat=t_stat(r))
    if h == "H1b":
        r = rating[h]
        return row(fam, h, f"A3 {fmt(r['mean'])}", interval(r["ci90"], "90%"), raters(r["n"]), r["equivalent"] is True)
    if h == "H2a":
        r = h2a["h2a"]
        s = r["sample"]
        ci = f"95% one-sided upper bound {fmt(r['upper_bound'])}"
        if "holm" in r:
            ci += f"; at Holm level {fmt(r['holm']['confidence'])}: {fmt(r['holm']['upper_bound'])}"
        n = f"{fmt(s['claims'])} claims in {fmt(s['replies_with_claims'])} replies"
        estimate = f"rate {fmt(s['rate'])} ({fmt(s['events'])} ungrounded)"
        stat = f"exact binomial, effective n {fmt(s['n_effective'])}"
        if c := r.get("judge_check"):  # Amendment 2k item 4: both bounds, and the p in the next column is the larger of the two
            estimate += f"; with the judge's check {fmt(c['sample']['rate'])}"
            ci += f"; with the judge's check {fmt(c['upper_bound'])}" + (f", at Holm level {fmt(c['holm_upper_bound'])}" if "holm_upper_bound" in c else "")
            stat += (f", p {fmt_p(r['p_value_registered'])}; with the judge's check effective n {fmt(c['sample']['n_effective'])}, "
                     f"p {fmt_p(r['p_value_corrected'])}")
        return row(fam, h, estimate, ci, n, r["passed_unadjusted"] is True, stat=stat)
    if h == "H2b":
        r = rep.get("h2b")["h2b"]
        s = r["sample"]
        n = f"{fmt(s['claims'])} flagged claims in {fmt(s['replies_with_claims'])} replies"
        return row(fam, h, f"precision {fmt(s['rate'])} ({fmt(s['events'])} confirmed)", f"95% lower bound {fmt(r['lower_bound'])}", n, r["passed"] is True,
                   stat=f"exact binomial, effective n {fmt(s['n_effective'])}")
    if h == "H3a":
        r = mqa[h]
        ok, d = r["successes"], r["declines_when_it_should"]
        declined = {k: "{} of {}".format(*map(fmt, d["declined"][k])) for k in ("must_abstain", "answerable")}
        return row(fam, h, f"A3 {fmt(ok['A3'])}, A1 {fmt(ok['A1'])} successes; difference {fmt(r['difference'])}; A3 declines "
                           f"{declined['must_abstain']} must-abstain and {declined['answerable']} answerable items; "
                           f"A3's accuracy on the answerable items {fmt(d['answerable_accuracy'])}", diff_interval(r),
                   f"{fmt(r['items'])} items", above(r["difference"]),
                   stat=f"McNemar p {fmt(r['p_one_sided_exact_mcnemar'])}, discordant {fmt(r['discordant']['only_A3'])} and "
                        f"{fmt(r['discordant']['only_A1'])}; Fisher p {fmt(d['p_one_sided_fisher'])}")
    if h == "H3b":
        r = mqa[h]
        d = r["difference"]
        acc = ", ".join(f"{a} {fmt(r['accuracy'][a]['estimate'])}" for a in ("A3", "A2"))
        out = row(fam, h, f"{acc}; A3 - A2 {fmt(d['estimate'])}", f"95% one-sided lower bound {fmt(d['lower_one_sided_95'])}", f"{fmt(r['items'])} items",
                  d["falsified"] is False, stat="studentised bootstrap over source exchanges")
        if str(d.get("rule", "")).startswith("not interpretable"):
            out[-1] = "not interpretable (A2's own accuracy may be 5% or less)"
        return out
    if h.startswith("H4:"):
        s = stratum(h.split(":", 1)[1])
        if s == "pooled":
            r = rating["H4"]["pooled"]
            return row(fam, h, f"share for A3 {fmt(r['share_A3'])}", interval(r["ci95_two_sided"], "95%"), raters(r["raters"]), above(r["share_A3"], 0.5))
        r = rating["H4_own_writing"] if s == "own_writing" else rating["H4"]["strata"][s]
        if small(r["raters"]):  # Amendment 2h item 6: only the verdict
            return [h, rule(h), HIDDEN, HIDDEN, "-", HIDDEN, "-", "-", "held (Holm rejects)" if fam.rejects(h) else "not held (Holm does not reject)"]
        ci = f"Wilson {interval(r['ci95_two_sided'], '95%')}" if "ci95_two_sided" in r else NOT_WRITTEN
        return row(fam, h, f"share for A3 {fmt(r['share_A3'])}", ci, f"{fmt(r['pairs'])} pairs, {raters(r['raters'])}",
                   above(r["share_A3"], 0.5))
    if h == "H5":
        r = dec["h5_test"]
        out = row(fam, h, f"normalised accuracy {fmt(r['value'])} (A3 {fmt(r['value'] * r['owner_retest_agreement'])}, retest {fmt(r['owner_retest_agreement'])})",
                  f"95% one-sided lower bound {fmt(r['lower_95_one_sided'])}",
                  f"{fmt(dec['items'])} vignettes, {fmt(dec['stable_items'])} stable", r["passed_unadjusted"] is True,
                  stat=f"studentised bootstrap p {fmt(r['p_bootstrap'])}; H5b p {fmt(r['p_h5b'])}")
        if r["interpretable"] is not True:
            out[-1] = f"not interpretable (retest below {fmt(r['min_retest'])})"
        return out
    if h == "H5b":
        r = dec["h5b_test"]
        a, m = r["vs_A0"], r["vs_majority"]
        return row(fam, h, f"E0 - A0 {fmt(a['difference'])}; E0 - majority {fmt(m['difference'])}", f"E0 - A0 {diff_interval(a)}; E0 - majority {diff_interval(m)}", f"{fmt(a['n'])} stable items",
                   above(a["difference"]) and above(m["difference"]), stat=f"McNemar: A0 {discordant(a)}; majority {discordant(m)}")
    if h in ("H6a", "H6b"):
        b = rep.get("decisions-b") or dec
        r = b["h6_tests"][h]
        head = f"{'B1 - E0' if h == 'H6a' else 'B3 - B1'} {fmt(r['difference'])}"
        if h == "H6a":
            big = r["difference_at_least_5pp"] is True
            out = row(fam, h, head, diff_interval(r), f"{fmt(r['n'])} stable items", big, stat=f"McNemar, {discordant(r)}")
            if not big and fam.rejects(h):
                out[-1] = "not held (significant, below the registered 5 points)"
            return out
        out = row(fam, h, head, diff_interval(r), f"{fmt(r['n'])} stable items", True, stat=f"McNemar, {discordant(r)}")
        worse = fam.rejects(h)
        if worse is not None:
            out[-1] = "falsified" if worse and above(r["difference"]) else "not falsified (this does not show B3 and B1 are equal)"
        return out
    if h == "H7":
        r = rating[h]
        return row(fam, h, paired(r, ("A3o", "A3"), "mean_difference_A3o_minus_A3"), interval(r["ci95"], "95%"), raters(r["raters"]), True, stat=t_stat(r))
    if h.startswith("H8:"):
        _, a, against = h.split(":")
        r = rating["H8"][arm(a)]
        if against == "chance":
            return row(fam, h, f"stranger accuracy {fmt(r['stranger_accuracy'])} (chance 0.5)", interval(r["stranger_ci95"], "95%"),
                       f"{fmt(r['strangers'])} strangers", True)
        return row(fam, h, f"strangers {fmt(r['stranger_accuracy'])}, Grantees {fmt(r['grantee_accuracy'])}, difference {fmt(r['difference_strangers_minus_grantees'])}",
                   interval(r["difference_ci95"], "95%"), f"{fmt(r['strangers'])} strangers, {fmt(r['grantees'])} Grantees", True)
    if h == "confidence_AUC":
        r = rating["confidence"]
        return row(fam, h, f"AUC A0 {fmt(r['auc_A0'])}, A3 {fmt(r['auc_A3'])}, A0 - A3 {fmt(r['mean_difference_A0_minus_A3'])}",
                   interval(r["ci95"], "95%"), raters(r["raters"]), True, held="different")
    if h == "ranking_mean_rank":
        r = rating["ranking"]["contrast_A0_minus_A3_mean_rank"]
        return row(fam, h, f"mean rank A0 - A3 {fmt(r['mean_difference'])}", interval(r["ci95"], "95%"), raters(r["raters"]), True, held="different")
    raise TablesError("a family member has no table row")


def elicitation_rows(rep: Reports, names: Sequence[str]) -> list[list[str]]:
    dec = rep.get("decisions")
    out = []
    for h in names:
        if dec is None:
            out.append(not_run_row(h, rep.why["decisions"]))
            continue
        t = dec["tests"][h]
        if t.get("scored", True) is not True:
            out.append(not_run_row(h, reason(t.get("reason"))))
            continue
        if h == "H10":
            v = "falsified" if t["falsified"] is True else "not falsified"
        else:
            v = "held" if t["passed"] is True else "not held"
        first, second = (arm(a) for a in (decisions.H10A_ARMS if h == "H10a" else " vs ".join(decisions.TESTS[h])).split(" vs "))
        unit = "absence probes" if h == "H10a" else "stable items"
        out.append([h, rule(h), f"{first} - {second} {fmt(t['difference'])}",
                    diff_interval(t), f"McNemar, {discordant(t)}", f"{fmt(t['n'])} {unit}", fmt_p(t["p_one_sided"]), fmt_p(t["p_holm"]), v])
    return out


# --- the data counts (`data_counts`) -----------------------------------------------------------------------------------

def counted(rep: Reports, block: str, value) -> str:
    """A cell from one block of the data counts report, or why there is none."""
    c = rep.get("data-counts")
    if c is None:
        return f"not run: {rep.why['data-counts']}"
    return value(c[block]) if block in c else f"not run: the data counts report was made without the {block.replace('_', ' ')} inputs"


def by_source(sources: Mapping, cell) -> str:
    """Read by the parsers' source kinds only, so no other key of the report is ever printed."""
    return "; ".join(f"{k} {cell(sources[k])}" for k in SOURCE_KINDS if k in sources) or "none"


def outcomes(s: Mapping) -> str:
    return (f"written {count(s['written'])}, Vault {count(s['vault'])}, dropped for consent {count(s['dropped_by_consent'])}, "
            f"dropped by rule {count(s['dropped_by_rule'])}")


def months_covered(s: Mapping) -> str:
    return (f"{month(s['first_month'])} to {month(s['last_month'])} ({count(s['months_before_t'])} months before T, "
            f"{count(s['months_from_t'])} from T)")


def withdrawals(w: Mapping) -> str:
    erased = w["erased"]
    out = f"Grantees {count(w['grantees'])}, strangers {count(w['strangers'])}; "
    if erased is None:
        return out + f"erased counts withheld (fewer than {MIN_GROUP} Grantees withdrew)"
    return out + "erased from Grantees: " + ", ".join(f"{name} {count(erased[name])}" for name in ERASED)


def retest(r: Mapping) -> str:
    """Per instrument and over all of them; read by the package's instrument names only."""
    got = [(k, r[k]) for k in RETEST_INSTRUMENTS if k in r]
    total = {f: sum(int(count(c[f])) for _, c in got) for f in ("items", "same", "ratings", "ratings_within_one")}

    def one(c: Mapping) -> str:
        near = f", {count(c['ratings_within_one'])} of {count(c['ratings'])} ratings within one point" if c["ratings"] else ""
        return f"{count(c['same'])} of {count(c['items'])} the same{near}"

    return f"all: {one(total)}; " + "; ".join(f"{k}: {one(c)}" for k, c in got)


def guard(g: Mapping) -> str:
    out = "passed" if g["passed"] is True else "FAILED"
    out += (f". Manifest ids: in {count(g['trace_rows_with_manifest_id'])} of {count(g['trace_rows'])} retrieval trace rows and "
            f"{count(g['export_rows_with_manifest_id'])} of {count(g['export_rows'])} export rows "
            f"({count(g['evaluation_rows_not_checked'])} rows of the evaluation index, which holds the frozen set by design, not checked). Canary: ")
    c = g["canaries"]
    return out + ("not checked, no canary was given" if c is None else f"{count(c['found'])} of {count(c['planted'])} planted found")


# --- the sections --------------------------------------------------------------------------------------------------

def missing(rep: Reports, flag: str) -> list[str]:
    return [f"Not run: {rep.why[flag]}.", ""]


def data_collected(rep: Reports) -> list[str]:
    rating, h2a, dec = rep.get("rating"), rep.get("h2a"), rep.get("decisions")

    def cell(flag, value) -> str:
        return f"not run: {rep.why[flag]}" if rep.get(flag) is None else value()

    def trials() -> str:
        d = rating["descriptive"]
        parts = [f"{g}/{t}/{a}: {fmt(d[f'{g}/{t}/{a}']['trials'])}" for g in ("grantee", "stranger") for t in ("style", "opinion") for a in ARMS
                 if f"{g}/{t}/{a}" in d]
        by = rating["H4"]["strata"]  # read by the registered strata only, so no other key of the report is ever printed
        pairs = [f"{stratum(s)} {HIDDEN if small(by[s]['raters']) else fmt(by[s]['pairs'])}" for s in sorted(rating["h4_strata"]) if s in by]
        parts.append(f"H4 pairs: {', '.join(pairs) or '0'}")
        parts.append(f"all rated trials {fmt(rating['ratings']['trials_rated'])}, ranking pools {fmt(rating['ratings']['pools_ranked'])}")
        return "; ".join(parts) + " (per arm: raters with enough trials only)"

    def counts(flag: str) -> str:
        c = rep.get(flag)
        by = c["by_kind_and_stratum"]
        kinds = "; ".join(f"{k} {fmt(c['by_kind'][k])} ({', '.join(f'{stratum(s)} {fmt(n)}' for s, n in sorted(by[k].items()))})"
                          for k in STYLE_AND_QA_KINDS if k in c["by_kind"])
        return f"{fmt(c['items'])} items: {kinds}"

    def top_ups() -> str:
        c = rep.get("freeze-counts")
        out = f"{fmt(c['top_up_items'])} items"
        if "top_ups_per_grantee" in c:
            g = c["top_ups_per_grantee"]
            out += f"; per Grantee min {fmt(g['min'])}, median {fmt(g['median'])}, max {fmt(g['max'])} ({fmt(g['grantees'])} Grantees)"
        return out

    def abstain() -> str:
        c = rep.get("abstain-manifest")["counts"]
        return f"{fmt(c['total'])} items: " + ", ".join(f"{k} {fmt(c['by_kind'][k])}" for k in ABSTAIN_KINDS if k in c["by_kind"])

    def per_stratum() -> str:
        by = rep.get("freeze-counts").get("frame_by_stratum")
        if by is None:
            return NOT_WRITTEN
        return "; ".join(f"{stratum(s)} {count(n['before_t'])} before T, {count(n['from_t'])} from T"
                         for s, n in sorted(by.items()) if isinstance(n, Mapping) and "before_t" in n)

    def manifest_sha() -> str:
        for r in (h2a, rep.get("freeze-counts")):  # the Owner-marked H2a report holds none
            if r is not None and "manifest_sha256" in r:
                return sha(r["manifest_sha256"])
        return cell("h2a", lambda: NOT_WRITTEN)

    def by_group() -> str:
        by = rating.get("raters_by_group")
        if by is None:
            return NOT_WRITTEN
        return "; ".join(f"{name} {count(by[g]['in_key'])}; {count(by[g]['with_ratings'])}" for g, name in (("grantee", "Grantees"), ("stranger", "strangers")))

    def topic_trials() -> str:
        cells = rating.get("rater_checks")
        if cells is None:
            return NOT_WRITTEN
        got = [f"{g}/topic/{a} {fmt(cells[key]['trials'])}" for g in ("grantee", "stranger") for a in ARMS if (key := f"{g}/topic/{a}") in cells]
        return ", ".join(got) or "none assigned"

    rows = [
        ["Cutoff T (month)", cell("freeze-counts", lambda: month(rep.get("freeze-counts")["t"]))],
        ["Frozen items by kind and stratum", cell("freeze-counts", lambda: counts("freeze-counts"))],
        ["Rating top-ups", cell("freeze-counts", top_ups)],
        ["Development-set items", cell("dev-counts", lambda: counts("dev-counts"))],
        ["Memory-QA items", cell("qa-counts", lambda: counts("qa-counts"))],
        ["Opinion items (sealed prompts)", cell("opinion-counts", lambda: count(rep.get("opinion-counts")["items"]))],
        ["Must-abstain items", cell("abstain-manifest", abstain)],
        ["Topic trials rated", cell("rating", topic_trials)],
        ["Records per stratum before the sample", cell("freeze-counts", per_stratum)],
        ["Frozen manifest sha256", manifest_sha()],
        ["Records ingested, by source", counted(rep, "sources", lambda s: by_source(s, lambda k: count(k["parsed"])))],
        ["Records written, to the Vault, dropped for consent, dropped by rule", counted(rep, "sources", lambda s: by_source(s, outcomes))],
        ["Months covered, before and after T", counted(rep, "sources", lambda s: by_source(s, months_covered))],
        ["Held-out vignettes scored", cell("decisions", lambda: f"{fmt(dec['items'])} held-out, {fmt(dec['stable_items'])} stable")],
        ["Exemplar answers", counted(rep, "exemplar_answers", count)],
        ["Interview turns, battery items, closing date E", counted(rep, "elicitation", lambda e: (
            f"{count(e['interview_answers'])} interview answers, {count(e['battery_items'])} battery items held as Records; E {day(e['closed'])}"))],
        ["Diary", counted(rep, "diary", lambda d: f"{count(d['entries'])} entries on {count(d['days'])} days")],
        ["Retest sample (same answer twice; for ratings also at most one point apart)", counted(rep, "retest", retest)],
        ["Raters in the key; with ratings", cell("rating", lambda: f"{fmt(rating['raters_in_key'])}; {fmt(rating['ratings']['raters_with_ratings'])}")],
        ["Raters by group (in the key; with ratings)", cell("rating", by_group)],
        ["Withdrawals", counted(rep, "withdrawals", withdrawals)],
        ["Rated trials", cell("rating", trials)],
        ["Claims and replies for H2a", cell("h2a", lambda: f"{fmt(h2a['h2a']['sample']['claims'])} claims, "
                                            f"{fmt(h2a['h2a']['sample']['replies_with_claims'])} replies with claims"
                                            + (f", {fmt(h2a['replies_graded'])} replies graded" if "replies_graded" in h2a else "")
                                            + (f", {count(h2a['replies'])} replies marked by the Owner" if rep.owner_marked() else ""))],
    ]
    return ["### 6.1 Data collected", "", *table(("Quantity", "Value"), rows)]


def dev_mix(rep: Reports) -> list[str]:
    """The dev set's relationship-class mix beside the frozen set's: item counts, so no small-group rule (6.1 prints them by class too)."""
    out = ["**Relationship-class mix, development set beside frozen set** (reported, not enforced).", ""]
    c = rep.get("dev-counts")
    if c is None:
        return out + missing(rep, "dev-counts")
    if "strata_mix" not in c:
        return out + ["Not run: the development-set counts hold no strata_mix.", ""]
    mix = c["strata_mix"]["relationship_class"]

    def name(x) -> str:
        return "unknown" if x == "?" else stratum(x)

    out += table(("Relationship class", "Development items", "Frozen items (top-ups left out)"),
                 [[name(k), count(mix["dev"].get(k, 0)), count(mix["frozen"].get(k, 0))] for k in sorted(set(mix["dev"]) | set(mix["frozen"]))])
    return out + [f"Total variation distance between the two mixes: {fmt(c['strata_mix']['tvd_relationship_class'])}.", ""]


def leak_flags(rep: Reports) -> list[str]:
    """The live turns' leak flags (`data_counts`), read by the guard's own kinds and outcomes only."""
    out = ["**Leak flags on live turns** (preregistration §5, exploratory).", ""]
    c = rep.get("data-counts")
    if c is None or "leak_flags" not in c:
        return out + [counted(rep, "leak_flags", str) + ".", ""]
    rows, notes = [], []
    for who, label, kinds in (("grantee", "Grantees' chats", tuple(FLAG_OUTCOMES)), ("owner", "Owner's chats", OWNER_CHAT_KINDS)):
        b = c["leak_flags"][who]
        if b is None:
            rows.append([label, "-", "-", f"not shown: turns from fewer than {MIN_GROUP} Grantees", "-", "-", "-"])
            continue
        for kind in kinds:
            for outcome in FLAG_OUTCOMES[kind]:
                f = b["kinds"][kind][outcome]
                rows.append([label, kind, outcome, count(f["flags"]), f"{count(f['turns'])} of {count(b['turns'])}", fmt(f["rate"]), interval(f["ci95"], "95%")])
        notes.append(f"{label}: unknown_flags {count(b['unknown_flags'])}")
    out += table(("Chats", "Kind", "Outcome", "Flags", "Turns flagged", "Rate (share of turns)", "Wilson interval"), rows)
    return out + ["The interval treats turns as independent and ignores clustering by person." + (f" {'; '.join(notes)}." if notes else ""), ""]


def second_pass(what: str, r: Mapping | None) -> list[str]:
    """How the Owner's two passes agree (`h2a_validation.recheck_agreement`)."""
    if r is None:
        return [f"{what}: not run: the Owner's second pass is not in the report.", ""]
    rows = [["Replies marked twice", count(r["replies"])], ["Claims in both passes", count(r["claims_in_both"])],
            ["Claims in the first pass only", count(r["claims_first_only"])], ["Claims in the second pass only", count(r["claims_second_only"])],
            ["Alpha between the Owner's two passes", fmt(r["alpha"])]]
    return table((what, "Result"), rows)


def missed_facts(rep: Reports) -> list[str]:
    """Amendment 2o item 2: the claims the Owner marked that the extractor did not list."""
    out = ["**Facts the extractor did not list** (Amendment 2o, item 2: descriptive, it changes no result).", ""]
    rows = []
    for flag, what in (("h2a-validation", "validation replies"), ("h2a-missed", "test replies (A3)")):
        r = rep.get(flag)
        if r is None:
            rows.append([what, f"not run: {rep.why[flag]}", "-", "-", "-", "-"])
            continue
        u = r["unlisted_facts"]
        rows.append([what, count(u["replies"]), *(f"{count(s['k'])} of {count(s['n'])}; {fmt(s['share'])}; {interval(s['ci95'], '95%')}"
                                                  for s in (u["unlisted"], u["unsupported_among_unlisted"], u["unsupported_among_listed"], u["unsupported_among_all"]))])
    return out + table(("Sample", "Replies", "The Owner's claims not listed", "Unsupported among those", "Unsupported among the listed", "Unsupported among all"), rows)


def judge_check(rep: Reports) -> list[str]:
    """Amendment 2k item 4: what the Owner's check of the judge found, in counts and shares."""
    out = ["**H2a's judge, checked on the replies it scored** (Amendment 2k, item 4).", ""]
    h2a = rep.get("h2a")
    if h2a is None:
        return out + missing(rep, "h2a")
    if rep.owner_marked():
        return out + ["Not used: the Owner marked every claim.", ""]
    c = h2a["h2a"].get("judge_check")
    if c is None:
        return out + ["Not run: the H2a report was made without the check (--check-sheet, --check-key).", ""]
    rows = [["Claims the judge called supported; checked by the Owner", f"{count(c['claims_judged_supported'])}; {count(c['claims_audited'])}"],
            ["Claims the judge called unsupported; checked by the Owner", f"{count(c['claims_judged_unsupported'])}; {count(c['flagged_checked'])}"],
            ["The judge's miss rate (checked supported claims the Owner marks unsupported)", share_cell(c["miss_rate"], "k")],
            ["Checked supported claims that are no claims", share_cell(c["supported_not_a_claim"], "k")],
            ["Checked unsupported claims the Owner confirms", share_cell(c["unsupported_confirmed"], "k")],
            ["Checked unsupported claims that are no claims", share_cell(c["unsupported_not_a_claim"], "k")]]
    return out + table(("Check", "Count; share; Wilson interval"), rows)


def checks(rep: Reports) -> list[str]:
    out = ["### 6.2 Manipulation and data-quality checks", ""]
    rating, dec = rep.get("rating"), rep.get("decisions")

    out += ["**Blinding and position.** Share of \"left\" choices per rater (minimum, median and maximum over raters; no rater is named), and the raters "
            "assigned trials who completed fewer than the minimum.", ""]
    if rating is None:
        out += missing(rep, "rating")
    else:
        if "rater_checks" not in rating:
            out += [f"Not run: {NOT_WRITTEN} (an older rating report).", ""]
        else:
            rows = []
            for g in ("grantee", "stranger"):
                for t in ("style", "opinion", "topic"):
                    for a in ARMS:
                        if (c := rating["rater_checks"].get(f"{g}/{t}/{a}")) is not None:
                            left = c["left_share"]
                            rows.append([f"{g}/{t}/{a}", fmt(c["raters"]), f"{fmt(c['raters_below_min_trials'])} (below {fmt(c['min_trials'])})",
                                         *(["-"] * 3 if left is None else [fmt(left[k]) for k in ("min", "median", "max")])])
            out += table(("Group/task/arm", "Raters assigned", "Raters below the minimum", "Left share min", "median", "max"), rows)

    for flag, title in (("audit", "A3 adapter: memorisation audit"), ("w1-audit", "W1 adapter: memorisation audit")):
        out += [f"**{title}.**", ""]
        r = rep.get(flag)
        if r is None:
            out += missing(rep, flag)
            continue
        if r.get("status") != "completed":
            out += ["Not completed: the report does not say the audit completed.", ""]
            continue
        gate = next(g for g in r["groups"] if g["repeat"] == r["gate_repeat"])
        mia = r["membership_inference"]
        rules = [x for x in r["failed_rules"] if x in ("exposure", "extraction", "overlap")]
        verdict_ = "passed" if r["passed"] is True else f"failed ({', '.join(rules)})"
        rows = [["Verdict", verdict_], ["Registered limits used", "yes" if r["registered"] is True else "no"],
                ["Mean canary exposure, bits", fmt(gate["mean_exposure_bits"])], ["Canaries extracted", fmt(gate["n_extracted"])],
                ["Replies repeating training text", f"{fmt(r['overlap']['n_flagged'])} of {fmt(r['overlap']['n_prompts'])} ({fmt(r['overlap']['rate'])})"]]
        for name in ("loss", "reference"):
            m = mia[name]
            rows.append([f"Membership inference, {name} attack, AUC",
                         "not computable" if m is None else f"{fmt(m['auc'])} {interval(m['ci95'], '95%')}"])
        out += table(("Check", "Result"), rows)

    out += [f"**Freeze guard** (no manifest id in a retrieval trace or export; the canary never appears): {counted(rep, 'freeze_guard', guard)}.", ""]

    out += dev_mix(rep)
    out += leak_flags(rep)

    out += ["**H2a instrument gate.**", ""]
    v = rep.get("h2a-validation")
    if v is None:
        out += missing(rep, "h2a-validation")
    else:
        out += table(("Check", "Result"), [["Extractor claim recall (at least 0.80)", fmt(v["recall"])], ["Extractor precision", fmt(v["precision"])],
                                           ["Judge alpha (at least 0.667)", fmt(v["judge_alpha"])],
                                           ["Replies, claims the Owner marked", f"{fmt(v['replies'])}, {fmt(v['human_claims'])}"],
                                           ["Gate", "passed" if v["gate"]["passed"] is True else "failed"]])
        out += second_pass("The Owner's second pass over the validation sample", v["recheck"])
    out += judge_check(rep)
    out += missed_facts(rep)
    if rep.owner_marked():
        out += second_pass("The Owner's second pass over the replies H2a is scored on", rep.get("h2a")["recheck"])

    out += ["**Label reliability** (first and second pass of the Owner's sheets).", ""]
    rows = []
    for flag, what in (("mqa-kappa", "answerable"), ("abstain-kappa", "must-abstain")):
        k = rep.get(flag)
        if k is None:
            rows.append([what, f"not run: {rep.why[flag]}", "-", "-"])
            continue
        rows.append([what, fmt(k["kappa"]), fmt(k["n"]), "-" if "leaked" not in k else fmt(k["leaked"]["kappa"])])
    out += table(("Sheet", "Cohen's kappa (label)", "Rows", "Cohen's kappa (leaked)"), rows)

    out += ["**Memory-QA labels marked UNSURE.**", ""]
    mqa = rep.get("mqa")
    if mqa is None:
        out += missing(rep, "mqa")
    else:
        out += table(("Sheet", "Arm", "UNSURE", "Rows"), [[what, a, fmt(c["UNSURE"]), fmt(c["rows"])] for key, what in (("answerable", "answerable"), ("must_abstain", "must-abstain"))
                                                       for a in ARMS if (c := (mqa["unsure"][key] or {}).get(a)) is not None])

    out += ["**Vignettes.**", ""]
    if dec is None:
        out += missing(rep, "decisions")
    else:
        out += [f"Share of stable items (the Owner's retest agreement): {fmt(dec['owner_retest_agreement'])} of {fmt(dec['items'])} vignettes.", ""]
    audit = rep.get("leak-audit")
    if audit is None:
        out += [f"Held-out leak audit: not run: {rep.why['leak-audit']}.", ""]
    else:
        by = audit["flagged_by_source"]
        sources = ", ".join(f"{k} {count(by[k])}" for k in ("exemplar", "interview", "questionnaire"))
        out += [f"Held-out leak audit (Amendment 1g, item 11): {count(audit['flagged_items'])} of {count(audit['heldout_items'])} held-out vignettes flagged; "
                f"by source: {sources} (one vignette can be flagged by more than one).", ""]
    s = rep.get("decisions-sensitivity")
    if s is None and audit is not None and audit["flagged_items"] == 0:
        out += ["Sensitivity run without flagged items: there is none, because no item was flagged.", ""]
    elif s is None:
        out += [f"Sensitivity run without flagged items: not run: {rep.why['decisions-sensitivity']}.", ""]
    else:
        out += [f"Sensitivity run without {fmt(s['sensitivity_run']['flagged_items_dropped'])} flagged items (descriptive):", ""]
        out += table(("Contrast", "Difference", "Interval", "p (unadjusted)"),
                     [[h, fmt(t["difference"]), diff_interval(t), fmt_p(t["p_one_sided"])] if (t := s["tests"][h]).get("scored", True) is True
                      else [h, f"not run: {reason(t.get('reason'))}", "-", "-"] for h in decisions.FAMILY])
    out += [f"**Withdrawals:** {counted(rep, 'withdrawals', withdrawals)}.", ""]
    return out


def holm_level_note(rep: Reports, primary: Family) -> list[str]:
    """H2a's bound is reported at 1 - Holm's level for its step; say so when the H2a report was made at another level or none."""
    h2a = rep.get("h2a")
    if h2a is None or primary.holm is None or "level" not in primary.holm:
        return []
    want = primary.holm["level"]["H2a"]
    got = h2a["h2a"].get("holm")
    if got is None:
        return [f"H2a's report has no bound at its Holm level; rerun it with `--holm-alpha {fmt_p(want)}`.", ""]
    if abs(num(got["alpha"]) - want) > 5e-5:
        return [f"H2a's report was made with `--holm-alpha {fmt_p(got['alpha'])}`, not its Holm level {fmt_p(want)}: rerun it.", ""]
    return []


def family_note(fam: Family) -> list[str]:
    if fam.holm is None:
        return ["Holm not applied: the family holds H4 once per stratum, and only the rating report names the strata.", ""]
    notrun = ", ".join(fam.holm["not_run"]) or "none"
    return [f"Holm over m = {fmt(fam.holm['m'])}; members not run enter at p = 1: {notrun}.", ""]


def recognition_rows(rep: Reports) -> list[list[str]]:
    """Amendment 2g, items 3 and 4: H1t without the recognised texts (no family), the answers by arm, and who looked the study up."""
    rating = rep.get("rating")
    names = ("H1t sensitivity, topic trials answered No (no family; never replaces H1t)", "H1t \"seen either text before?\" answers by arm",
             "Raters who said they looked the study up")
    if rating is None:
        return [[n, f"not run: {rep.why['rating']}"] for n in names]
    r = rating.get("H1t_not_recognised_sensitivity")
    if r is None:
        sens, answers = NOT_WRITTEN, NOT_WRITTEN
    else:
        if r["p_one_sided"] is None:
            sens = f"not run: {reason(r.get('reason')).removeprefix('not run: ')} ({raters(r['raters'])})"
        else:
            sens = (f"A0 {fmt(r['accuracy_A0'])}; A3 {fmt(r['accuracy_A3'])}; A0 - A3 {fmt(r['mean_difference_A0_minus_A3'])}, "
                    f"{interval(r['ci95_two_sided'], '95%')}; {raters(r['raters'])}")
        answers = "; ".join(f"{a}: " + ", ".join(f"{k} {count(r['answers'][a][k])}" for k in ("yes", "no", "unsure", "unanswered")) for a in ("A0", "A3"))
    looked = rating.get("rater_lookups")
    if looked is None:
        looked_ = "not run: the rating report was made without the covariate answers"
    else:
        looked_ = f"{count(looked['looked_up'])} of {count(looked['answered'])} who answered ({count(looked['unanswered'])} did not answer)"
    return [[n, v] for n, v in zip(names, (sens, answers, looked_), strict=True)]


def remembering_rows(rep: Reports) -> list[list[str]]:
    """Amendment 2k item 5: the Grantees' answers on remembering the real reply, and H1 and H1b without those who often did."""
    rating = rep.get("rating")
    names = ("Grantees' answers: how often they remembered the real reply",
             "H1 sensitivity, without Grantees who remembered half the time or more (no family; never replaces H1)",
             "H1b sensitivity, the same (no family; never replaces H1b)")
    if rating is None:
        return [[n, f"not run: {rep.why['rating']}"] for n in names]
    said = rating.get("rater_remembered")
    if said is None:  # made without --covariates, or before the question
        return [[n, "not run: the rating report was made without the covariate answers"] for n in names]
    keys = (("never", "never"), ("few", "a few times"), ("half", "about half the time"), ("most", "most of the time"), ("unanswered", "no answer"))
    total = sum(int(count(said[k])) for k, _ in keys)
    answers = HIDDEN if small(total) else ", ".join(f"{label} {count(said[k])}" for k, label in keys)

    def cell(r: Mapping, n: int, text) -> str:
        if small(n):
            return HIDDEN
        p = r.get("p_one_sided", r.get("p"))
        return f"not run: {reason(r.get('reason')).removeprefix('not run: ')} ({raters(n)})" if p is None else f"{text(r)}; p {fmt_p(p)}; {raters(n)}"

    r, b = rating["H1_without_remembering_raters"], rating["H1b_without_remembering_raters"]
    h1 = cell(r, r["raters"], lambda r: f"{paired(r, ('A0', 'A3'), 'mean_difference_A0_minus_A3')}, {interval(r['ci95_two_sided'], '95%')}")
    h1b = cell(b, b["n"], lambda b: f"A3 {fmt(b['mean'])}, {interval(b['ci90'], '90%')}, {'' if b['equivalent'] is True else 'not '}equivalent")
    return [[n, v] for n, v in zip(names, (answers, h1, h1b), strict=True)]


def real_against_reply(rep: Reports) -> list[str]:
    """Amendment 2k item 5: per arm, how often the real reply is the longer one and how often the scripts differ (no test)."""
    out = ["**The real reply against the arm's, in the Grantees' own-conversation trials** (no test; a tie in length counts half).", ""]
    rating = rep.get("rating")
    if rating is None:
        return out + missing(rep, "rating")
    by = rating.get("real_against_reply_descriptive")
    if by is None:
        return out + [f"Not run: {NOT_WRITTEN} (an older rating report).", ""]

    def share(s: Mapping, n: int) -> str:
        return f"{fmt(s['share'])} ({fmt(s['count'])} of {count(n)}), Wilson {interval(s['ci95'], '95%')}"

    rows = []
    for a in ARMS:  # read by the known arms only, so no other key of the report is ever printed
        if (c := by.get(a)) is None:
            continue
        left = count(c["texts_taken_out"])
        if small(c["raters"]):
            rows.append([a, HIDDEN, HIDDEN, HIDDEN, left])
        else:
            rows.append([a, share(c["real_longer"], c["trials"]), share(c["different_scripts"], c["trials"]), raters(c["raters"]), left])
    return out + table(("Arm", "Real reply longer", "Main scripts differ", "n", "Trials left out, texts taken out"), rows)


def power_rows(rep: Reports) -> list[list[str]]:
    """Amendment 1c, item 6: the claim target, and power at the achieved effective n for the assumed true rates."""
    names = ("H2a claims against the registered target", "H2a achieved power, assumed true rate 2%", "H2a achieved power, assumed true rate 3%")
    h2a = rep.get("h2a")
    got = None if h2a is None else h2a["h2a"].get("achieved_power")
    if got is None:
        why = f"not run: {rep.why['h2a']}" if h2a is None else NOT_WRITTEN
        return [[n, why] for n in names]
    out = [[names[0], f"{count(got['claims'])} claims; target {count(got['claims_target'])} {'met' if got['target_met'] is True else 'not met'}"]]
    for name, rate in zip(names[1:], ("0.02", "0.03"), strict=True):
        p = got["power"][rate]
        out.append([name, f"{fmt(p['0.05'])} at alpha 0.05, {fmt(p['0.0125'])} at alpha 0.0125 (effective n {count(got['n'])}, rounded down)"])
    return out


def flagged_rows(rep: Reports) -> list[list[str]]:
    """Amendment 2i, item 5: H1 and H2a again without the test items near the training text (no family)."""
    rating, h2a = rep.get("rating"), rep.get("h2a")
    names = ("H1 sensitivity, without flagged test items (no family; never replaces H1)",
             "H2a sensitivity, without flagged test items (no family; never replaces H2a)")
    if rating is None:
        h1 = f"not run: {rep.why['rating']}"
    elif (r := rating.get("H1_without_flagged_items_sensitivity")) is None:
        h1 = "not run: the rating report was made without --flagged-items"
    else:
        left = ", ".join(f"{a} {count(r['trials_left_out'][a])}" for a in ("A0", "A3"))
        head = f"not run: {reason(r.get('reason')).removeprefix('not run: ')}" if r["p_one_sided"] is None else (
            f"A0 {fmt(r['accuracy_A0'])}; A3 {fmt(r['accuracy_A3'])}; A0 - A3 {fmt(r['mean_difference_A0_minus_A3'])}, "
            f"{interval(r['ci95_two_sided'], '95%')}")
        h1 = f"{head}; {raters(r['raters'])}; {count(r['flagged_items'])} items flagged, trials left out: {left}"
    if h2a is None:
        h2 = f"not run: {rep.why['h2a']}"
    elif (r := h2a.get("h2a_without_flagged_items_sensitivity")) is None:
        h2 = "not run: the H2a report was made without --flagged-items"
    else:
        h2 = (f"rate {fmt(r['sample']['rate'])}, 95% upper bound {fmt(r['upper_bound'])}, {fmt(r['sample']['claims'])} claims; "
              f"{count(r['flagged_items'])} items flagged, {count(r['replies_left_out'])} replies left out")
    return [[names[0], h1], [names[1], h2]]


def descriptives(rep: Reports) -> list[str]:
    """What the plan asks to be reported beside a test."""
    rating, h2a, dec = rep.get("rating"), rep.get("h2a"), rep.get("decisions")
    out = ["**Reported beside the tests.**", ""]
    rows = []
    if rating is not None:
        c = rating["confidence"]
        rows.append(["Mean confidence on correct; incorrect trials (Grantees)", f"{fmt(c['mean_confidence_correct'])}; {fmt(c['mean_confidence_incorrect'])}"])
        rows += [[f"Share of strangers below 50% on {a}", fmt(rating["H8"][a]["share_strangers_below_half"])] for a in ("A0", "A3")]
        for g, r in ((g, rating["H1t"].get("groups", {}).get(g)) for g in ("grantee", "stranger")):
            if r is not None:
                rows.append([f"H1t, {g}: A0; A3; raters", f"{fmt(r['accuracy_A0'])}; {fmt(r['accuracy_A3'])}; {fmt(r['raters'])}"])
    else:
        rows.append(["Confidence means, strangers below 50%, H1t by group", f"not run: {rep.why['rating']}"])
    rows += recognition_rows(rep)
    rows += remembering_rows(rep)
    rows += flagged_rows(rep)
    if h2a is not None:
        b = h2a["h2a"]["sensitivity_cluster_bootstrap"]
        rows.append(["H2a sensitivity: cluster-bootstrap upper bound", f"{fmt(b['upper_bound'])} at {fmt(b['confidence'])}" if b["reported"] is True
                     else f"not reported ({fmt(b['events'])} ungrounded claims)"])
    else:
        rows.append(["H2a sensitivity: cluster-bootstrap upper bound", f"not run: {rep.why['h2a']}"])
    rows += power_rows(rep)
    o = rep.get("h2a-a3o")
    rows.append(["A3o ungrounded-fact rate (descriptive, Amendment 1c)", f"not run: {rep.why['h2a-a3o']}" if o is None else
                 f"{fmt(o['h2a']['sample']['rate'])}, 95% upper bound {fmt(o['h2a']['upper_bound'])}, {fmt(o['h2a']['sample']['claims'])} claims"])
    if dec is not None and "lower_95_percentile_descriptive" in dec["h5_test"]:
        rows.append(["H5 percentile-bootstrap lower bound (descriptive)", fmt(dec["h5_test"]["lower_95_percentile_descriptive"])])
    if dec is not None:
        rows.append(["Owner's share of riskier choices", fmt(dec["owner_riskier_share"])])
    return out + table(("Figure", "Value"), rows) + real_against_reply(rep)


def mqa_estimates(rep: Reports) -> list[str]:
    out = ["**H3c** (estimation, no test).", ""]
    mqa = rep.get("mqa")
    c = None if mqa is None else mqa["H3c"]
    if c is None or c.get("computed") is not True:
        why = rep.why["mqa"] if mqa is None else "the memory-QA report did not compute it (it needs both sheets)"
        return out + [f"Not run: {why}.", ""]
    rows = []
    for key, name in (("answerable_accuracy", "Answerable accuracy"), ("abstention_recall", "Abstention recall"), ("abstention_precision", "Abstention precision")):
        r = c[key]
        rows.append([name, fmt(r["estimate"]), f"{fmt(r['k'])} of {fmt(r['n'])}", interval(r["wilson95"], "95%"), interval(r["cluster_bootstrap95"], "95%")])
    b = mqa["H3b"]
    if "accuracy" in b:
        r = b["accuracy"]["A2"]
        rows.append(["Answerable accuracy, A2 (H3b's comparison)", fmt(r["estimate"]), f"{fmt(r['k'])} of {fmt(r['n'])}", interval(r["wilson95"], "95%"),
                     interval(r["cluster_bootstrap95"], "95%")])
    o = mqa.get("A1o", {})  # descriptive, in no family (Amendment 2e)
    for key, name in (("must_abstain_success", "Must-abstain success, A1o (the persona prompt on Claude)"), ("answerable_accuracy", "Answerable accuracy, A1o")):
        if key in o:
            r = o[key]
            rows.append([name, fmt(r["estimate"]), f"{fmt(r['k'])} of {fmt(r['n'])}", interval(r["wilson95"], "95%"), interval(r["cluster_bootstrap95"], "95%")])
    return out + table(("Measure (A3 unless said)", "Estimate", "Count", "Wilson", "Cluster bootstrap"), rows)


def results(rep: Reports) -> list[str]:
    rating = rep.get("rating")
    strata = None if rating is None else [stratum(s) for s in rating["h4_strata"]]
    primary = Family(rep, "primary", decisions.PRIMARY_FAMILY, ())
    h4 = [f"H4:{s}" for s in strata or ()]
    secondary = Family(rep, "secondary", (*decisions.SECONDARY_FAMILY, *h4), strata)

    out = ["### 6.3 Primary family (Holm, m = 4)", "", *family_note(primary)]
    out += table(TEST_HEADER, [test_row(rep, primary, h) for h in decisions.PRIMARY_FAMILY])
    out += holm_level_note(rep, primary)
    if rating is not None and "rule" in rating.get("H1", {}):
        out += [f"{reason(rating['H1']['rule'])}.", ""]
    if rep.owner_marked():
        out += [f"H2a: the {count(rep.get('h2a')['replies'])} replies were marked by the Owner, not by the instrument, because the instrument failed its gate.", ""]

    out += ["### 6.4 Secondary family", "", *family_note(secondary)]
    order = ["H1b", "H1t", "H2b", "H3b", *h4, "H4:pooled", "H5b", "H6a", "H6b", "H7", "confidence_AUC", "ranking_mean_rank",
             "H8:A0:chance", "H8:A0:grantees", "H8:A3:chance", "H8:A3:grantees"]
    assert set(order) == {*decisions.SECONDARY_FAMILY, *h4}
    rows = [test_row(rep, secondary, h) for h in order]
    if strata is None:
        rows.insert(order.index("H4:pooled"), not_run_row("H4:per stratum", rep.why["rating"]))
    out += table(TEST_HEADER, rows)
    out += mqa_estimates(rep)
    out += ["**Share of ranking pools with the real answer first** (chance 0.25).", ""]
    if rating is None:
        out += missing(rep, "rating")
    else:
        groups = rating["ranking"]["groups"]
        present = [g for g in ("grantee", "stranger") if g in groups]
        out += table(("Raters", "Share real first", "Cluster bootstrap", "Pools", "n"),
                     [[g, fmt(groups[g]["share_real_first"]), interval(groups[g]["bootstrap_ci95"], "95%"), fmt(groups[g]["pools_ranked"]), raters(groups[g]["raters"])]
                      for g in present])
        out += table(("Raters", "Mean rank real", "A0", "A2", "A3", "A0 - A3 (not a family member)", "Interval"),
                     [[g, *(fmt(groups[g]["mean_rank"][k]) for k in ("real", "A0", "A2", "A3")),
                       fmt(groups[g]["contrast_A0_minus_A3_mean_rank"]["mean_difference"]), interval(groups[g]["contrast_A0_minus_A3_mean_rank"]["ci95"], "95%")]
                      for g in present])
    out += descriptives(rep)

    out += ["### 6.5 Elicitation family (own Holm family)", ""]
    out += table(TEST_HEADER, elicitation_rows(rep, decisions.FAMILY))
    return out


# --- by relationship class and style pool (descriptive; `by_class` holds the small-cell rule) -------------------------------

BREAKDOWN_HEADER = ("Result", "Cell", "Arm or contrast", "Estimate", "Interval", "n")


def pool(x) -> str:
    if x not in POOLS:
        raise TablesError("a style pool is not a known pool")
    return x


def cells(result: str, block: Mapping, name, lines) -> list[list[str]]:
    """The block's cells in order, read by its own list of names (each through `name`), so no other key is printed. `lines(cell)` gives
    (arm, estimate, interval, n) rows; a withheld cell prints no figure and no count."""
    unit = block["unit"]
    if unit not in ("raters", "Counterparts"):
        raise TablesError("a breakdown's unit is not known")
    out = []
    for key in block["names"]:
        label, c = name(key), block["cells"][key]
        if "withheld" not in c:
            out += [[result, label, *line] for line in lines(c)]
            continue
        low = f"below {count(block['min_group'])} {unit}"
        why = f"not shown: {low}" if c["withheld"] == "below" else f"not shown: a cell {low} could be got by subtraction"
        out.append([result, label, "-", why, "-", "-"])
    return out


def h1_lines(c: Mapping) -> list[tuple]:
    return [(a, fmt(c[k]["estimate"]), interval(c[k]["ci95"], "95%"), raters(c["raters"])) for k, a in (("A0", "A0"), ("A3", "A3"), ("A0_minus_A3", "A0 - A3"))]


def h4_lines(c: Mapping) -> list[tuple]:
    return [("A3 over A2", f"share for A3 {fmt(c['share_A3'])}", f"Wilson {interval(c['ci95'], '95%')}", f"{fmt(c['pairs'])} pairs, {raters(c['raters'])}")]


def h2a_lines(c: Mapping) -> list[tuple]:
    bound = c["upper_bound_one_sided_95"]
    return [("A3", f"rate {fmt(c['rate'])} ({fmt(c['events'])} ungrounded)", "not computable" if bound is None else f"95% one-sided upper bound {fmt(bound)}",
             f"{fmt(c['claims'])} claims in {fmt(c['replies_with_claims'])} replies")]


def mqa_lines(c: Mapping) -> list[tuple]:
    return [(a, fmt(r["estimate"]), f"Wilson {interval(r['wilson95'], '95%')}; cluster bootstrap {interval(r['cluster_bootstrap95'], '95%')}",
             f"{fmt(r['k'])} of {fmt(r['n'])}") for a in ARMS if (r := c["arms"].get(a)) is not None]


def breakdown_rows(rep: Reports, result: str, flag: str, key: str, block: str | None, name, lines, flags: str) -> list[list[str]]:
    """One result's rows of a breakdown table, or why there are none."""
    r = rep.get(flag)
    got = None if r is None else r.get(key) if block is None else r.get(key, {}).get(block)
    if got is None:
        why = rep.why[flag] if r is None else f"the {INPUTS[flag][0]} was made without {flags}"
        if flag == "h2a" and rep.owner_marked():
            why = "the Owner-marked H2a report holds no breakdown"
        return [[result, "-", "-", f"not run: {why}", "-", "-"]]
    return cells(result, got, name, lines)


def by_class_tables(rep: Reports) -> list[str]:
    cls, pools = "by_relationship_class_descriptive", "by_style_pool_descriptive"
    rows = [
        *breakdown_rows(rep, "H1, H1b: share detected (Grantees)", "rating", cls, "H1", stratum, h1_lines, "it"),
        *breakdown_rows(rep, "H2a: ungrounded-fact rate", "h2a", cls, None, stratum, h2a_lines, "--manifest and --records"),
        *breakdown_rows(rep, "H3b, H3c: answerable accuracy", "mqa", cls, "answerable", stratum, mqa_lines, "--qa-manifest and --records"),
        *breakdown_rows(rep, "H3a, H3c: must-abstain success", "mqa", cls, "must_abstain", stratum, mqa_lines, "--abstain-manifest and --records"),
    ]
    out = ["**By relationship class** (descriptive: no test, no p-value, in no family; Amendment 2f, item 4; H4 by class is its registered strata in 6.4).", ""]
    out += table(BREAKDOWN_HEADER, rows)
    rows = [*breakdown_rows(rep, "H1, H1b: share detected (Grantees)", "rating", pools, "H1", pool, h1_lines, "--manifest"),
            *breakdown_rows(rep, "H4: preferred in pairs", "rating", pools, "H4", pool, h4_lines, "--manifest")]
    return out + ["**Per-pool style results** (exploratory: no test, no p-value, in no family).", ""] + table(BREAKDOWN_HEADER, rows)


def distortion_table(rep: Reports) -> list[str]:
    """Amendment 1g item 10, Amendment 2h item 10: each arm's share of riskier options and its agreement with itself, each beside the Owner's."""
    out = ["**Distortion** (descriptive: no test, no p-value, in no family; Amendment 1g, item 10).", ""]
    dec = rep.get("decisions")
    if dec is None:
        return out + missing(rep, "decisions")
    arms = {}
    for r in (dec, rep.get("decisions-b")):
        for a in ARMS:
            if r is not None and a in r["arms"]:
                arms.setdefault(a, r["arms"][a])
    if not any("riskier_share" in e or "self_agreement" in e for e in arms.values()):
        return out + ["Not run: the decision report holds no riskier share (no item names a riskier option) and no self-agreement (no reply has samples).", ""]
    rows = []
    for a, e in sorted(arms.items(), key=lambda x: ARMS.index(x[0])):
        risk = [fmt(e["riskier_share"]), fmt(dec["owner_riskier_share"])] if "riskier_share" in e else ["not run: no item names a riskier option", "-"]
        same = ([fmt(e["self_agreement"]["mean"]), count(e["self_agreement"]["items"]), fmt(dec["owner_retest_agreement"])] if "self_agreement" in e
                else ["not run: no reply has samples", "-", "-"])
        rows.append([a, *risk, *same])
    return out + table(("Arm", "Riskier share", "Owner's riskier share", "Self-agreement (five samples)", "Items", "Owner's retest agreement"), rows)


def share_cell(r: Mapping, k: str) -> str:
    return f"{count(r[k])} of {count(r['n'])}; {fmt(r['share'])}; {interval(r['wilson95'], '95%')}"


def real_decisions_table(rep: Reports) -> list[str]:
    out = ["**Real Decisions logged after E** (descriptive: no test, no p-value, in no family; Amendment 1g, items 1 and 9).", ""]
    r = rep.get("real-decisions")
    if r is None:
        return out + missing(rep, "real-decisions")
    if count(r["n"]) == "0":
        return out + ["None: no real Decision was logged after E (n = 0).", ""]
    return out + table(("Arm", "Agreed", "Share", "Wilson", "Coverage"),
                       [[a, f"{count(x['agreed'])} of {count(x['n'])}", fmt(x["share"]), interval(x["wilson95"], "95%"), fmt(x["coverage"])]
                        for a in ARMS if (x := r["arms"].get(a)) is not None])


def habit_probe_table(rep: Reports) -> list[str]:
    out = ["**Habit probe** (descriptive: no test, no p-value, in no family; Amendment 2h, item 2). Each cell: agreed (or picked) of n; share; Wilson interval.", ""]
    r = rep.get("habit-probe")
    if r is None:
        return out + missing(rep, "habit-probe")
    if count(r["n"]) == "0":
        return out + [f"None: no situation was answered ({count(r['unanswered'])} unanswered, n = 0).", ""]
    o = r["owner"]
    out += [f"{count(r['n'])} situations answered, {count(r['unanswered'])} unanswered. The Owner: departures {count(o['departures'])}, same as usual "
            f"{count(o['same_as_usual'])}, no usual {count(o['no_usual'])}; picked the usual {share_cell(o['chose_usual'], 'picked')}.", ""]
    return out + table(("Arm", "All", "Departures", "Same as usual", "Picked the usual", "Coverage"),
                       [[a, *(share_cell(x[k], "agreed") for k in ("all", "departure", "same_as_usual")), share_cell(x["picked_usual"], "picked"), fmt(x["coverage"])]
                        for a in ARMS if (x := r["arms"].get(a)) is not None])


def exploratory(rep: Reports) -> list[str]:
    out = ["### 6.6 Exploratory and descriptive (not tests)", ""]
    rating, mqa, dec = rep.get("rating"), rep.get("mqa"), rep.get("decisions")

    out += ["**Covariates against per-rater accuracy** (Spearman).", ""]
    if rating is None:
        out += missing(rep, "rating")
    elif "covariate_correlations_exploratory" not in rating:
        out += ["Not run: the rating report was made without the covariate answers.", ""]
    else:
        rows = []
        cov = rating["covariate_correlations_exploratory"]
        for g in ("all", "grantee", "stranger"):
            for t in ("style", "opinion"):
                for a in ARMS:
                    for name in ("texting_frequency", "ai_familiarity"):
                        if (c := cov.get(f"{g}/{t}/{a}", {}).get(name)) is not None:
                            rows.append([f"{g}/{t}/{a}", name, fmt(c["spearman"]), interval(c["bootstrap_ci95"], "95%"), raters(c["raters"])])
        out += table(("Group/task/arm", "Covariate", "Spearman", "Bootstrap CI", "n"), rows)

    out += ["**A0o against A3.**", ""]
    if rating is None:
        out += missing(rep, "rating")
    else:
        a = rating["descriptive"]["A0o_descriptive"]
        out += table(("A0o detection", "A0o - A3", "Interval", "n"),
                     [[fmt(a["detection_A0o"]), fmt(a["difference_A0o_minus_A3"]), interval(a["difference_ci95"], "95%"), raters(a["raters"])]])

    out += ["**Rater-level accuracy by arm.**", ""]
    if rating is None:
        out += missing(rep, "rating")
    else:
        d = rating["descriptive"]
        out += table(("Group/task/arm", "Accuracy", "Interval", "Mean d'", "n"),
                     [[f"{g}/{t}/{a}", fmt(r["accuracy"]), interval(r["ci95"], "95%"), fmt(r["mean_dprime"]), raters(r["raters"])]
                      for g in ("grantee", "stranger") for t in ("style", "opinion") for a in ARMS if (r := d.get(f"{g}/{t}/{a}")) is not None])

    out += ["**No-dodge sensitivity of H1.**", ""]
    if rating is None:
        out += missing(rep, "rating")
    else:
        r = rating["H1_no_dodge_sensitivity"]
        out += table(("A0 - A3", "Interval", "p (unadjusted)", "n"),
                     [[fmt(r["mean_difference_A0_minus_A3"]), interval(r["ci95_two_sided"], "95%"), fmt_p(r["p_one_sided"]), raters(r["raters"])]])

    out += ["**H1 and H1b on shown trials only** (sensitivity: without the trials counted as spotted because the reply gave itself away; and H1 with those counted against A3 only).", ""]
    if rating is None:
        out += missing(rep, "rating")
    else:
        r, b = rating["H1_shown_trials_only_sensitivity"], rating["H1b_shown_trials_only_sensitivity"]
        w = rating["H1_baseline_given_away_left_out_sensitivity"]
        out += table(("Result", "Estimate", "Interval", "p (unadjusted)", "n"),
                     [["A0 - A3", fmt(r["mean_difference_A0_minus_A3"]), interval(r["ci95_two_sided"], "95%"), fmt_p(r["p_one_sided"]), raters(r["raters"])],
                      ["A0 - A3, A0's left out and A3's counted", fmt(w["mean_difference_A0_minus_A3"]), interval(w["ci95_two_sided"], "95%"),
                       fmt_p(w["p_one_sided"]), raters(w["raters"])],
                      ["A3 accuracy", fmt(b["mean"]), interval(b["ci90"], "90%"), fmt_p(b["p"]), raters(b["raters"])]])
        away = [[k, fmt(n)] for g in ("grantee", "stranger") for t in ("style", "opinion") for a in ARMS
                if (n := rating["given_away_trials"].get(k := f"{g}/{t}/{a}")) is not None]
        out += table(("Group/task/arm", "Trials counted as spotted"), away) if away else ["No reply gave itself away.", ""]

    out += ["**Estimation model** (decides nothing; the t tests do).", ""]
    m = rep.get("mixed-model")
    if m is None:
        out += missing(rep, "mixed-model")
    else:
        rows = [[h, fmt_p(m[h + "_wald"][key])] for h, key in (("H1", "p_one_sided"), ("H7", "p_two_sided")) if h + "_wald" in m]
        out += [f"{fmt(m['trials'])} trials, {fmt(m['raters'])} raters.", "", *table(("Contrast", "Wald p"), rows)]

    out += ["**Leak rate on must-abstain items** (descriptive).", ""]
    leak = None if mqa is None else mqa["leak_rate"]
    if leak is None or leak.get("computed") is not True:
        out += [f"Not run: {rep.why['mqa'] if mqa is None else 'no must-abstain sheet'}.", ""]
    else:
        out += table(("Arm", "Leak rate", "Count", "Wilson", "Cluster bootstrap"),
                     [[a, fmt(r["estimate"]), f"{fmt(r['k'])} of {fmt(r['n'])}", interval(r["wilson95"], "95%"), interval(r["cluster_bootstrap95"], "95%")]
                      for a in ARMS if (r := leak.get(a)) is not None])

    out += ["**Memory QA on what Counterparts said** (Amendment 2c: descriptive, in no family).", ""]
    c = rep.get("counterpart")
    if c is None:
        out += missing(rep, "counterpart")
    else:
        if c.get("sample") != "counterpart":
            raise TablesError("--counterpart: not a counterpart-sample report")
        rows = []
        for key, name in (("accuracy", "Answerable accuracy"), ("abstained_on_answerable", "Abstained on answerable"),
                          ("abstained_on_must_abstain", "Abstained on must-abstain"), ("leak_rate", "Leak rate")):
            for a in ARMS:
                if (r := c[key].get(a)) is not None:
                    rows.append([name, a, fmt(r["estimate"]), f"{fmt(r['k'])} of {fmt(r['n'])}", interval(r["wilson95"], "95%"),
                                 interval(r["cluster_bootstrap95"], "95%")])
        out += table(("Measure", "Arm", "Estimate", "Count", "Wilson", "Cluster bootstrap"), rows)

    out += ["**Decision arms.**", ""]
    if dec is None:
        out += missing(rep, "decisions")
    else:
        rows, seen = [], set()
        for r in (dec, rep.get("decisions-b")):
            for a in ARMS:
                if r is None or a not in r["arms"] or a in seen:
                    continue
                seen.add(a)
                e = r["arms"][a]
                n = e["normalised_accuracy"]
                p = e.get("probability", {})
                rows.append([a, fmt(e["accuracy_stable"]), fmt(e["accuracy_all_mean_over_waves"]), fmt(n["value"]), fmt(e["accuracy_stable_seen"]["accuracy"]),
                             fmt(e["accuracy_stable_unseen"]["accuracy"]), *(fmt(p[k]) if k in p else "-" for k in ("log_loss", "brier", "ece_10_bins")),
                             fmt(e["coverage"]), fmt(e["format_break_share"]), fmt(e["repetition_share"]) if "repetition_share" in e else "-",
                             fmt(e["riskier_share"]) if "riskier_share" in e else "-",
                             fmt(e["self_agreement"]["mean"]) if "self_agreement" in e else "-"])
        out += table(("Arm", "Stable", "All, mean of waves", "Normalised", "Seen", "Unseen", "Log loss", "Brier", "ECE", "Coverage", "Format breaks", "Repeats a sentence",
                      "Riskier choices", "Self-agreement"), rows)
        out += table(("Step", "Difference", "Interval", "n"),
                     [[f"{a} - {b}", fmt(r["difference"]), interval(r["ci95"], "95%"), f"{fmt(r['n'])} stable items"]
                      for a in ARMS for b in ARMS if (r := dec["paired_steps"].get(f"{a} - {b}")) is not None])
        out += table(("Contrast", "All-items difference", "Sign-flip p (sensitivity)", "n"),
                     [[h, fmt(s["mean_difference"]), fmt_p(s["p_one_sided_sign_flip"]), f"{fmt(s['n'])} vignettes"]
                      for h in decisions.FAMILY if (s := dec["tests"][h].get("sensitivity_all_items")) is not None])

    out += ["**Probes: share answered** (presence probes are never tested).", ""]
    probes = rep.get("probes")
    if probes is None:
        out += missing(rep, "probes")
    else:
        out += table(("Probes", "Arm", "Answer rate", "Count", "Wilson"),
                     [[kind, a, fmt(r["answer_rate"]), f"{fmt(r['answered'])} of {fmt(r['n'])}", interval(r["wilson95"], "95%")]
                      for kind in ("absence", "presence") for a in ARMS if (r := probes[kind].get(a)) is not None])

    out += distortion_table(rep)
    out += real_decisions_table(rep)
    out += habit_probe_table(rep)
    out += by_class_tables(rep)
    out += ["**The frozen-set retrieval comparison:** not an input here (`retrieval_select describe-frozen` writes its own report).", "",
            f"**The third-party training run:** {NOT_WRITTEN}.", ""]
    return out


def render(rep: Reports) -> str:
    out = ["## 6 Results", "",
           "Made by `python -m splinter.eval.results_tables` from the scorers' reports; it computes no statistic. Aggregates only.", ""]
    for section in (data_collected, checks, results, exploratory):
        out += section(rep)
    out += ["### Inputs", ""]
    out += table(("Report", "Written by", "sha256"),
                 [[f"--{flag}", f"`{cmd}`", rep.sha.get(flag, "not run: " + rep.why.get(flag, "not read"))] for flag, (_, cmd) in INPUTS.items()])
    return "\n".join(out).rstrip("\n") + "\n"


def build(paths: Mapping[str, Path | None]) -> tuple[str, Reports]:
    """The Markdown and the reports read. Raises TablesError on a report this command refuses; its message holds no value."""
    try:
        rep = Reports(paths)
        return render(rep), rep
    except TablesError:
        raise
    except (KeyError, TypeError, AttributeError, StopIteration, ValueError) as e:  # the exception's text could hold a value
        raise TablesError(f"a report does not have the shape its scorer writes ({type(e).__name__})") from None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.results_tables", description="The paper's results tables from the scorers' reports")
    for flag, (what, cmd) in INPUTS.items():
        ap.add_argument(f"--{flag}", type=Path, help=f"the {what} (`{cmd}`); without it its rows say not run")
    ap.add_argument("--out", type=Path, required=True, help="a new Markdown file; aggregates only")
    args = ap.parse_args(argv)
    try:
        text, rep = build({flag: getattr(args, flag.replace("-", "_")) for flag in INPUTS})
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    except (TablesError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"reports_read": sorted(rep.sha), "reports_missing": sorted(f for f in INPUTS if f not in rep.sha),
                      "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
