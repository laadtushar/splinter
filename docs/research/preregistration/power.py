#!/usr/bin/env python3
"""Power and precision computations for the Splinter pre-registration draft.

Run:  python3 power.py   (needs numpy, scipy, statsmodels; fixed seed)
All inputs are assumptions stated in the code; nothing here reads Owner data.
Output is committed as power-output.txt next to this file.
"""
import math
import warnings
warnings.filterwarnings('ignore')
import numpy as np
from scipy import stats, optimize
from statsmodels.stats.proportion import proportion_confint, proportion_effectsize
from statsmodels.stats.power import NormalIndPower

RNG = np.random.default_rng(20261218)
ALPHA, POWER = 0.05, 0.80
SIG_R, SIG_I = 0.35, 0.50          # logit SDs, rater and item random intercepts [Guessing]
NSIM = 1500
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(60)


def d2afc(acc):                      # 2AFC: acc = Phi(d'/sqrt2)
    return math.sqrt(2) * stats.norm.ppf(acc)


def beta0_for(p, sig_tot):          # intercept giving marginal accuracy p
    f = lambda b: (GH_W * stats.norm.cdf(0) * 0 + GH_W * 1 / (1 + np.exp(-(b + sig_tot * GH_X)))).sum() / GH_W.sum() - p
    return optimize.brentq(f, -5, 5)


def sim_acc(p, k, n, sig_r=SIG_R, sig_i=SIG_I, nsim=NSIM):
    """Per-rater accuracy matrix (nsim,k). Items are distinct per rater trial."""
    b0 = beta0_for(p, math.hypot(sig_r, sig_i))
    u = RNG.normal(0, sig_r, (nsim, k, 1))
    v = RNG.normal(0, sig_i, (nsim, k, n))
    pr = 1 / (1 + np.exp(-(b0 + u + v)))
    return (RNG.random((nsim, k, n)) < pr).mean(axis=2), b0


def power_vs_chance(p, k, n, alpha=ALPHA, **kw):
    a, _ = sim_acc(p, k, n, **kw)
    t = stats.ttest_1samp(a, 0.5, axis=1)
    return float(np.mean((t.pvalue < alpha) & (t.statistic > 0)))


def power_tost(p, k, n, margin=0.10, alpha=ALPHA, **kw):
    a, _ = sim_acc(p, k, n, **kw)
    m, se = a.mean(1), a.std(1, ddof=1) / math.sqrt(k)
    tc = stats.t.ppf(1 - alpha, k - 1)
    return float(np.mean((m - 0.5 + margin > tc * se) & (0.5 + margin - m > tc * se)))


def power_arm_diff(p_base, p_twin, k, n, alpha=ALPHA, **kw):
    ab, _ = sim_acc(p_base, k, n, **kw)
    at, _ = sim_acc(p_twin, k, n, **kw)
    t = stats.ttest_rel(ab, at, axis=1)
    return float(np.mean((t.pvalue < 2 * alpha) & (t.statistic > 0)))   # one-sided alpha


def fmt(n):
    return '>800 (unreachable)' if n is None else str(n)


def min_n(fn, grid):
    for n in grid:
        if fn(n) >= POWER:
            return n
    return None


def wilson_half(p, n):
    lo, hi = proportion_confint(round(p * n), n, 0.05, "wilson")
    return (hi - lo) / 2


def n_for_half(p, hw, deff=1.0):
    n = 20
    while wilson_half(p, n) > hw:
        n += 1
    return math.ceil(n * deff)


_REJ = {}


def _rej(d, alpha):
    """Boolean mask over x=0..d of the exact two-sided binomial(d,.5) rejection region."""
    key = (d, alpha)
    if key not in _REJ:
        x = np.arange(d + 1)
        pv = np.minimum(1.0, 2 * stats.binom.cdf(np.minimum(x, d - x), d, .5))
        _REJ[key] = pv < alpha
    return _REJ[key]


def mcnemar_power(n, delta, psi, alpha=ALPHA):
    """Exact conditional McNemar power. delta=p10-p01, psi=p10+p01."""
    q = ((psi + delta) / 2) / psi
    lo = max(1, int(n * psi - 6 * math.sqrt(n * psi)))
    hi = min(n, int(n * psi + 6 * math.sqrt(n * psi)))
    tot = 0.0
    for d in range(lo, hi + 1):
        m = _rej(d, alpha)
        tot += stats.binom.pmf(d, n, psi) * float(stats.binom.pmf(np.arange(d + 1), d, q)[m].sum())
    return tot


def mcnemar_n(delta, psi, alpha=ALPHA):
    lo, hi = 10, 5000
    while lo < hi:                      # power is not strictly monotone (discreteness): take
        mid = (lo + hi) // 2            # the smallest n after which 5 consecutive n all pass
        if mcnemar_power(mid, delta, psi, alpha) >= POWER:
            hi = mid
        else:
            lo = mid + 1
    n = lo
    while not all(mcnemar_power(n + j, delta, psi, alpha) >= POWER for j in range(5)):
        n += 1
    return n


def main():
    print("== 0. Assumptions ==")
    print(f"alpha={ALPHA}, power={POWER}, rater logit SD={SIG_R}, item logit SD={SIG_I}, nsim={NSIM}")
    icc = SIG_R**2 / (SIG_R**2 + SIG_I**2 + math.pi**2 / 3)
    print(f"latent rater ICC = {icc:.3f}; design effect for m trials/rater = 1+(m-1)*ICC")
    print("2AFC d' from accuracy:", {a: round(d2afc(a), 3) for a in (.55, .60, .65, .70)})

    print("\n== 1a. Discrimination vs 50%: no clustering (exact-ish normal approx) ==")
    for p in (.55, .60, .65, .70):
        es = proportion_effectsize(p, .5)
        n = NormalIndPower().solve_power(es, alpha=ALPHA, power=POWER, ratio=0, alternative="two-sided") if False else \
            math.ceil(((stats.norm.ppf(1 - ALPHA / 2) * 0.5 + stats.norm.ppf(POWER) * math.sqrt(p * (1 - p))) / (p - .5)) ** 2)
        m = 40
        print(f"acc {p:.2f} (d'={d2afc(p):.2f}): n_trials={n}; with design effect at m={m}/rater: {math.ceil(n*(1+(m-1)*icc))}")

    print("\n== 1b. Discrimination vs 50%, clustered simulation (rater random intercept + item effect) ==")
    print("min trials per rater for power>=.80, two-sided alpha=.05 (rater-mean t test); total trials = k*n")
    grid = list(range(10, 101, 10)) + list(range(120, 301, 20)) + [350, 400, 500, 600, 800]
    for p in (.60, .65, .70):
        for k in (5, 9, 12, 15, 25):
            n = min_n(lambda n: power_vs_chance(p, k, n), grid)
            print(f"acc {p:.2f} raters k={k:>2}: n/rater={fmt(n)}  total={'-' if n is None else n*k}")
    print("sensitivity, rater SD 0.7 (more heterogeneous raters), acc .60:")
    for k in (9, 15, 25, 40):
        n = min_n(lambda n: power_vs_chance(.60, k, n, sig_r=0.7), grid)
        print(f"  k={k}: n/rater={fmt(n)}")
    print("Holm first-step alpha=.0125, acc .60:")
    for k in (9, 15, 25, 40):
        n = min_n(lambda n: power_vs_chance(.60, k, n, alpha=.0125), grid)
        print(f"  k={k}: n/rater={fmt(n)}")

    print("\n== 1c. Equivalence (TOST, bounds 50% +/- 10 pp) when true accuracy is 50% ==")
    for k in (9, 15, 25):
        n = min_n(lambda n: power_tost(.50, k, n), grid)
        print(f"k={k}: n/rater={fmt(n)}")
    print("true accuracy 55%:")
    for k in (9, 15, 25):
        n = min_n(lambda n: power_tost(.55, k, n), grid)
        print(f"k={k}: n/rater={fmt(n)}")

    print("\n== 1d. Arm contrast (H1): base+bio accuracy vs Twin accuracy, paired by rater, one-sided .05 ==")
    for pb, pt in ((.75, .60), (.70, .60), (.75, .65)):
        for k in (9, 15, 25):
            n = min_n(lambda n: power_arm_diff(pb, pt, k, n), grid)
            print(f"base {pb:.2f} vs twin {pt:.2f}, k={k}: n/rater/arm={fmt(n)}")

    print("\n== 2. Memory QA: items for a 95% Wilson CI half-width <= 5pp ==")
    for p in (.5, .7, .8, .9):
        print(f"expected acc {p:.1f}: n={n_for_half(p,.05)}; with item-cluster deff 1.3: {n_for_half(p,.05,1.3)}")
    print("half-width <= 7.5pp at p=.5:", n_for_half(.5, .075), "; at p=.8:", n_for_half(.8, .075))

    print("\n== 3. Paired accuracy difference between two arms, exact McNemar, power .80 ==")
    for a in (.05, .0125):
        for psi in (.20, .30):
            row = [f"alpha={a} discordant={psi:.0%}"]
            for d in (.05, .10):
                row.append(f"delta={d:.2f}: n={mcnemar_n(d, psi, a)}")
            print("  ".join(row))

    print("\n== 4. Decision vignettes answered twice ~2 weeks apart: test-retest precision ==")
    print("agreement CI half-width (Wilson, 95%) by number of vignettes:")
    for n in (50, 100, 150, 200, 300):
        print(f"  n={n}: p=.80 -> +/-{wilson_half(.8,n)*100:.1f}pp ; p=.70 -> +/-{wilson_half(.7,n)*100:.1f}pp")
    print("n for half-width <=7.5pp at p=.8:", n_for_half(.8, .075), "; <=5pp:", n_for_half(.8, .05))
    # normalised accuracy = twin_acc / retest; delta-method SE assuming independence
    for n, at, rt in ((150, .70, .80), (200, .70, .80), (300, .70, .80)):
        se = (at / rt) * math.sqrt((at * (1 - at) / n) / at**2 + (rt * (1 - rt) / n) / rt**2)
        print(f"normalised accuracy {at/rt:.3f}: n={n} decisions & n={n} vignettes -> 95% half-width ~ +/-{1.96*se:.3f}")


if __name__ == "__main__":
    main()
