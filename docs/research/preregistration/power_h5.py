"""H5's statistic and test (Amendment 2b): type I error and power. Reads no data.

  python docs/research/preregistration/power_h5.py > docs/research/preregistration/power_h5-output.txt

Statistic (plan section 5, Decisions): mean over vignettes of the arm's agreement with the Owner's two waves (0, 1/2 or 1),
divided by the Owner's retest agreement (the share of stable items). With two options an unstable item scores 1/2 whatever
the arm chooses, so a vignette is one of three kinds: stable and agreed, stable and not, unstable. Model: an item is stable
with probability r, and on a stable item the arm agrees with probability q; the true ratio is then q + (1 - r) / (2 r).
The bootstrap over vignettes is therefore a multinomial draw of the three counts, so each distinct data set is bootstrapped once.
Candidates: the percentile bootstrap (p = (1 + resamples below .75) / (B + 1)), BCa, and the studentised (bootstrap-t).
The studentised one is what `eval.decisions` runs: it is the one that holds the nominal level below.
"""

import numpy as np
from scipy.stats import norm

B, SETS, SEED, BAR = 10_000, 20_000, 20261220, 0.75
METHODS = ("percentile", "bca", "studentised")


def stat(h, m, u):
    s = h + m
    with np.errstate(divide="ignore", invalid="ignore"):
        return (h + u / 2) / s


def se(h, m, u):
    """Delta-method (linearisation) standard error of the ratio over items."""
    n = h + m + u
    r, s = stat(h, m, u), (h + m) / n
    ss = h * (1 - r) ** 2 + m * r**2 + u * 0.25  # sum of (value - ratio * stable)^2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(ss / (n - 1) / n) / s


def p_values(h, m, u, rng):
    n = h + m + u
    hs, ms, us = rng.multinomial(n, [h / n, m / n, u / n], size=B).T
    boot, theta = stat(hs, ms, us), stat(h, m, u)
    below = (hs + u * 0 + 5 * ms > 2 * n)  # ratio < .75 exactly, in integers
    pct = (1 + below.sum()) / (B + 1)
    # BCa: the level a at which the BCa lower limit equals .75, found by inverting its percentile map
    z0 = norm.ppf(np.clip(((boot < theta).sum() + 0.5 * (boot == theta).sum()) / B, 1 / B, 1 - 1 / B))
    jack = np.array([stat(h - 1, m, u), stat(h, m - 1, u), stat(h, m, u - 1)])
    w = np.array([h, m, u], float)
    d = (w * jack).sum() / n - jack
    d = np.where(w > 0, d, 0.0)
    acc = (w * d**3).sum() / (6 * max((w * d**2).sum(), 1e-30) ** 1.5)
    zq = norm.ppf(np.clip((1 + below.sum()) / (B + 1), 1 / (B + 1), 1 - 1 / (B + 1))) - z0
    bca = norm.cdf(zq / (1 + acc * zq) - z0)
    # studentised: p = (1 + #{t* >= t_observed}) / (B + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tstar, tobs = (boot - theta) / se(hs, ms, us), (theta - BAR) / se(h, m, u)
    stud = (1 + (tstar >= tobs).sum()) / (B + 1)
    return pct, bca, stud


def rejection(n, r, truth, sets, alphas, rng, cache):
    q = truth - (1 - r) / (2 * r)
    draws = rng.multinomial(n, [r * q, r * (1 - q), 1 - r], size=sets)
    keys, counts = np.unique(draws, axis=0, return_counts=True)
    out = {(k, a): 0 for k in METHODS for a in alphas}
    for (h, m, u), c in zip(keys.tolist(), counts.tolist()):
        if (h, m, u) not in cache:
            cache[(h, m, u)] = p_values(h, m, u, np.random.default_rng([SEED, h, m, u]))
        for name, p in zip(METHODS, cache[(h, m, u)]):
            for a in alphas:
                out[(name, a)] += c * (p < a)
    return {k: v / sets for k, v in out.items()}


def main():
    rng, cache = np.random.default_rng(SEED), {}
    alphas = (0.05, 0.0125)  # alone, and Holm's first step of the primary family
    print(f"B={B}, {SETS} data sets per cell, seed {SEED}. Monte Carlo SE about .0015 at .05 and .0008 at .0125.")
    print("\nType I error: true ratio .75 (nominal = alpha)")
    print(f"{'n':>4} {'retest':>6} " + " ".join(f"{m + '@' + str(a):>18}" for m in METHODS for a in alphas))
    for n in (150, 200, 300):
        for r in (0.7, 0.8, 0.9):
            got = rejection(n, r, BAR, SETS, alphas, rng, cache)
            print(f"{n:>4} {r:>6} " + " ".join(f"{got[(m, a)]:>18.4f}" for m in METHODS for a in alphas), flush=True)
    print("\nPower of the studentised test, the one the scorer runs (retest .8)")
    print(f"{'n':>4} {'truth':>6} {'alpha .05':>10} {'alpha .0125':>12}")
    for n in (150, 200, 300):
        for truth in (0.80, 0.825, 0.85, 0.875):
            got = rejection(n, 0.8, truth, SETS, alphas, rng, cache)
            print(f"{n:>4} {truth:>6} {got[('studentised', 0.05)]:>10.3f} {got[('studentised', 0.0125)]:>12.3f}", flush=True)
    print("\nHalf-width at truth .875, retest .8 (1.96 x the sampling SD of the statistic over data sets)")
    for n in (150, 200, 300):
        q = 0.875 - 0.125
        d = rng.multinomial(n, [0.8 * q, 0.8 * (1 - q), 0.2], size=200_000).T
        print(f"  n={n}: +-{1.96 * np.std(stat(*d)):.3f}")
    print("\nThe old line in power-output.txt (accuracy and retest taken as independent) was +-0.115, 0.100, 0.082.")


if __name__ == "__main__":
    main()
