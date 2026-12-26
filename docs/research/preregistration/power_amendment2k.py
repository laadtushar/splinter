"""What Amendment 2k's rules change, by simulation (no data). Every part reuses the registered simulators unchanged.

A. H5 when the answerer knows nothing personal: how often it passes, by the Owner's own test-retest agreement, before and after 2k's
   rule (retest of at least .75, and H5b's comparison as well).
B. H1 at Holm's first step (.0125) beside .05, and H1 and H1b when a rater remembers a share of their own real replies.
C. H9 at Holm's first step (`power_amendment1g.power`, exact).
D. H2a when the judge misses some false claims: the registered test alone, and with 2k's audit of a sample of the claims it called supported.
E. H3a's second condition: power of the one-sided Fisher test that the Twin declines more must-abstain than answerable questions.

  python power_amendment2k.py > power_amendment2k-output.txt      (about a minute on 4 cores; needs numpy, scipy, statsmodels)
"""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import power
import power_amendment1g as elic
import power_h5
from scipy import special, stats

SEED = 20261226
ALPHAS = (0.05, 0.0125)


def h5(args):
    """(passes H5's test, and the retest is >= .75, and beats a coin-like A0 on the same stable items) at each alpha."""
    r, q, n, sets = args
    rng = np.random.default_rng([SEED, int(1000 * r), int(1000 * q)])
    power_h5.B = 4000
    draws = rng.multinomial(n, [r * q, r * (1 - q), 1 - r], size=sets)
    keys, back = np.unique(draws, axis=0, return_inverse=True)
    p = np.array([power_h5.p_values(h, m, u, np.random.default_rng([SEED, h, m, u]))[power_h5.METHODS.index("studentised")]
                  for h, m, u in keys.tolist()])[back.ravel()]
    hits, stable = draws[:, 0], draws[:, 0] + draws[:, 1]
    other = rng.binomial(1, 0.5, (sets, n))  # a comparator that is right half the time, independent of the Twin
    c = np.array([(other[i, hits[i]:stable[i]] == 1).sum() for i in range(sets)])  # only the comparator is right
    b = np.array([(other[i, :hits[i]] == 0).sum() for i in range(sets)])  # only the Twin is right
    p5b = stats.binom.sf(b - 1, b + c, 0.5)
    out = []
    for a in ALPHAS:
        ok = p < a
        out += [ok.mean(), (ok & (stable >= 0.75 * n) & (p5b < a)).mean()]
    return (r, q), out


def h1(m, nsim=20000, k=9, n=50):
    """H1 (.75 against .60) and H1b (.50) when each rater remembers a share m of their real replies (Beta, sd .08) and is then right."""
    rng = np.random.default_rng([SEED, int(100 * m)])
    if m == 0:
        share = np.zeros((nsim, k, 1))
    else:
        conc = m * (1 - m) / min(0.08**2, m * (1 - m) / 2) - 1
        share = rng.beta(m * conc, (1 - m) * conc, (nsim, k, 1))

    def acc(p):
        b0 = power.beta0_for(p, math.hypot(power.SIG_R, power.SIG_I))
        z = b0 + rng.normal(0, power.SIG_R, (nsim, k, 1)) + rng.normal(0, power.SIG_I, (nsim, k, n))
        return ((rng.random((nsim, k, n)) < 1 / (1 + np.exp(-z))) | (rng.random((nsim, k, n)) < share)).mean(2)

    t = stats.ttest_rel(acc(0.75), acc(0.60), axis=1)
    x = acc(0.50)
    mu, se, crit = x.mean(1), x.std(1, ddof=1) / math.sqrt(k), stats.t.ppf(0.95, k - 1)
    return [np.mean((t.pvalue < 2 * a) & (t.statistic > 0)) for a in ALPHAS] + [np.mean((mu - 0.4 > crit * se) & (0.6 - mu > crit * se)), mu.mean()]


def upper_p(y, m, p0=0.05):
    """The registered p of H0: rate >= p0 (Korn-Graubard effective n, replies as clusters), one study per row of `y` and `m`, as `splinter.eval.intervals`."""
    k, total = y.shape[1], m.sum(1)
    rate = y.sum(1) / total
    var = k / (k - 1) * ((y - rate[:, None] * m) ** 2).sum(1) / total**2
    n = np.where(var > 0, np.minimum(total, rate * (1 - rate) / np.where(var > 0, var, 1)), total)
    return special.betainc(n - n * rate, n * rate + 1, 1 - p0)


def h2a(true, catches, audited=200, sims=8000, replies=233, per=3, deff=1.3):
    """Share of studies that pass on the judge's verdicts alone, and with 2k's check, at each alpha. Unsupported claims cluster in replies (beta-binomial,
    design effect `deff`); the judge catches a share `catches` of them and flags nothing else; the Owner reads `audited` of the claims it called
    supported, and each miss found counts for the claims it stands for (`splinter.eval.h2a_check`)."""
    rng = np.random.default_rng([SEED, int(1000 * true), int(100 * catches), audited])
    icc = (deff - 1) / (per - 1)
    a, b, passed = true * (1 - icc) / icc, (1 - true) * (1 - icc) / icc, np.zeros((2, 2))
    for _ in range(sims // 500):
        bad = rng.random((500, replies, per)) < rng.beta(a, b, (500, replies))[..., None]
        flagged = bad & (rng.random(bad.shape) < catches)
        order = np.where(flagged, 2.0, rng.random(bad.shape)).reshape(500, -1)
        read = (order <= np.partition(order, audited - 1, 1)[:, audited - 1, None]).reshape(bad.shape)
        weight = (~flagged).sum((1, 2)) / audited
        m, y = np.full((500, replies), float(per)), flagged.sum(2).astype(float)
        alone = upper_p(y, m)
        both = np.maximum(alone, upper_p(y + weight[:, None] * (read & bad).sum(2), m))
        passed += [[(p < x).sum() for p in (alone, both)] for x in ALPHAS]
    return (passed / (sims // 500 * 500)).ravel()


def fisher(p_must, p_ans, n1=320, n2=320, sims=4000):
    rng = np.random.default_rng([SEED, int(100 * p_must), int(100 * p_ans)])
    a, b = rng.binomial(n1, p_must, sims), rng.binomial(n2, p_ans, sims)
    p = stats.hypergeom.sf(a - 1, n1 + n2, a + b, n1)
    return [(p < x).mean() for x in ALPHAS]


def main():
    print(f"seed {SEED}. Simulated or exact; no data.\n")
    print("A. H5: share of studies that pass when the answerer gives the Owner's answer on a share q of the items the Owner answers the same way")
    print("   twice (.5 = a coin). n = 200, 3,000 data sets per cell. 'alone' = the registered test; '2k' = also a retest of at least .75 and H5b's")
    print("   comparison (McNemar against a comparator that is right half the time) at the same alpha.")
    print(f"   {'retest':>6} {'q':>5} {'alone .05':>10} {'2k .05':>8} {'alone .0125':>12} {'2k .0125':>9}")
    cells = [(r, q, 200, 3000) for r in (0.85, 0.80, 0.75, 0.70, 0.65) for q in (0.50, 0.55, 0.60)] + [(r, q, 200, 3000) for r in (0.85, 0.80) for q in (0.80, 0.85)]
    with ProcessPoolExecutor(4) as pool:
        for (r, q), v in pool.map(h5, cells):
            print(f"   {r:>6.2f} {q:>5.2f} {v[0]:>10.3f} {v[1]:>8.3f} {v[2]:>12.3f} {v[3]:>9.3f}")
    print("\nB. H1 (detection .75 for A0, .60 for A3) and H1b (A3 undetectable, +-10 points), 9 raters, 50 trials per arm, 20,000 simulations,")
    print("   when a rater remembers a share m of their own real replies and is then right whatever the arm")
    print(f"   {'m':>5} {'H1 .05':>7} {'H1 .0125':>9} {'H1b':>6} {'A3 accuracy if undetectable':>28}")
    for m in (0, 0.05, 0.10, 0.20):
        v = h1(m)
        print(f"   {m:>5.2f} {v[0]:>7.3f} {v[1]:>9.3f} {v[2]:>6.3f} {v[3]:>28.3f}")
    print("   the second planned contrast (.80 against .68, no memory), `power.power_arm_diff`, 20,000 simulations:")
    for a in ALPHAS:
        power.RNG = np.random.default_rng(SEED)
        print(f"   alpha {a}: {power.power_arm_diff(0.80, 0.68, 9, 50, alpha=a, nsim=20000):.3f}")
    print("\nC. H9 (exact McNemar, E0 at .65; between-arm correlation .3 and .7)")
    for a in ALPHAS:
        for n in (150, 160):
            print(f"   alpha {a}, {n} items: " + "; ".join(f"+{int(100 * d)} points {elic.power(n, 0.65, d, 0.3, a):.2f} to {elic.power(n, 0.65, d, 0.7, a):.2f}" for d in (0.05, 0.10)))
    print("\nD. H2a on 699 claims in 233 replies, design effect 1.3, 8,000 simulations: 'alone' = the judge's verdicts; '2k' = also the estimate with the Owner's")
    print("   check of 200 of the claims the judge called supported. A true rate of .05 or more should not pass more often than alpha.")
    print(f"   {'true':>5} {'judge catches':>13} {'alone .05':>10} {'2k .05':>8} {'alone .0125':>12} {'2k .0125':>9}")
    for true in (0.05, 0.06, 0.08, 0.01, 0.02, 0.03):
        for catches in (1.0, 0.8, 0.6):
            v = h2a(true, catches)
            print(f"   {true:>5.2f} {catches:>13.1f} {v[0]:>10.3f} {v[1]:>8.3f} {v[2]:>12.3f} {v[3]:>9.3f}")
    print("\nE. H3a's second condition: one-sided Fisher test that the Twin declines a larger share of 320 must-abstain than of 320 answerable questions")
    print(f"   {'declines must-abstain':>21} {'declines answerable':>20} {'power .05':>10} {'power .0125':>12}")
    for a, b in ((1.0, 1.0), (0.6, 0.6), (0.6, 0.5), (0.6, 0.45), (0.6, 0.4), (0.8, 0.6)):
        v = fisher(a, b)
        print(f"   {a:>21.2f} {b:>20.2f} {v[0]:>10.3f} {v[1]:>12.3f}")


if __name__ == "__main__":
    main()
