"""H1 and H1b with eight friends instead of nine (Amendment 2p, 2027-01-02).

Same simulator, inputs, allocation (50 trials per rater per arm), seed and number of simulations as power_amendment1.py.
Run: python3 power_amendment2p.py > power_amendment2p-output.txt
"""
import numpy as np
from scipy import stats

import power
import power_amendment2k as k2

SEED, NSIM, N = 20261219, 5000, 50
CONTRASTS = (("A0 .75 vs Twin .60", .75, .60), ("A0 .80 vs Twin .68", .80, .68))

print(f"seed={SEED}, nsim={NSIM}, {N} trials per rater per arm; power at one-sided alpha .05 and .0125 (Holm's first step)")
for k in (9, 8, 7):
    for label, base, twin in CONTRASTS:
        cells = []
        for alpha in (.05, .0125):
            power.RNG = np.random.default_rng(SEED)
            cells.append(power.power_arm_diff(base, twin, k, N, alpha=alpha, nsim=NSIM))
        print(f"k={k}  H1  {label}: {cells[0]:.3f}  {cells[1]:.3f}")
    power.RNG = np.random.default_rng(SEED)
    print(f"k={k}  H1b true .50, margin .10, alpha .05: {power.power_tost(.50, k, N, nsim=NSIM):.3f}")

print("When a friend remembers a share m of their own real replies (power_amendment2k.h1, 20,000 simulations): H1 .05, H1 .0125, H1b")
for k in (9, 8):
    for m in (0, .10):
        v = k2.h1(m, k=k)
        print(f"k={k}  m={m:.2f}: {v[0]:.3f}  {v[1]:.3f}  {v[2]:.3f}")

print("More varied raters (shared SD .35, rater-by-arm SD .50, 20,000 simulations; as in paper_review_sims.py), .75 vs .60: .05, .0125")
for k in (9, 8):
    rng = np.random.default_rng(SEED)
    shared = rng.normal(0, .35, (20000, k, 1))

    def share_right(p):
        z = (power.beta0_for(p, (.35**2 + .50**2 + .50**2) ** .5) + shared
             + rng.normal(0, .50, (20000, k, 1)) + rng.normal(0, .50, (20000, k, N)))
        return (rng.random((20000, k, N)) < 1 / (1 + np.exp(-z))).mean(2)

    t = stats.ttest_rel(share_right(.75), share_right(.60), axis=1)
    print(f"k={k}: " + "  ".join(f"{np.mean((t.pvalue < 2 * a) & (t.statistic > 0)):.3f}" for a in (.05, .0125)))

print("H1b at the secondary family's first step (.05/17): " + "  ".join(
    f"k={k} {(setattr(power, 'RNG', np.random.default_rng(SEED)), power.power_tost(.50, k, N, alpha=.05 / 17, nsim=20000))[1]:.3f}" for k in (9, 8)))

print("A0o (30 trials) minus A3 (50), mean half-width of the 95% paired-t interval, A3 .60 (rater-by-arm SD .35, 20,000 simulations; as S5 in paper_review_sims.py)")
for k in (9, 8):
    rng = np.random.default_rng(SEED)

    def right(p, n):
        z = power.beta0_for(p, (.35**2 + .50**2) ** .5) + rng.normal(0, .35, (20000, k, 1)) + rng.normal(0, .50, (20000, k, n))
        return (rng.random((20000, k, n)) < 1 / (1 + np.exp(-z))).mean(2)

    cells = []
    for p in (.60, .70):
        d = right(p, 30) - right(.60, 50)
        cells.append(f"A0o {p:.2f}: {(stats.t.ppf(.975, k - 1) * d.std(1, ddof=1) / k**.5).mean():.3f}")
    print(f"k={k}  " + "  ".join(cells))
