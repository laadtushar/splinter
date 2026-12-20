#!/usr/bin/env python3
"""Power for Amendment 1g (2026-12-20): H9 and H10, two arms scored on the same sealed vignettes.

The test is the exact one-sided McNemar test (a binomial test on the discordant items), as §5
registers for adapters on identical items. For a baseline accuracy p0, a lift d and a correlation
rho between the two arms' per-item correctness, the joint table is
    both right   p11 = p0*p1 + rho*sqrt(p0*(1-p0)*p1*(1-p1))
    only B right p01 = p1 - p11        only A right p10 = p0 - p11
and power is summed exactly over the number of discordant items (no simulation).
Items are treated as independent; the registered analysis also reports a bootstrap over vignette
families, which this does not model. rho is unknown until both arms exist: three values are shown.
Run: python3 power_amendment1g.py   (needs scipy)   Output is committed as power_amendment1g-output.txt.
Nothing here reads Owner data.
"""
from math import sqrt

import numpy as np
from scipy.stats import binom


def power(n: int, p0: float, lift: float, rho: float, alpha: float = 0.05) -> float:
    p1 = p0 + lift
    p11 = p0 * p1 + rho * sqrt(p0 * (1 - p0) * p1 * (1 - p1))
    p01, p10 = p1 - p11, p0 - p11
    if p10 < 0:  # rho too high for these margins: every baseline hit is kept
        p01, p10 = lift, 0.0
    disc = p01 + p10
    m = np.arange(1, n + 1)  # number of discordant items
    k = binom.isf(alpha, m, 0.5) + 1  # smallest count of "only B right" that rejects at level alpha
    return float(np.sum(binom.pmf(m, n, disc) * binom.sf(k - 1, m, p01 / disc)))


def items_needed(p0: float, lift: float, rho: float, target: float = 0.8) -> int:
    lo, hi = 20, 4000
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(mid, p0, lift, rho) >= target else (mid + 1, hi)
    return lo


if __name__ == "__main__":
    ns = (40, 100, 150, 200, 300)
    print("Exact one-sided McNemar power, alpha .05, baseline accuracy .65")
    for rho in (0.3, 0.5, 0.7):
        print(f" rho {rho}")
        for lift in (0.03, 0.05, 0.08, 0.10, 0.15):
            row = "  ".join(f"n={n} {power(n, 0.65, lift, rho):.2f}" for n in ns)
            print(f"  lift {lift:.2f}: {row}   items for .80: {items_needed(0.65, lift, rho)}")
    print("Baseline .75 (less room), rho .5")
    for lift in (0.05, 0.10):
        row = "  ".join(f"n={n} {power(n, 0.75, lift, 0.5):.2f}" for n in ns)
        print(f"  lift {lift:.2f}: {row}   items for .80: {items_needed(0.75, lift, 0.5)}")
