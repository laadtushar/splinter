#!/usr/bin/env python3
"""Power for H2a (Amendment 1c, 2026-12-19): the chance that the exact one-sided Clopper-Pearson upper
bound on the ungrounded-fact rate is at most .05, for a true rate p and n claims.

Exact (binomial enumeration, no simulation). Claims are treated as independent here; the
registered analysis divides n by the design effect (Korn & Graubard 1998), which this table
approximates by the x1.3 inflation also used for memory QA. alpha .05 is the unadjusted level;
.0125 is Holm's first step for the primary family of four.
Run: python3 power_h2a.py   (needs scipy)   Output is committed as power_h2a-output.txt.
Nothing here reads Owner data.
"""
from scipy.stats import beta, binom


def upper(k: int, n: int, alpha: float) -> float:
    return 1.0 if k == n else beta.ppf(1 - alpha, k + 1, n - k)


def power(p: float, n: int, alpha: float, threshold: float = 0.05) -> float:
    k = -1  # the largest count whose upper bound still passes
    while k + 1 <= n and upper(k + 1, n, alpha) <= threshold:
        k += 1
    return float(binom.cdf(k, n, p)) if k >= 0 else 0.0


if __name__ == "__main__":
    ns = (200, 300, 400, 520, 700, 1000)
    for alpha in (0.05, 0.0125):
        print(f"alpha {alpha} (one-sided)")
        for p in (0.01, 0.02, 0.03):
            print(f"  true rate {p:.2f}: " + "  ".join(f"n={n} {power(p, n, alpha):.2f}" for n in ns))
