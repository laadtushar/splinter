#!/usr/bin/env python3
"""Power at the Amendment 1 allocation (2026-12-19): 50 trials per rater per arm, k = 9.

Reuses power.py's simulator unchanged (rater SD .35, item SD .50, rater-level paired t,
one-sided .05). Only the seed and the number of simulations are set here.
Run: python3 power_amendment1.py   (needs numpy, scipy, statsmodels)
Output is committed as power_amendment1-output.txt. Nothing here reads Owner data.
"""
import importlib.util
import pathlib

import numpy as np

here = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("power", here / "power.py")
power = importlib.util.module_from_spec(spec)
spec.loader.exec_module(power)

SEED, NSIM, K = 20261219, 5000, 9
CONTRASTS = (("(a) planning: A0 .75 vs Twin .60", .75, .60),
             ("(b) IMPersona-implied: .80 vs .68", .80, .68))

print(f"seed={SEED}, nsim={NSIM} per cell, k={K}; power.py inputs: rater logit SD {power.SIG_R}, "
      f"item logit SD {power.SIG_I}, one-sided alpha .05 (paired t on rater accuracies)")
for n in (40, 50):
    print(f"\n-- {n} trials per rater per arm" + ("  (previous allocation, for comparison)" if n == 40 else "  (Amendment 1)"))
    for lab, pb, pt in CONTRASTS:
        power.RNG = np.random.default_rng(SEED)      # same seed for every cell
        p = power.power_arm_diff(pb, pt, K, n, nsim=NSIM)
        se = (p * (1 - p) / NSIM) ** .5
        print(f"  {lab:38s} power = {p:.3f}  (Monte Carlo SE {se:.3f})  {'>= .80' if p >= .80 else 'BELOW .80'}")
