#!/usr/bin/env python3
"""Prior-effect-size check for the Splinter pre-registration (added 2026-12-19).

Converts published human-judge numbers from IMPersona (arXiv 2504.04332, Table 1)
and the Individual Turing Test (arXiv 2603.01289, Figure 1) to our two-alternative
forced-choice accuracy scale, then reuses power.py's simulator for the converted
contrasts. Run: python3 prior_check.py   (needs numpy, scipy, statsmodels).
Nothing here reads Owner data. Output is committed as prior_check-output.txt.

Conversion assumptions [Likely, not verified against either paper's own analysis]:
equal-variance signal detection, so yes/no d' = z(hit) - z(false alarm) and
2AFC accuracy = Phi(d'/sqrt(2)). Pass rates also carry response bias, which this
ignores. The ITT figure values do not sum to 100, so shares are re-normalised
over the six candidates, and a pairwise share GT/(GT+method) is only a rough proxy.
"""
import importlib.util
import math
import pathlib

from scipy import stats

here = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("power", here / "power.py")
power = importlib.util.module_from_spec(spec)
spec.loader.exec_module(power)

z, Phi = stats.norm.ppf, stats.norm.cdf


def afc2(hit, fa):
    d = z(hit) - z(fa)
    return d, Phi(d / math.sqrt(2))


print("== A. IMPersona Table 1 (pass rate = judged human; Human 70.53%, n=285) ==")
IMP = {"Claude+ICL+MM (best prompted)": (25.00, 96), "Llama-BFull+MM (best fine-tuned)": (44.44, 108),
       "GPT-4o+ICL+MM": (5.41, 93), "o1+ICL+MM": (12.50, 90)}
for name, (fa, n) in IMP.items():
    d, a = afc2(0.7053, fa / 100)
    print(f"{name:34s} n={n:3d} pass={fa:5.2f}%  d'={d:.2f}  implied 2AFC acc={a:.3f}")

print("\n== B. ITT Figure 1b (acquaintances, N=7; selection rates as extracted) ==")
daily = {"GT": 14, "A-Mem+LoRA": 8, "RAG+LoRA": 9, "LoRA": 9, "RAG+Base": 3, "A-Mem+Base": 2}
opin = {"GT": 18, "A-Mem+LoRA": 10, "RAG+LoRA": 8, "LoRA": 2, "RAG+Base": 5, "A-Mem+Base": 6}
for lab, t in (("daily", daily), ("opinion", opin)):
    tot = sum(t.values())
    print(f"{lab}: values sum to {tot} (not 100). GT share of the six = {t['GT']/tot:.2f} (chance 0.167)")
    for m in ("A-Mem+LoRA", "RAG+LoRA", "RAG+Base", "A-Mem+Base"):
        print(f"   pairwise proxy GT/(GT+{m}) = {t['GT']/(t['GT']+t[m]):.2f}")

print("\n== C. Power for the converted contrasts (H1 arm contrast, paired by rater, one-sided .05) ==")
print("(power.py inputs: rater logit SD .35, item SD .50; 1500 sims; grid as in power.py)")
grid = list(range(10, 90, 10)) + list(range(100, 400, 20))
for lab, pb, pt in (("registered planning: A0 .75 vs Twin .60", .75, .60),
                    ("IMPersona-implied: prompted .80 vs fine-tuned .68", .80, .68),
                    ("ITT-proxy upper: A0 .80 vs Twin .65", .80, .65)):
    for k in (9, 15):
        n = power.min_n(lambda n: power.power_arm_diff(pb, pt, k, n), grid)
        print(f"{lab:52s} k={k:2d}: trials/rater/arm = {power.fmt(n)}")
print("plan allocates 40 per rater for each of A0 and A3 (D5).")
print("\npower at the planned 40 trials/rater/arm, k=9:")
for lab, pb, pt in (("registered planning .75 vs .60", .75, .60), ("IMPersona-implied .80 vs .68", .80, .68)):
    print(f"  {lab}: {power.power_arm_diff(pb, pt, 9, 40):.2f}")
