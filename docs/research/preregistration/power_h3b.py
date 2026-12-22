"""H3b's non-inferiority test (Amendment 2e): error rate at the margin and power, studentised against percentile. Reads no data.

  python docs/research/preregistration/power_h3b.py > docs/research/preregistration/power_h3b-output.txt

H3b: on the answerable memory items, accuracy(A3) - accuracy(A2) is not below -.05. 320 items, one-sided, the bootstrap over source
exchanges. An item's difference is +1 (only A3 correct), -1 (only A2 correct) or 0, so its distribution is fixed by the two discordant
shares: with discordant share d, P(only A3) = (d + diff) / 2 and P(only A2) = (d - diff) / 2. Accuracy does not enter it except
through which d are possible: with A2 at accuracy a and A3 at a + diff, d lies between |diff| and min(2a + diff, 2(1 - a) - diff).
(At independent replies d = a3 (1 - a2) + a2 (1 - a3): about .50, .44 and .20 for A2 at .55, .70 and .90.)
Clustering: the items fall into exchanges of m; each item after an exchange's first repeats the first one's outcome with probability
rho, and is drawn afresh otherwise, so every item keeps the same shares and the true difference stays exact.

Both tests are computed on the same data sets and the same resamples of exchanges:
  percentile:   p = (1 + resamples with a difference below -.05) / (B + 1)   (Amendment 2b, the one replaced)
  studentised:  p = (1 + resamples with t* >= t observed) / (B + 1), t = (difference + .05) / linearised cluster standard error
A data set in which every exchange has the same mean difference has no spread: neither test passes it here (for the studentised one
that is the scorer's rule; the percentile one passed such a set whenever its difference was above -.05, counted in the last column).
Before the grid, the script checks its studentised p against the scorer's own function (`splinter.eval.intervals`).
The saved output is from numpy 2.4.6. numpy 2.5.0 corrected its binomial sampler, so the same seed draws other resamples there: 6 of the
69 lines change, an error rate by at most .0033 and a power by at most .0087, and no figure quoted in the pre-registration changes. The
scorer itself does not use numpy's sampler.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

B, SETS, SEED, N, MARGIN = 10_000, 10_000, 20261220, 320, 0.05
ALPHAS = (0.05, 0.005)  # alone, and about Holm's first step in the secondary family
CLUSTERING = (("no clustering", 1, 0.0), ("pairs, rho .5", 2, 0.5), ("fours, rho .5", 4, 0.5), ("fours, rho .9", 4, 0.9))
SHARES = (0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.45)


def draw_clusters(sets, m, rho, b, c, rng):
    """(sets, N/m) array of each exchange's summed difference."""
    k = N // m
    u = rng.random((sets, k, m))
    d = np.where(u < b, 1, np.where(u < b + c, -1, 0)).astype(np.int8)
    if m > 1:
        copy = rng.random((sets, k, m)) < rho
        copy[:, :, 0] = False
        d = np.where(copy, d[:, :, :1], d)
    return d.sum(axis=2, dtype=np.int16)


def p_values(counts, nums, m, rng, b_reps=B):
    """(percentile p, studentised p or None) of one data set given as the count of exchanges at each summed difference."""
    k = int(counts.sum())
    total = float((counts * nums).sum())
    theta = total / (k * m)
    boot = rng.multinomial(k, counts / k, size=b_reps)
    s1, s2 = boot @ nums, boot @ (nums**2)
    r = s1 / (k * m)
    pct = (1 + int((20 * s1 < -k * m).sum())) / (b_reps + 1)  # difference < -.05 exactly, in integers

    def se(ratio, s1, s2):  # ss = sum (num - ratio * m)^2 over exchanges
        ss = s2 - 2 * ratio * m * s1 + k * (ratio * m) ** 2
        return np.where(ss > 1e-9, np.sqrt(np.maximum(ss, 0) / (k - 1) / k) / m, 0.0)

    obs_se = float(se(theta, total, float((counts * nums**2).sum())))
    if not obs_se:
        return pct, None
    star = se(r, s1, s2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(star > 0, (r - theta) / star, np.inf)
    return pct, (1 + int((t >= (theta + MARGIN) / obs_se - 1e-9).sum())) / (b_reps + 1)


def cell(args):
    index, m, rho, d, diff = args
    b, c = (d + diff) / 2, (d - diff) / 2
    rng = np.random.default_rng([SEED, index])
    data = draw_clusters(SETS, m, rho, b, c, rng)
    nums = np.arange(-m, m + 1)
    counts = np.stack([(data == v).sum(axis=1) for v in nums], axis=1)
    keys, n_of = np.unique(counts, axis=0, return_counts=True)
    passed = np.zeros((2, len(ALPHAS)))
    flat_passing = 0
    for key, times in zip(keys, n_of):
        pct, stud = p_values(key, nums, m, rng)
        if stud is None:
            flat_passing += times * (pct < 0.05)
            continue
        for j, a in enumerate(ALPHAS):
            passed[0, j] += times * (pct < a)
            passed[1, j] += times * (stud < a)
    return passed / SETS, flat_passing / SETS


def cross_check():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "core" / "src"))
    from splinter.eval.intervals import studentised_bootstrap

    rng = np.random.default_rng([SEED, 0])
    worst = 0.0
    for m, rho in ((1, 0.0), (4, 0.5)):
        for data in draw_clusters(8, m, rho, 0.05, 0.10, rng):
            nums = np.arange(-m, m + 1)
            _, mine = p_values(np.array([(data == v).sum() for v in nums]), nums, m, rng)
            theirs = studentised_bootstrap([(float(x), float(m)) for x in data], bar=-MARGIN, reps=B, seed=SEED)["p_one_sided"]
            worst = max(worst, abs(mine - theirs))
    print(f"Cross-check with the scorer's function on 16 data sets (other random resamples): largest |p - p| = {worst:.4f}")
    assert worst < 0.02


def main():
    cross_check()
    print(f"n = {N} items, B = {B} resamples, {SETS} data sets per cell, seed {SEED}. Monte Carlo SE about .002 at .05 and .0007 at .005.")
    cells = []
    for label, m, rho in CLUSTERING:
        for d in SHARES:
            cells.append((label, m, rho, d))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        null = pool.map(cell, [(i + 1, m, rho, d, -MARGIN) for i, (_, m, rho, d) in enumerate(cells)])
        power = pool.map(cell, [(1000 + i, m, rho, d, 0.0) for i, (_, m, rho, d) in enumerate(cells)])
    head = f"{'clustering':<15} {'d':>5} {'A2 accuracy possible':>21} {'pct@.05':>8} {'stud@.05':>9} {'pct@.005':>9} {'stud@.005':>10}"
    for title, got, diff in (("Error rate: true difference exactly -.05 (nominal = alpha)", null, -MARGIN), ("Power: true difference 0", power, 0.0)):
        print(f"\n{title}\n{head}" + ("  flat sets the percentile test passed" if diff else ""))
        for (label, m, rho, d), (p, flat) in zip(cells, got):
            lo, hi = (d - diff) / 2, 1 - (d + diff) / 2  # A2 accuracy: c <= a2 <= 1 - b
            print(f"{label:<15} {d:>5.2f} {f'{lo:.3f} to {hi:.3f}':>21} {p[0, 0]:>8.4f} {p[1, 0]:>9.4f} {p[0, 1]:>9.4f} {p[1, 1]:>10.4f}"
                  + (f"  {flat:.4f}" if diff else ""))
    for j, a in enumerate(ALPHAS):
        for k, name in enumerate(("percentile", "studentised")):
            v = [p[k, j] for p, _ in null]
            print(f"\nAt alpha {a}, {name}: error rate {min(v):.4f} to {max(v):.4f}, mean {np.mean(v):.4f}, mean |error - alpha| "
                  f"{np.mean([abs(x - a) for x in v]):.4f}", end="")
    print()


if __name__ == "__main__":
    main()
