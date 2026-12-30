"""What can 240 more answers of ONE person show? Invented people (`simulate.py`), one-sided paired z test at 5%.

1. "Guess first" against plain choices. 60 answers are known; then five blocks of 48. Before a block both predictors seal a
   probability for every question; after it both learn from the answers. Compared over the 240 sealed answers.
2. The worth of the 240 answers: guess first after 300 answers against itself after the first 60, on 200 other questions.

Each on right or wrong, and on the log score of the sealed probability.

  python power.py > power-output.txt      (numpy; four processes; about half a minute)
"""

from multiprocessing import Pool

import numpy as np
import simulate as s

KNOWN, BLOCK, PEOPLE = 60, 48, 200


def shown(better, worse, y):
    right = [((q > 0.5) == y).astype(float) for q in (better, worse)]
    logs = [np.log(np.where(y, q, 1 - q).clip(1e-6)) for q in (better, worse)]
    z = [(a - b).mean() / ((a - b).std(ddof=1) / np.sqrt(len(y)) + 1e-12) > 1.645 for a, b in (right, logs)]
    return [right[0].mean(), right[1].mean(), *z]


def one(job):
    p = s.Person(*job, 0.7)
    n, none, flat = len(p.y), np.zeros((0, len(p.v))), np.sqrt(1 + np.pi * p.so**2 / 8)
    sealed, test = {}, []
    for first in (True, False):
        Z, table = np.c_[p.X, p.g if first else 0 * p.g], s.reading(p.so, first, False)
        P, w, a = np.zeros(n), np.zeros(len(p.v)), 0
        for b in (KNOWN, *range(KNOWN + BLOCK, n + 1, BLOCK)):
            P[a:b] = s.sig(Z[a:b] @ w / flat)
            w = s.fit(Z[:b], p.y[:b], 2 * p.sure[:b], table, none, np.zeros(0), 1.0, 0 * w, p.v, w)
            if first and b in (KNOWN, n):
                test.append(s.sig(np.c_[p.TX, p.tg][:200] @ w / flat))
            a = b
        sealed[first] = P[KNOWN:]
    return shown(sealed[True], sealed[False], p.y[KNOWN:]) + shown(test[1], test[0], p.ty[:200])


if __name__ == "__main__":
    with Pool(4) as pool:
        for share in s.SHARES:
            r = 100 * np.mean(pool.map(one, [(i, share) for i in range(PEOPLE)]), axis=0)
            print(f"{share:.0%} of a choice comes from lasting weights; {PEOPLE} invented people")
            for name, (a, b, right, log) in (("guess first, plain choices", r[:4]), ("after 300 answers, after 60", r[4:])):
                print(
                    f"  {name}: {a:.1f}% and {b:.1f}% right; shown in {right:.0f}% of people by right or wrong, {log:.0f}% by log score"
                )
