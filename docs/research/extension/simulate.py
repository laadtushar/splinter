"""Which way of asking teaches a predictor most about one person? Invented people only; no real answer is read.

An invented person has a weight for each of 19 values, a small change of those weights in each of 9 life areas, a one-off pull
in every situation, and answer noise. A question sets two values against each other, 5 to 9 steps apart on the value circle.
Part of the one-off pull (COMMON) is felt by everybody, so somebody who knows only "what most people would do" sees it with
correlation r. A predictor learns from 60, 120 or 300 answers and is scored on the person's own answers to 400 new questions.
Every row uses the same people, questions and answers, so the last columns are paired differences from "choices only".

  python simulate.py > output.txt      (numpy; four processes; one to two minutes)
"""

from functools import cache
from multiprocessing import Pool

import numpy as np

VALUES, AREAS, SD, NOISE, COMMON = 19, 9, 3.3, np.pi / np.sqrt(3), 0.4
ASKED, PEOPLE, SHARES = (60, 120, 300), 120, (0.5, 0.75)  # SHARES: how much of a choice comes from lasting weights
GRID = np.linspace(-14, 14, 281)
SURE = (1.6, 4.2)  # slightly / fairly / very sure, by how strong the pull felt, read with SURE_BLUR of noise
SURE_BLUR, TAP_ASSUMED = 1.5, 0.7


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class Person:
    def __init__(self, seed, share, r, shared=0.0):
        self.rng = rng = np.random.default_rng(seed)
        self.sv, self.sa, self.so = np.sqrt(share * 0.375) * SD, np.sqrt(share * 0.125) * SD, np.sqrt(1 - share) * SD
        self.crowd = np.sqrt(shared) * rng.normal(0, self.sv, VALUES)  # what people have in common, in the weights
        self.w = np.r_[self.crowd + np.sqrt(1 - shared) * rng.normal(0, self.sv, VALUES), rng.normal(0, self.sa, VALUES * AREAS)]
        self.v = np.r_[np.full(VALUES, self.sv**2), np.full(VALUES * AREAS, self.sa**2), 4.0]
        self.X, self.pull, self.g = self.questions(max(ASKED), r)
        self.y, self.sure, self.tap = react(rng, self.X @ self.w, self.pull)
        self.TX, tp, self.tg = self.questions(400, r)
        self.ty, self.again = (react(rng, self.TX @ self.w, tp)[0] for _ in range(2))

    def questions(self, n, r):
        rng, k = self.rng, np.arange(n)
        i, a = rng.integers(0, VALUES, n), rng.integers(0, AREAS, n)
        j = (i + rng.integers(5, 10, n)) % VALUES
        X = np.zeros((n, VALUES * (1 + AREAS)))
        X[k, i], X[k, j], X[k, VALUES * (1 + a) + i], X[k, VALUES * (1 + a) + j] = 1, -1, 1, -1
        common = rng.normal(0, 1, n)
        pull = self.so * (np.sqrt(COMMON) * common + np.sqrt(1 - COMMON) * rng.normal(0, 1, n))
        return X, pull, r * common + np.sqrt(1 - r * r) * rng.normal(0, 1, n)


def react(rng, lasting, pull):
    """One answer: the option, how sure (0 to 2), and whether it was "me" (the lasting part decided) or "just this case"."""
    felt = lasting + pull + rng.logistic(size=lasting.shape)
    sure = np.digitize(np.abs(felt) + rng.normal(0, SURE_BLUR, felt.shape), SURE)
    return felt > 0, sure, (np.abs(lasting) > np.abs(pull)) & ((lasting > 0) == (felt > 0))


@cache
def reading(so, sure, tap):
    """log P(this option, this sureness, this tap | the lasting part leans s towards it) over GRID, with two derivatives."""
    rng, n = np.random.default_rng(5), 6000
    lean = np.broadcast_to(GRID, (n, len(GRID)))
    y, c, t = react(rng, lean, np.broadcast_to(rng.normal(0, so, (n, 1)), lean.shape))
    t = np.where(rng.random(t.shape) < TAP_ASSUMED, t, ~t)
    bell = np.exp(-0.5 * (np.arange(-12, 13) / 4) ** 2)
    first, second = [], []
    for a in range(3):
        for b in range(2):
            p = (y & ((c == a) | (not sure)) & ((t == b) | (not tap))).mean(0)
            f = np.log(np.convolve(np.pad(p, 12, mode="edge"), bell / bell.sum(), "valid").clip(1e-4))
            first.append(np.gradient(f, GRID))
            second.append(np.minimum(np.gradient(first[-1], GRID), -0.01))
    return np.array(first), np.array(second)


def fit(Z, y, kind, table, R, r, s2, m, v, w):
    """Bayesian fit of one weight vector: answers through `table`, direct readings `r` as linear rows R with variance s2."""
    side, P, RR, Rr = np.where(y, 1.0, -1.0), np.diag(1 / v), R.T @ R / s2, R.T @ r / s2
    for _ in range(7):
        at = ((side * (Z @ w)).clip(GRID[0], GRID[-1]) - GRID[0]) / (GRID[1] - GRID[0])
        g, h = table[0][kind, at.astype(int)] * side, -table[1][kind, at.astype(int)]
        w = w + 0.85 * np.linalg.solve((Z * h[:, None]).T @ Z + RR + P, Z.T @ g + Rr - RR @ w - (w - m) / v)
    return w


def learn(p, guess=False, sure=False, tap=None, line=None, twice=False, amount=None, crowd=None):
    """% right on the new questions after each number of answers. `tap`: how often the tap is right. `line` = (which answers get
    one written sentence, what the sentence says). `amount` = (noise, share of "never", agreement with the choice weights)."""
    n, out = max(ASKED), []
    Z, T = np.c_[p.X, p.g if guess else 0 * p.g], np.c_[p.TX, p.tg if guess else 0 * p.tg]
    m, v, R, s2, read, have = np.zeros(len(p.v)), p.v.copy(), np.c_[p.X, np.zeros(n)], NOISE**2, None, np.zeros(n, bool)
    if crowd:
        m[:VALUES] = p.crowd if crowd == "right" else p.rng.permutation(p.crowd)
        v[:VALUES] *= 0.5
    pressed = np.where(p.rng.random(n) < (tap or 0), p.tap, ~p.tap)
    kind, table = 2 * p.sure + pressed, reading(p.so, sure, bool(tap))
    if amount:
        noise, never, rho = amount
        other = np.r_[p.rng.normal(0, p.sv, VALUES), p.rng.normal(0, p.sa, VALUES * AREAS)]
        read = p.X @ (rho * p.w + np.sqrt(1 - rho**2) * other) + p.pull + p.rng.normal(0, noise * NOISE, n)
        cap = np.quantile(np.abs(read), 1 - never)
        read, s2 = np.where(np.abs(read) > cap, 1.25 * np.sign(read) * cap, read), p.so**2 + (noise * NOISE) ** 2
    if line:
        lasting, blur = p.X @ p.w, p.rng.normal(0, NOISE, n)
        read = {
            "the lasting part": lasting + blur,
            "this one case": lasting + p.pull + blur,
            "an excuse": np.where(p.y, 1, -1) * np.abs(lasting + blur),
        }[line[1]]
    second = react(p.rng, p.X @ p.w, p.pull)[0]
    w = m
    for b in range(30, n + 1, 30) if line and line[0] == "misses" else ASKED:
        if line:
            new = np.arange(b - 30, b) if line[0] == "misses" else np.arange(b)
            have[new] = (line[0] == "all") | ((Z[new] @ w > 0) != p.y[new])
        rows, h = np.arange(b // 2 if twice else b), np.flatnonzero(have[:b])
        if amount:
            w = fit(Z[:0], p.y[:0], kind[:0], table, R[rows], read[rows], s2, m, v, w)
        elif twice:  # half as many questions, each answered twice
            Z2, y2, kind2 = np.r_[Z[rows], Z[rows]], np.r_[p.y[rows], second[rows]], np.r_[kind[rows], kind[rows]]
            w = fit(Z2, y2, kind2, table, R[:0], np.zeros(0), s2, m, v, w)
        else:
            w = fit(Z[rows], p.y[rows], kind[rows], table, R[h], read[h] if line else np.zeros(0), s2, m, v, w)
        if b in ASKED:
            out.append(((T @ w > 0) == p.ty).mean())
    return out


ROWS = [
    ("Choices only", {}),
    ("+ how sure", {"sure": True}),
    ("+ what most people would do (r .7)", {"guess": True}),
    ("+ what most people would do (r .4)", {"guess": True, "r": 0.4}),
    ("+ a useless guess (r 0)", {"guess": True, "r": 0.0}),
    ("GUESS FIRST: what most people would do (r .7) + how sure", {"guess": True, "sure": True}),
    ("  the same with a weak guess (r .4)", {"guess": True, "sure": True, "r": 0.4}),
    ("  the same with a useless guess (r 0)", {"guess": True, "sure": True, "r": 0.0}),
    ("  the same and a tap 'me / just this case', 75% right", {"guess": True, "sure": True, "tap": 0.75}),
    ("+ the tap alone, 75% right", {"tap": 0.75}),
    ("+ a sentence on misses: says the lasting part", {"line": ("misses", "the lasting part")}),
    ("+ a sentence on misses: says what decided this one case", {"line": ("misses", "this one case")}),
    ("+ a sentence on misses: an excuse for the answer", {"line": ("misses", "an excuse")}),
    ("+ a sentence on every answer: the lasting part", {"line": ("all", "the lasting part")}),
    ("+ a sentence on every answer: this one case", {"line": ("all", "this one case")}),
    ("Half as many questions, each asked twice", {"twice": True}),
    ("Amounts instead, as steady as choices", {"amount": (1, 0, 1)}),
    ("Amounts, twice the noise, 25% 'never', weights agree .9", {"amount": (2, 0.25, 0.9)}),
    ("People share half of their weights: choices only", {"shared": 0.5}),
    ("  start from the right crowd", {"shared": 0.5, "crowd": "right"}),
    ("  start from a wrong crowd", {"shared": 0.5, "crowd": "wrong"}),
]


def one(job):
    seed, share, i = job
    kw = dict(ROWS[i][1])
    p = Person(seed, share, kw.pop("r", 0.7), kw.pop("shared", 0.0))
    return learn(p, **kw) + [((p.TX @ p.w > 0) == p.ty).mean(), (p.ty == p.again).mean()]


if __name__ == "__main__":
    with Pool(4) as pool:
        for share in SHARES:
            got = pool.map(one, [(seed, share, i) for i in range(len(ROWS)) for seed in range(PEOPLE)], chunksize=30)
            t = 100 * np.array(got).reshape(len(ROWS), PEOPLE, 5)
            print(f"\n{share:.0%} of a choice comes from lasting weights; {PEOPLE} invented people; % right on new questions")
            print(
                f"Knowing the weights exactly: {t[0, :, 3].mean():.1f}. The person's own second answer: {t[0, :, 4].mean():.1f}."
            )
            print(f"{'answers:':60}{'60':>6}{'120':>7}{'300':>7}   against the plain row, 60 and 300 (standard error)")
            for i, (name, kw) in enumerate(ROWS):
                d = t[i, :, (0, 2)] - t[18 if "shared" in kw else 0, :, (0, 2)]
                se = d.std(1, ddof=1) / np.sqrt(PEOPLE)
                gap = f"{d[0].mean():+.1f} ({se[0]:.1f})   {d[1].mean():+.1f} ({se[1]:.1f})" if d.any() else ""
                print(f"{name:60}{t[i, :, 0].mean():6.1f}{t[i, :, 1].mean():7.1f}{t[i, :, 2].mean():7.1f}   {gap}", flush=True)
