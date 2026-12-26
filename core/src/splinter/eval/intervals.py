"""Korn-Graubard one-sided intervals for clustered proportions (Amendment 1c, item 4 and 5), and the studentised bootstrap of a
ratio over clusters that H5 (Amendment 2b) and H3b (Amendment 2e) share.

Korn & Graubard (1998), "Confidence intervals for proportions with small expected number of positive
counts estimated from survey data", Survey Methodology 24(2):193-201. The interval is exact
Clopper-Pearson with the claim count n replaced by the effective sample size

    n* = p_hat (1 - p_hat) / v_hat(p_hat),   capped at n,

where p_hat = sum(y_i) / sum(m_i) over replies (clusters) and v_hat is the ratio-estimator
(linearised) variance with replies as clusters:

    v_hat = k / (k - 1) * sum((y_i - p_hat * m_i)^2) / (sum m_i)^2,    k = number of clusters.

n* = n when p_hat is 0 (the registered rule; Amendment 1c) and, by the same symmetry, when p_hat is 1
[Likely: the registration names only 0; H2b's precision can reach 1], when v_hat is 0 (no
between-cluster variation: the cap applies), and when k < 2 (the variance is undefined; no design
effect is claimed). The count handed to Clopper-Pearson is x* = n* p_hat, which is not an integer, so
the bound is the Beta quantile with real parameters:

    upper(conf) = Beta^-1(conf;     x* + 1, n* - x*)       1.0 when x* = n*
    lower(conf) = Beta^-1(1 - conf; x*,     n* - x* + 1)   0.0 when x* = 0

The one-sided p-value for H0: rate >= p0 is P(X <= x* | n*, p0) = I_{1-p0}(n* - x*, x* + 1), the
regularised incomplete beta, which is the same function the bound inverts, so the bound and the test
agree: the upper bound at confidence 1 - a is below p0 exactly when the p-value is below a.

scipy is not a dependency of core, so the regularised incomplete beta is computed here (continued
fraction, modified Lentz, after Numerical Recipes 3rd ed. section 6.4) and inverted by bisection;
tests check it against scipy values to 1e-9. Pure functions, no text, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

CONFIDENCE = 0.95
_EPS = 1e-16
_TINY = 1e-300


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 100_000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            return h
    raise ArithmeticError("incomplete beta did not converge")  # unreachable for the parameters used here


def betainc(a: float, b: float, x: float) -> float:
    """The regularised incomplete beta function I_x(a, b), a > 0, b > 0, 0 <= x <= 1."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """The x with I_x(a, b) = q, by bisection (I is increasing in x)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_upper(x: float, n: float, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson upper bound for a real count x in [0, n] out of a real n > 0."""
    _check(x, n)
    return 1.0 if x >= n else beta_ppf(confidence, x + 1.0, n - x)


def cp_lower(x: float, n: float, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson lower bound, real x and n."""
    _check(x, n)
    return 0.0 if x <= 0 else beta_ppf(1.0 - confidence, x, n - x + 1.0)


def binom_cdf(x: float, n: float, p0: float) -> float:
    """P(X <= x | n, p0) as the regularised incomplete beta, extended to real x and n:
    I_{1-p0}(n - x, x + 1); 1.0 when x >= n."""
    _check(x, n)
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must be in (0, 1)")
    return 1.0 if x >= n else betainc(n - x, x + 1.0, 1.0 - p0)


def _check(x: float, n: float) -> None:
    if not (n > 0 and 0 <= x <= n + 1e-9):
        raise ValueError("need n > 0 and 0 <= x <= n")


@dataclass(frozen=True)
class ClusteredProportion:
    clusters: int  # replies with at least one claim
    n: int  # total claims, sum of m_i
    events: int  # sum of y_i
    rate: float | None
    variance: float | None  # ratio-estimator variance of the rate; None when undefined
    n_eff: float | None  # effective sample size n*, capped at n
    x_eff: float | None  # n* * rate
    design_effect: float | None  # n / n*


def effective_sample(clusters: Sequence[tuple[int, int]], *, weighted: bool = False) -> ClusteredProportion:
    """`clusters`: per reply, (claims m_i, events y_i) with 0 <= y_i <= m_i. Replies with no claims
    carry no information about the rate and are dropped, so k counts replies with claims.

    `weighted` is for Amendment 2k item 4's estimate (`h2a_check`), where a checked claim stands for
    N/n claims: the totals are exact (int or Fraction), one reply's m_i may be 0 or below and its y_i
    above its m_i, and only the sums are bounded (0 <= sum y <= sum m). Every cluster given is kept:
    the caller passes the replies that had a claim."""
    rows = []
    for m, y in clusters:
        if not weighted and (isinstance(m, bool) or isinstance(y, bool) or not isinstance(m, int) or not isinstance(y, int) or m < 0 or not 0 <= y <= m):
            raise ValueError("each cluster needs integers with 0 <= events <= claims")
        if weighted or m > 0:
            rows.append((m, y))
    k, n, events = len(rows), sum(m for m, _ in rows), sum(y for _, y in rows)
    if n == 0:
        return ClusteredProportion(0, 0, 0, None, None, None, None, None)
    p = events / n
    variance = None
    if k >= 2:
        variance = k / (k - 1) * sum((y - p * m) ** 2 for m, y in rows) / n**2
    if p in (0.0, 1.0) or not variance:  # variance None (k < 2) or 0: no estimable design effect, so n* = n
        n_eff = float(n)
    else:
        n_eff = min(float(n), p * (1 - p) / variance)
    if weighted:  # the arithmetic above was exact; the figures are floats from here
        n, events, p, n_eff = float(n), float(events), float(p), float(n_eff)
        variance = None if variance is None else float(variance)
    return ClusteredProportion(k, n, events, p, variance, n_eff, n_eff * p, n / n_eff)


@dataclass(frozen=True)
class KornGraubardBounds:
    sample: ClusteredProportion
    upper: float | None  # one-sided upper bound at `confidence`
    lower: float | None  # one-sided lower bound at `confidence`
    confidence: float
    p_value_ge: float | None  # P(X <= x* | n*, p0), for H0: rate >= p0 (None unless p0 is given)
    p0: float | None


def korn_graubard(clusters: Sequence[tuple[int, int]], *, confidence: float = CONFIDENCE, p0: float | None = None,
                  weighted: bool = False) -> KornGraubardBounds:
    """Both one-sided bounds at `confidence`, and the one-sided p-value for H0: rate >= p0 when p0 is
    given. With no claims there is nothing to bound: upper 1.0, lower 0.0, p-value 1.0."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    s = effective_sample(clusters, weighted=weighted)
    if s.n_eff is None:
        return KornGraubardBounds(s, 1.0, 0.0, confidence, 1.0 if p0 is not None else None, p0)
    p_value = binom_cdf(s.x_eff, s.n_eff, p0) if p0 is not None else None
    return KornGraubardBounds(s, cp_upper(s.x_eff, s.n_eff, confidence), cp_lower(s.x_eff, s.n_eff, confidence), confidence, p_value, p0)


BOOTSTRAP_MIN_EVENTS = 5  # Amendment 1c, item 4: the bootstrap is reported only from 5 events up
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20261219  # fixed so the sensitivity is reproducible from the scored file


@dataclass(frozen=True)
class BootstrapUpper:
    reported: bool  # False when fewer than BOOTSTRAP_MIN_EVENTS events (the bound would sit at or near 0)
    events: int
    upper: float | None  # percentile upper bound of the rate at `confidence`
    confidence: float
    reps: int
    seed: int


def cluster_bootstrap_upper(clusters: Sequence[tuple[int, int]], *, confidence: float = CONFIDENCE,
                            reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> BootstrapUpper:
    """Sensitivity analysis for the Korn-Graubard bound (Amendment 1c, item 4): a one-sided percentile
    cluster bootstrap, resampling replies with claims with replacement and recomputing sum(y) / sum(m).
    The bound is the ceil(confidence * reps)-th smallest resampled rate. Seeded `random.Random`, so the
    same file gives the same number."""
    import random

    if not 0.0 < confidence < 1.0 or reps < 1:
        raise ValueError("confidence must be in (0, 1) and reps positive")
    s = effective_sample(clusters)
    rows = [(m, y) for m, y in clusters if m > 0]
    if s.events < BOOTSTRAP_MIN_EVENTS:
        return BootstrapUpper(False, s.events, None, confidence, reps, seed)
    rng, k = random.Random(seed), len(rows)
    rates = []
    for _ in range(reps):
        m_sum = y_sum = 0
        for _ in range(k):
            m, y = rows[rng.randrange(k)]
            m_sum += m
            y_sum += y
        rates.append(y_sum / m_sum)
    rates.sort()
    return BootstrapUpper(True, s.events, rates[math.ceil(confidence * reps) - 1], confidence, reps, seed)


def studentised_bootstrap(units: Sequence[tuple[float, float]], *, bar: float, reps: int, seed: int, alpha: float = 0.05) -> dict:
    """The one-sided studentised (bootstrap-t) bootstrap of the ratio sum(num) / sum(den) over `units`, one (num, den) per
    independent cluster, resampled whole and in the order given. The standard error is the linearised cluster one.

    `p_one_sided`, for H0: ratio <= `bar`, is (1 + resamples whose t is at least the observed one) / (reps + 1); `lower` is the
    bound at 1 - alpha that inverts it, so p < alpha exactly when `lower` is above `bar`. A resample with no spread counts against
    the test. With no spread in the data (every cluster has the same num / den), fewer than 2 clusters or a zero denominator,
    nothing is computable: `p_one_sided` and `lower` are None and `reason` is "no_spread" or "no_data". `percentile_lower` is the
    percentile bootstrap's bound at the same level, descriptive."""
    import random

    n = len(units)
    kinds = sorted(set(units))
    where = {k: i for i, k in enumerate(kinds)}
    codes = [where[u] for u in units]

    def ratio_se(counts):
        num = sum(c * k[0] for c, k in zip(counts, kinds))
        den = sum(c * k[1] for c, k in zip(counts, kinds))
        if not den or n < 2:
            return None, None
        ratio = num / den
        ss = sum(c * (k[0] - ratio * k[1]) ** 2 for c, k in zip(counts, kinds))
        return ratio, (math.sqrt(ss / (n - 1) / n) / (den / n) if ss > 1e-12 else 0.0)

    value, se = ratio_se([codes.count(k) for k in range(len(kinds))])
    out = {"value": value, "se": se, "lower": None, "percentile_lower": None, "p_one_sided": None}
    if not se:
        return out | {"reason": "no_data" if value is None else "no_spread"}
    observed = (value - bar) / se
    rng, cache, ts, ratios = random.Random(seed), {}, [], []
    for _ in range(reps):
        sample = rng.choices(codes, k=n)
        counts = tuple(sample.count(k) for k in range(len(kinds)))
        if counts not in cache:
            r, s = ratio_se(counts)
            cache[counts] = ((r - value) / s if s else math.inf, -math.inf if r is None else r)
        t, r = cache[counts]
        ts.append(t)
        ratios.append(r)
    ts.sort(reverse=True)
    ratios.sort()
    k = max(1, math.ceil(alpha * (reps + 1) - 1))  # p < alpha exactly when fewer than k resamples reach the observed t
    lower = value - ts[k - 1] * se
    out["p_one_sided"] = (1 + sum(t >= observed - 1e-9 for t in ts)) / (reps + 1)
    out["lower"] = lower if math.isfinite(lower) else None
    out["percentile_lower"] = ratios[k - 1] if math.isfinite(ratios[k - 1]) else None
    return out
