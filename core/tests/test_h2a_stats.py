"""Amendment 1c: Korn-Graubard intervals and Krippendorff's alpha, against reference values."""

from __future__ import annotations

import re

import pytest

from splinter.eval import intervals as iv
from splinter.eval.krippendorff import krippendorff_alpha_nominal as alpha

# Reference values from scipy 1.18.1 (not a dependency; computed once, offline, `uv run --no-project --with scipy`):
#   betainc(a, b, x) = scipy.special.betainc(a, b, x)
BETAINC = [  # a, b, x, I_x(a, b)
    (0.5, 0.5, 0.3, 0.36901011956554536),
    (2.5, 7.5, 0.1, 0.11508726709050743),
    (1.3, 200.7, 0.01, 0.7957492510617791),
    (30.2, 4.1, 0.9, 0.5919014544563026),
    (1.0, 59.0, 0.05, 0.9515054747505768),
    (0.2, 300.0, 0.001, 0.8164210772930461),
]
# Real-count Clopper-Pearson: upper(c) = beta.ppf(c, x+1, n-x), lower(c) = beta.ppf(1-c, x, n-x+1) (1.0 / 0.0 at the edges);
# p-value for H0: rate >= .05 is betainc(n-x, x+1, .95).
CP = [  # x, n, upper95, lower95, upper9875, lower9875, p-value
    (0.0, 59.0, 0.04950760988822693, 0.0, 0.07158053430605994, 0.0, 0.04849452524942311),
    (3.0, 100.0, 0.07571079374983004, 0.008225829107652688, 0.09416146333706507, 0.004777609656658852, 0.2578386591160158),
    (2.4, 87.3, 0.07689021743020319, 0.0060647925777507225, 0.09696883372956226, 0.0031719666451477746, 0.24766506001466118),
    (0.37, 120.5, 0.030119084993935813, 1.8363743833033134e-06, 0.04206007139259809, 4.3321529383634954e-08, 0.004858226042290234),
    (10.0, 200.0, 0.08333515106637196, 0.027374253525114488, 0.09625579944908458, 0.021648624478255937, 0.5830671820811709),
    (41.6, 50.0, 0.9118426584710044, 0.7205850641031393, 0.9316811222324186, 0.6802714811413793, 1.0),
    (50.0, 50.0, 1.0, 0.9418449208830277, 1.0, 0.9160901219920096, 1.0),
    (7.25, 540.0, 0.024803454530379285, 0.006418886260020059, 0.02934371807762124, 0.004797154395972522, 4.913956791856912e-06),
]


@pytest.mark.parametrize("a,b,x,want", BETAINC)
def test_betainc_matches_scipy(a, b, x, want):
    assert iv.betainc(a, b, x) == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("x,n,up,lo,up9,lo9,pv", CP)
def test_real_count_clopper_pearson_matches_scipy(x, n, up, lo, up9, lo9, pv):
    assert iv.cp_upper(x, n, 0.95) == pytest.approx(up, abs=1e-9)
    assert iv.cp_lower(x, n, 0.95) == pytest.approx(lo, abs=1e-9)
    assert iv.cp_upper(x, n, 0.9875) == pytest.approx(up9, abs=1e-9)
    assert iv.cp_lower(x, n, 0.9875) == pytest.approx(lo9, abs=1e-9)
    assert iv.binom_cdf(x, n, 0.05) == pytest.approx(pv, abs=1e-9)


def test_integer_counts_reduce_to_the_s2_clopper_pearson():
    from splinter.eval import groundedness as g
    for k, n in ((0, 59), (3, 100), (10, 200), (5, 50)):
        assert iv.cp_upper(k, n) == pytest.approx(g.clopper_pearson_upper(k, n), abs=1e-9)
        assert iv.cp_lower(k, n) == pytest.approx(g.clopper_pearson_lower(k, n), abs=1e-9)


def test_p_value_and_bound_agree():
    # the upper bound at confidence 1 - a is below p0 exactly when the p-value is below a
    for x, n in ((0.0, 80.0), (1.5, 200.0), (6.0, 150.0)):
        p = iv.binom_cdf(x, n, 0.05)
        assert iv.cp_upper(x, n, 1 - p) == pytest.approx(0.05, abs=1e-9)
        assert iv.cp_upper(x, n, 1 - p * 1.1) < 0.05 < iv.cp_upper(x, n, 1 - p * 0.9)


# --- Korn-Graubard -------------------------------------------------------------------------------

# Ten replies as (claims, ungrounded). Independent recomputation of p, v, n*, x* and scipy bounds:
#   k=10, n=32, y=4, p=.125, v=0.003729926215277778, n*=29.32363636363636, x*=3.665454545454545.
CLUSTERS = [(3, 0), (2, 1), (4, 0), (1, 1), (5, 0), (2, 0), (3, 1), (6, 0), (2, 0), (4, 1)]


def test_effective_sample_and_bounds_match_the_independent_computation():
    kg = iv.korn_graubard(CLUSTERS, confidence=0.95, p0=0.05)
    s = kg.sample
    assert (s.clusters, s.n, s.events, s.rate) == (10, 32, 4, 0.125)
    assert s.variance == pytest.approx(0.003729926215277778, rel=1e-12)
    assert s.n_eff == pytest.approx(29.32363636363636, rel=1e-12) and s.x_eff == pytest.approx(3.665454545454545, rel=1e-12)
    assert s.design_effect == pytest.approx(32 / 29.32363636363636)
    assert kg.upper == pytest.approx(0.27169734367016446, abs=1e-9)
    assert kg.lower == pytest.approx(0.04116064300231563, abs=1e-9)
    assert kg.p_value_ge == pytest.approx(0.9768685732272481, abs=1e-9)
    assert iv.korn_graubard(CLUSTERS, confidence=0.9875).upper == pytest.approx(0.3250410291860723, abs=1e-9)
    assert iv.korn_graubard(CLUSTERS, p0=0.5).p_value_ge == pytest.approx(2.3442448946893174e-05, abs=1e-12)


def test_n_effective_is_capped_at_n_and_set_to_n_at_zero_events():
    # events spread evenly: variance 0 -> n* = n
    even = iv.effective_sample([(4, 1)] * 5)
    assert even.variance == 0 and even.n_eff == 20.0
    # events spread more evenly than chance would: p(1 - p) / variance is far above n, and n* is capped
    spread = iv.effective_sample([(4, 1)] * 19 + [(4, 2)])
    assert spread.variance > 0 and spread.n_eff == 80.0
    zero = iv.effective_sample([(3, 0), (5, 0), (2, 0)])
    assert zero.n_eff == 10.0 and zero.x_eff == 0.0
    # zero events: plain Clopper-Pearson on n (59 claims bound the rate under 5%)
    kg = iv.korn_graubard([(1, 0)] * 59)
    assert kg.upper == pytest.approx(1 - 0.05 ** (1 / 59), abs=1e-12) and kg.upper <= 0.05
    assert iv.korn_graubard([(1, 0)] * 58).upper > 0.05
    one = iv.effective_sample([(5, 5), (3, 3)])  # p = 1 (H2b): n* = n
    assert one.n_eff == 8.0


def test_clustering_widens_the_bound_and_replies_without_claims_are_dropped():
    clustered = [(10, 5), (10, 0)] * 5  # all events in half the replies
    c = iv.korn_graubard(clustered)
    assert c.sample.n_eff < c.sample.n and c.sample.design_effect > 1
    assert c.upper > iv.korn_graubard([(1, 1)] * 25 + [(1, 0)] * 75).upper
    assert iv.effective_sample(CLUSTERS + [(0, 0)] * 3).clusters == 10
    assert iv.korn_graubard([(1, 0)]).sample.clusters == 1 and iv.korn_graubard([(1, 0)]).sample.n_eff == 1.0  # k < 2: n* = n


def test_nothing_to_bound_and_bad_input():
    kg = iv.korn_graubard([], p0=0.05)
    assert (kg.upper, kg.lower, kg.p_value_ge) == (1.0, 0.0, 1.0) and kg.sample.rate is None
    for bad in ([(2, 3)], [(-1, 0)], [(1.5, 0)], [(True, 0)]):
        with pytest.raises(ValueError):
            iv.effective_sample(bad)
    with pytest.raises(ValueError):
        iv.korn_graubard([(1, 0)], confidence=1.0)


# --- Krippendorff --------------------------------------------------------------------------------

def test_alpha_matches_krippendorffs_published_worked_example():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", the 4-coder, 12-unit example with
    # missing data (None = coder skipped the unit). Published nominal alpha = 0.743 (interval 0.849,
    # ordinal 0.815, ratio 0.797 in the same paper).
    data = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
        [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
    ]
    units = [[v for v in col if v is not None] for col in zip(*data)]
    assert round(alpha(units), 3) == 0.743
    assert alpha(units) == pytest.approx(0.743421052631579, abs=1e-12)


def test_alpha_hand_computed_two_coder_cases():
    # 10 units, 2 coders, 2 agreements broken: A = 1 1 1 1 1 1 1 1 0 0, B = 1 1 1 1 1 1 1 0 1 0 (one swap each way).
    # o_01 = o_10 = 2 (two disagreeing units, each contributes 1 per ordered pair); n_0 = 3 + ... :
    #   A has eight 1s and two 0s, B has eight 1s and two 0s, so n = 20, n_1 = 16, n_0 = 4
    #   observed disagreements = 2 * 2 = 4; expected = 2 * 16 * 4 = 128; alpha = 1 - 19 * 4 / 128 = 0.40625
    a = [1] * 8 + [0, 0]
    b = [1] * 7 + [0, 1, 0]
    assert alpha(zip(a, b)) == pytest.approx(0.40625, abs=1e-12)
    # [[1,1],[0,0],[1,0],[0,1]]: n = 8, n_1 = n_0 = 4, observed off-diagonal 4, expected 2*4*4 = 32 -> 1 - 7*4/32
    assert alpha([[1, 1], [0, 0], [1, 0], [0, 1]]) == pytest.approx(0.125, abs=1e-12)
    assert alpha([[1, 1], [0, 0]] * 5) == 1.0


def test_alpha_undefined_cases_and_unpairable_units():
    assert alpha([[1, 1], [1, 1]]) is None  # one category: D_e = 0
    assert alpha([]) is None and alpha([[1], [0]]) is None  # nothing pairable
    assert alpha([[1, 1], [0], [0, 0], [1, 0]]) == alpha([[1, 1], [0, 0], [1, 0]])  # single-value units are dropped


def test_bootstrap_not_reported_below_five_events():
    from splinter.eval.intervals import cluster_bootstrap_upper

    b = cluster_bootstrap_upper([(3, 1), (4, 1), (2, 0), (5, 2)])  # 4 events
    assert not b.reported and b.upper is None and b.events == 4


def test_bootstrap_reproducible_and_brackets_rate():
    from splinter.eval.intervals import cluster_bootstrap_upper

    clusters = [(4, 1), (3, 0), (5, 2), (2, 0), (6, 1), (3, 1), (4, 0), (2, 1)]  # 6 of 29
    a = cluster_bootstrap_upper(clusters, reps=2000)
    b = cluster_bootstrap_upper(clusters, reps=2000)
    assert a.reported and a.upper == b.upper  # seeded
    assert 6 / 29 < a.upper < 1.0
    lower_conf = cluster_bootstrap_upper(clusters, reps=2000, confidence=0.80)
    assert lower_conf.upper <= a.upper


def test_score_h2a_carries_bootstrap_sensitivity_without_changing_decision():
    from splinter.eval.h2a import score_h2a

    clusters = [(10, 0)] * 80
    out = score_h2a(clusters, holm_alpha=0.0125)
    assert out["sensitivity_cluster_bootstrap"]["reported"] is False
    assert out["passed"] is True  # 800 claims, 0 events: decision from Korn-Graubard alone


def test_the_power_port_reproduces_the_registered_table():
    """`preregistration/power_h2a-output.txt`, cell by cell, and the two figures of Amendment 2e at 540 effective claims."""
    from pathlib import Path

    from splinter.eval.h2a import h2a_power

    out = (Path(__file__).resolve().parents[2] / "docs" / "research" / "preregistration" / "power_h2a-output.txt").read_text(encoding="utf-8")
    alpha, seen = None, 0
    for line in out.splitlines():
        if line.startswith("alpha"):
            alpha = float(line.split()[1])
            continue
        rate = float(line.split(":")[0].split()[-1])
        for n, want in re.findall(r"n=(\d+) ([\d.]+)", line):
            assert f"{h2a_power(rate, int(n), alpha):.2f}" == want, (alpha, rate, n)
            seen += 1
    assert seen == 36
    assert f"{h2a_power(0.02, 540, 0.0125):.2f}" == "0.92" and f"{h2a_power(0.03, 540, 0.0125):.2f}" == "0.45"


def test_the_report_holds_the_power_at_the_achieved_effective_n_not_at_the_observed_rate():
    from splinter.eval.h2a import h2a_power, score_h2a

    got = score_h2a([(10, 0)] * 70)["achieved_power"]
    assert (got["claims"], got["claims_target"], got["target_met"], got["n"]) == (700, 700, True, 700)
    assert got["power"]["0.02"]["0.0125"] == h2a_power(0.02, 700, 0.0125)
    worse = score_h2a([(10, 1)] * 70)["achieved_power"]  # a tenth ungrounded, one in every reply: no extra clustering, same n, same power
    assert worse["n"] == 700 and worse["power"] == got["power"]
    short = score_h2a([(10, 0)] * 69)["achieved_power"]
    assert not short["target_met"] and short["claims"] == 690
    empty = score_h2a([])["achieved_power"]
    assert empty["n"] == 0 and empty["power"]["0.02"]["0.05"] is None
