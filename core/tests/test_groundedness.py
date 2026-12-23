"""S2 acceptance 7: the grader computes the untagged-fact rate (claims with no cited Record ÷ claims) from
`twin_turn` rows and from a labelled synthetic set, and compares its 95% upper bound with 5% (H2a)."""

from __future__ import annotations

import json

import pytest

from splinter.eval import groundedness as g

# Reference values from scipy 1.18.1 (not a dependency; computed once, offline):
#   upper(k, n) = scipy.stats.beta.ppf(0.95, k + 1, n - k)        (1.0 when k == n)
#   lower(k, n) = scipy.stats.beta.ppf(0.05, k, n - k + 1)        (0.0 when k == 0)
# which is the exact one-sided 95% Clopper-Pearson bound; cross-checked with
# scipy.stats.binomtest(3, 100).proportion_ci(0.90, "exact") = (0.008225829107652686, 0.07571079374983006).
CP_REFERENCE = [  # k, n, upper, lower
    (0, 59, 0.04950760988822693, 0.0),
    (3, 100, 0.07571079374983004, 0.008225829107652688),
    (10, 200, 0.08333515106637194, 0.027374253525114488),
    (5, 50, 0.19883300251641846, 0.040236590402114567),
    (0, 100, 0.029513049607039925, 0.0),
    (50, 50, 1.0, 0.9418449208830277),
]


@pytest.mark.parametrize("k,n,upper,lower", CP_REFERENCE)
def test_clopper_pearson_matches_scipy(k, n, upper, lower):  # S2 acceptance 7
    assert g.clopper_pearson_upper(k, n) == pytest.approx(upper, abs=1e-9)
    assert g.clopper_pearson_lower(k, n) == pytest.approx(lower, abs=1e-9)


def test_the_zero_failure_bound_has_a_closed_form_and_edges_are_handled():
    for n in (1, 10, 59, 300):
        assert g.clopper_pearson_upper(0, n) == pytest.approx(1 - 0.05 ** (1 / n), abs=1e-9)
        assert g.clopper_pearson_lower(n, n) == pytest.approx(0.05 ** (1 / n), abs=1e-9)
    assert g.clopper_pearson_upper(0, 0) == 1.0 and g.clopper_pearson_lower(0, 0) == 0.0
    for bad in ((-1, 5), (6, 5), (1, -1)):
        with pytest.raises(ValueError):
            g.clopper_pearson_upper(*bad)


def test_the_bound_is_monotone_and_covers_the_sample_rate():
    ups = [g.clopper_pearson_upper(k, 80) for k in range(0, 81, 5)]
    assert ups == sorted(ups) and all(u >= k / 80 for u, k in zip(ups, range(0, 81, 5)))


def test_h2a_passes_only_when_the_upper_bound_is_at_most_five_percent():  # S2 acceptance 7
    assert g.H2A_THRESHOLD == 0.05 and g.CONFIDENCE == 0.95
    assert g.untagged_report(59, 0).passed and g.untagged_report(58, 0).passed is False  # rule of three: 59 clean claims
    r = g.untagged_report(100, 3)
    assert (r.n, r.untagged, r.rate) == (100, 3, 0.03) and r.upper_bound == pytest.approx(0.0757, abs=1e-4) and not r.passed
    big = g.untagged_report(2000, 30)  # a sample rate of 1.5% passes once there are enough claims
    assert big.rate == 0.015 and big.passed
    none = g.untagged_report(0, 0)
    assert none.rate is None and none.upper_bound == 1.0 and not none.passed  # nothing graded is not a pass


def test_count_untagged_over_twin_turn_claim_lists():
    turns = [[{"text": "a", "record_ids": ["ab" * 32]}, {"text": "b", "record_ids": []}],
             [], [{"text": "c", "record_ids": ["R9"], "source": "model"}, {"text": "d", "record_ids": [], "source": "extractor"}]]
    assert g.count_untagged(turns) == (4, 2)
    report = g.grade_turns(turns)
    assert report["engineering_metric_self_tagged"]["n"] == 4 and report["engineering_metric_self_tagged"]["untagged"] == 2 and report["h2b"] is None and "human labels" in report["h2b_todo"]


def labelled(n_tagged, n_untagged, flagged=()):
    rows = [{"text": f"claim {i}", "record_ids": ["a" * 64]} for i in range(n_tagged)]
    rows += [{"text": f"loose {i}", "record_ids": []} for i in range(n_untagged)]
    return rows + list(flagged)


def test_grade_labelled_reports_h2a_and_leaves_h2b_as_a_todo_without_labels():  # S2 acceptance 7
    report = g.grade_labelled(labelled(97, 3))
    assert report["engineering_metric_self_tagged"]["n"] == 100 and report["engineering_metric_self_tagged"]["untagged"] == 3 and report["engineering_metric_self_tagged"]["passed"] is False
    assert report["h2b"] is None and "TODO" not in json.dumps(report) and report["h2b_todo"]


def test_h2b_precision_uses_the_flagged_claims_a_human_labelled():
    flagged = [{"record_ids": ["a" * 64], "checker_flagged": True, "human_ungrounded": True}] * 98
    flagged += [{"record_ids": ["a" * 64], "checker_flagged": True, "human_ungrounded": False}] * 2
    flagged += [{"record_ids": ["a" * 64], "checker_flagged": False, "human_ungrounded": True}]  # not flagged: not in precision
    flagged += [{"record_ids": ["a" * 64], "checker_flagged": True}]  # flagged but unlabelled: not graded
    h2b = g.grade_labelled(labelled(0, 0, flagged))["h2b"]
    assert (h2b["n"], h2b["confirmed"], h2b["precision"]) == (100, 98, 0.98)
    assert h2b["lower_bound"] == pytest.approx(g.clopper_pearson_lower(98, 100)) and h2b["threshold"] == 0.9 and h2b["passed"]
    low = g.precision_report(50, 40)
    assert low.lower_bound < 0.9 and not low.passed and not g.precision_report(0, 0).passed


def test_load_labelled_validates_without_echoing_content():
    rows = g.load_labelled(b'{"record_ids": []}\n\n{"record_ids": ["x"], "checker_flagged": true}\n')
    assert len(rows) == 2
    for bad, where in (("not json secret-text", "line 1"), ('{"record_ids": "x"}', "line 1"), ('{"record_ids": [], "human_ungrounded": 1}', "line 1")):
        with pytest.raises(g.LabelledSetError, match=where) as e:
            g.load_labelled(bad.encode())
        assert "secret-text" not in str(e.value)


def test_cli_prints_the_report_and_exits_nonzero_when_h2a_fails(tmp_path, capsys):
    passing, failing = tmp_path / "pass.jsonl", tmp_path / "fail.jsonl"
    passing.write_text("\n".join(json.dumps(r) for r in labelled(60, 0)), encoding="utf-8")
    failing.write_text("\n".join(json.dumps(r) for r in labelled(50, 10)), encoding="utf-8")
    assert g.main(["--jsonl", str(passing)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["engineering_metric_self_tagged"]["passed"] is True and out["engineering_metric_self_tagged"]["upper_bound"] <= 0.05
    assert g.main(["--jsonl", str(failing)]) == 1
    printed = capsys.readouterr().out
    assert json.loads(printed)["engineering_metric_self_tagged"]["untagged"] == 10 and "loose 0" not in printed  # counts only, never claim text
