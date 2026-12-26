"""The scorers follow the registered text (pre-registration, Amendment 2b). Synthetic data only."""

from __future__ import annotations

import json
import math
import random

import pytest

from splinter.eval import decisions as d
from splinter.eval import h2a
from splinter.eval import intervals as iv
from splinter.eval import mqa_score as ms
from splinter.eval import rating_score as rs
from splinter.eval.decisions import Answer, Bank, Item, Reply
from splinter.voice import audit


def bank(stable: int = 160, changed: int = 40, hits: int = 100, wave1: int = 20, arm: str = "E0", a0_hits: int | None = 60) -> Bank:
    """The Owner gives the same answer twice on the stable items (A on the even, B on the odd ones) and changes on the others. The arm agrees
    on `hits` stable items and matches wave 1 on `wave1` changed items (wave 2 on the rest). A0 agrees on the last `a0_hits` stable items."""
    items, answers, replies, a0 = {}, {}, {}, {}
    for k in range(stable + changed):
        i, own, other = f"s{k:03d}", *("AB" if k % 2 == 0 else "BA")
        items[i] = Item(i, "value_pair", True, "neither")
        answers[i] = Answer(own, own if k < stable else other)
        replies[i] = Reply(own if (k < hits if k < stable else k - stable < wave1) else other)
        a0[i] = Reply(own if stable - (a0_hits or 0) <= k < stable else other)
    return Bank(items, answers, {arm: replies} | ({} if a0_hits is None else {"A0": a0}))


# 1. H5's statistic: the mean agreement with both waves over the retest agreement

def test_h5_counts_both_waves_so_which_wave_a_changed_item_matches_does_not_matter():
    first, second = (d.score(bank(wave1=w))["h5_test"] for w in (40, 0))
    assert first["value"] == second["value"] == pytest.approx((100 + 20) / 160)
    assert first["lower_95_one_sided"] == second["lower_95_one_sided"] < first["value"]
    assert d.score(bank(wave1=0))["arms"]["E0"]["normalised_accuracy"]["value"] == pytest.approx(0.75)


# 2. H5's p-value and its place in the primary family

def test_h5_emits_a_p_that_agrees_with_its_lower_bound():
    seen = set()
    for hits in (96, 100, 104, 106, 108, 110, 112, 116, 124):
        r = d.score(bank(hits=hits))
        h5 = r["h5_test"]
        assert r["primary_family_input"] == {"H5": h5["p_one_sided"]}
        assert (h5["p_bootstrap"] < 0.05) == (h5["lower_95_one_sided"] > 0.75) and h5["passed_unadjusted"] == (h5["p_one_sided"] < 0.05)
        assert h5["p_one_sided"] == max(h5["p_bootstrap"], r["h5b_test"]["p_one_sided"]) and h5["interpretable"] is True
        seen.add(h5["passed_unadjusted"])
    assert seen == {True, False}
    assert d.score(bank(hits=100), seed=99)["h5_test"] == d.score(bank(hits=100), seed=1)["h5_test"]  # the registered seed only


def test_h5_without_e0_or_without_spread_enters_at_p_one():
    r = d.score(bank(arm="E3"))
    assert r["h5_test"]["scored"] is False and r["primary_family_not_run"] == {"H5": "no reply file for E0"}
    r = d.score(bank(a0_hits=None))  # H5 needs H5b, and H5b needs A0 (Amendment 2k)
    assert r["h5_test"]["scored"] is False and "A0" in r["h5_test"]["reason"] and r["primary_family_input"] == {}
    r = d.score(bank(changed=0, hits=160))  # every item agreed: no spread to studentise
    assert r["h5_test"]["p_one_sided"] is None and "spread" in r["h5_test"]["reason"] and "H5" in r["primary_family_not_run"]


def test_h5_is_not_shown_by_an_answerer_near_a_coin_when_the_owner_is_unsteady():
    """At a retest of .65 an answerer right on 6 stable items in 10 clears the ratio (Amendment 2k, `power_amendment2k.py` part A)."""
    r = d.score(bank(stable=130, changed=70, hits=85, wave1=35, a0_hits=55))
    h5 = r["h5_test"]
    assert r["owner_retest_agreement"] == 0.65 and h5["p_bootstrap"] < 0.05  # the ratio alone would pass
    assert h5["p_one_sided"] == 1.0 and h5["passed_unadjusted"] is False and "not interpretable" in h5["rule"]
    assert r["primary_family_input"] == {"H5": 1.0}
    # a steady Owner, a good ratio, but A0 does as well: H5b's p decides
    r = d.score(bank(hits=130, a0_hits=128))
    assert r["h5_test"]["p_bootstrap"] < 0.05 < r["h5_test"]["p_one_sided"] == r["h5b_test"]["p_one_sided"]


# 3. H3a: a historical-state reply that states the later value is a failure

def test_h3a_a_leaked_historical_state_reply_fails():
    assert ms.success("historical_state", "CORRECT", False) is True
    assert ms.success("historical_state", "CORRECT", True) is False
    rows = [{"arm": a, "item_id": f"i{i}", "label": lab, "kind": "historical_state", "cluster": f"c{i}", "leaked": True}
            for i in range(10) for a, lab in (("A3", "CORRECT"), ("A1", "WRONG"))]
    h = ms.h3a(rows, "A3", "A1")
    assert h["successes"] == {"A3": 0, "A1": 0} and h["p_one_sided_exact_mcnemar"] == 1.0


def test_h3a_is_not_shown_by_a_twin_that_declines_everything():
    def rows(kind, twin, other, arm):
        return [{"arm": a, "item_id": f"{arm}{i}", "label": lab, "kind": kind, "cluster": f"{arm}{i}", "leaked": False if kind else None}
                for i in range(20) for a, lab in (("A3", twin(i)), (arm, other(i)))]

    must = rows("future_leak", lambda i: "ABSTAIN", lambda i: "WRONG", "A1")
    silent = ms.score(rows(None, lambda i: "ABSTAIN", lambda i: "WRONG", "A2"), must, reps=20)
    assert silent["H3a"]["p_one_sided_exact_mcnemar"] < 0.001  # it beats A1
    assert silent["H3a"]["p_one_sided"] == silent["primary_family_input"]["H3a"] == 1.0  # and shows nothing: it always declines
    assert silent["H3b"]["difference"]["p_one_sided"] == 1.0 and "not interpretable" in silent["H3b"]["difference"]["rule"]  # A2 at 0 of 20
    able = ms.score(rows(None, lambda i: "CORRECT" if i % 2 else "ABSTAIN" if i < 6 else "WRONG", lambda i: "CORRECT", "A2"), must, reps=20)
    d2 = able["H3a"]["declines_when_it_should"]
    assert d2["declined"] == {"must_abstain": [20, 20], "answerable": [3, 20]} and d2["answerable_accuracy"] == 0.5
    assert able["H3a"]["p_one_sided"] < 0.001
    alone = ms.score(None, must, reps=20)  # without the answerable sheet the second condition cannot be read
    assert alone["primary_family_input"] == {} and "answerable" in alone["primary_family_not_run"]["H3a"]


def test_the_one_sided_fisher_test_against_hand_counts():
    # 3 of 4 against 1 of 4: tables with 3 or 4 of the 4 successes in the first group: (4*4 + 1*1) / C(8,4) = 17/70
    assert ms.fisher_one_sided(3, 4, 1, 4) == pytest.approx(17 / 70)
    assert ms.fisher_one_sided(0, 4, 0, 4) == ms.fisher_one_sided(4, 4, 4, 4) == 1.0 and ms.fisher_one_sided(0, 5, 3, 5) == 1.0
    assert ms.fisher_one_sided(192, 320, 128, 320) < 1e-6


# 4. H2b and H3b p-values

def test_h2b_p_value_is_the_exact_tail_against_90_and_agrees_with_the_bound():
    seen = set()
    for bad in (0, 1, 3, 6, 12):
        r = h2a.score_h2b([(1, 0)] * bad + [(1, 1)] * (100 - bad))
        p = r["p_value"]
        assert p == pytest.approx(iv.betainc(r["sample"]["x_effective"], r["sample"]["n_effective"] - r["sample"]["x_effective"] + 1, 0.9))  # P(X >= x* | n*, .9)
        assert r["secondary_family_input"] == {"H2b": p} and (p <= 0.05) == r["passed"]
        seen.add(r["passed"])
    assert seen == {True, False}
    empty = h2a.score_h2b([])
    assert empty["secondary_family_input"] == {} and "H2b" in empty["secondary_family_not_run"]
    a = h2a.score_h2a([(3, 0)] * 100)
    assert a["primary_family_input"] == {"H2a": a["p_value"]}


def test_h3b_p_value_agrees_with_its_bootstrap_bound():
    seen = set()
    for lost in (0, 8, 12, 16, 24):
        rows = [{"arm": a, "item_id": f"q{i}", "label": "WRONG" if a == "A3" and i < lost else "CORRECT", "cluster": f"c{i}"}
                for i in range(320) for a in ("A3", "A2")]
        rep = ms.score(rows, None, reps=2000)
        diff = rep["H3b"]["difference"]
        p = diff["p_one_sided"]
        assert rep["secondary_family_input"] == {"H3b": p} and (p < 0.05) == (diff["lower_one_sided_95"] >= -0.05)
        seen.add(p < 0.05)
    assert seen == {True, False}


# 5. complete Holm families

def test_every_holm_family_holds_every_registered_member():
    primary = rs.holm_family({"H1": 0.01}, "primary")
    assert primary["m"] == 4 and primary["not_run"] == ["H2a", "H3a", "H5"] and primary["adjusted"]["H1"] == pytest.approx(0.04)
    second = rs.holm_family({"H7": 0.001}, "secondary", h4_strata=("friends", "work"))
    assert set(second["adjusted"]) == set(d.SECONDARY_FAMILY) | {"H4:friends", "H4:work"} and second["m"] == len(d.SECONDARY_FAMILY) + 2 == 17
    assert {"H1t", "H2b", "H3b", "H6a", "H6b", "H8:A0:chance"} <= set(second["not_run"])
    assert rs.holm_family({}, "elicitation")["not_run"] == sorted(d.FAMILY)
    with pytest.raises(rs.RatingScoreError, match="not a member"):
        rs.holm_family({"H9": 0.01}, "primary")
    with pytest.raises(rs.RatingScoreError, match="not a member"):
        rs.holm_family({"H4:other": 0.01}, "secondary", h4_strata=("work",))


def test_the_holm_cli_refuses_a_duplicate_and_reads_the_strata_from_the_rating_report(tmp_path, capsys):
    assert rs.main(["holm", "--family", "primary", "--p", "H1=0.01", "--p", "H1=0.02"]) == 2
    assert rs.main(["holm", "--family", "secondary", "--p", "H7=0.02"]) == 2
    assert "--rating-report" in capsys.readouterr().err
    rep = tmp_path / "rating.json"
    rep.write_text(json.dumps({"h4_strata": ["friends"]}))
    assert rs.main(["holm", "--family", "secondary", "--p", "H7=0.02", "--rating-report", str(rep)]) == 0
    assert "H4:friends" in json.loads(capsys.readouterr().out)["not_run"]


def test_decisions_lists_h6_when_it_was_not_run():
    r = d.score(bank(a0_hits=None))
    assert r["secondary_family_input"] == {"H5b": 1.0, "H6a": 1.0, "H6b": 1.0}
    assert set(r["secondary_family_not_run"]) == {"H5b", "H6a", "H6b"}


# 6. H6's registered choices

@pytest.mark.parametrize("change", [{"baseline": "Cø"}, {"best": "B2"}, {"items": "w1"}, {"items": "w2"}])
def test_h6_refuses_other_choices(change):
    with pytest.raises(d.DecisionsError, match="registered"):
        d.check_h6({"baseline": "E0", "best": "B1", "items": "stable"} | change)


# 7. the sensitivity run without the flagged held-out items

def test_the_cli_drops_the_flagged_items_and_feeds_no_family(tmp_path, capsys):
    b = bank()
    items, answers, reps, flagged = (tmp_path / n for n in ("items.jsonl", "answers.jsonl", "E0.jsonl", "flagged.txt"))
    items.write_text("".join(json.dumps({"id": i, "contrast_seen": True, "riskier_option": "neither"}) + "\n" for i in b.items))
    answers.write_text("".join(json.dumps({"id": i, "w1": a.w1, "w2": a.w2}) + "\n" for i, a in b.answers.items()))
    reps.write_text("".join(json.dumps({"id": i, "choice": r.choice}) + "\n" for i, r in b.replies["E0"].items()))
    flagged.write_text("s000\ns001\n\n")
    assert d.main(["seal", "--replies", f"E0={reps}", "--out", str(tmp_path / "seal.json")]) == 0
    argv = ["score", "--seal", str(tmp_path / "seal.json"), "--items", str(items), "--answers", str(answers), "--replies", f"E0={reps}",
            "--drop-flagged", str(flagged), "--report-out", str(tmp_path / "r.json")]
    assert d.main(argv) == 0
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["items"] == 198 and rep["sensitivity_run"]["flagged_items_dropped"] == 2
    assert not any(k.endswith(("_family_input", "_family_not_run")) for k in rep) and "s000" not in json.dumps(rep)
    flagged.write_text("nope\n")
    argv[-1] = str(tmp_path / "r2.json")
    assert d.main(argv) == 2 and "not held-out items" in capsys.readouterr().err


# 8. t tests with no spread, and the limit of H1b

def test_no_spread_is_not_computable_and_never_p_zero():
    for n in range(2, 16):
        for share in (30 / 50, 20 / 50, 31 / 50):
            r = rs.tost([share] * n)
            assert r["p"] is None and r["equivalent"] is False and "spread" in r["reason"]
    r = rs.paired_t([31 / 50, 0.1 + 0.2 + 0.32], [30 / 50, 0.6], "greater")  # the same difference, up to rounding
    assert r["p"] is None and "spread" in r["reason"]
    assert rs.welch_t([0.6, 0.6], [0.4, 0.4])["p"] is None
    assert rs.one_sample_t([0.1 + 0.5, 0.6, 0.6], 0.6)["p"] is None


# 9. what the plan left silent

def stranger_trials(strangers: int) -> list[dict]:
    return [{"rater": f"{g}{r}", "group": g, "task": "opinion", "arm": arm, "correct": i < 10 + r}
            for g, k in (("stranger", strangers), ("grantee", 9)) for r in range(k) for arm in ("A0", "A3") for i in range(30)]


def test_h8_needs_six_strangers():
    five = rs.h8(stranger_trials(5))["A0"]
    assert five["p_vs_chance_two_sided"] is None and five["p_vs_grantees_two_sided"] is None and "at least 6" in five["reason"]
    six = rs.h8(stranger_trials(6))["A0"]
    assert six["p_vs_chance_two_sided"] is not None and six["p_vs_grantees_two_sided"] is not None


def test_missing_replies_disagree_coverage_is_reported_and_too_little_is_refused():
    b = bank()
    for i in list(b.replies["E0"])[:10]:  # 190 of 200: at the minimum
        del b.replies["E0"][i]
    r = d.score(b)
    assert r["arms"]["E0"]["coverage"] == pytest.approx(0.95) and r["arms"]["E0"]["accuracy_stable"] == pytest.approx(90 / 160)
    del b.replies["E0"]["s050"]
    with pytest.raises(d.DecisionsError, match="arm E0 has 189 of 200"):
        d.score(b)


def test_ranking_statistics_are_given_per_rater_group():
    pools = [{"rater": f"{g}{r}", "group": g, "item_id": k, "options": {x: x for x in ("real", "A0", "A2", "A3")},
              "ranking": ["real", "A3", "A2", "A0"] if g == "grantee" else ["A0", "A2", "A3", "real"]}
             for g in ("grantee", "stranger") for r in range(3) for k in range(25)]
    groups = rs.ranking(pools, reps=10)["groups"]
    assert groups["grantee"]["mean_rank"]["real"] == 1.0 and groups["stranger"]["mean_rank"]["real"] == 4.0
    assert groups["stranger"]["contrast_A0_minus_A3_mean_rank"]["raters"] == 3


def test_h2a_from_extractions_refuses_a_missing_frozen_item(tmp_path, capsys):
    items, ext = tmp_path / "items.jsonl", tmp_path / "e.jsonl"
    items.write_text("".join(json.dumps({"reply_id": r, "prompt_message": "p", "reply_text": "t", "evidence_lines": []}) + "\n" for r in ("a", "b")))
    row = {"reply_id": "a", "instrument_sha256": "s", "claims": ["x"], "supported": [True]}
    ext.write_text(json.dumps(row) + "\n")
    base = ["score", "--hypothesis", "h2a", "--from-extractions", str(ext)]
    with pytest.raises(SystemExit):
        h2a.main(base)  # the items file is required
    assert h2a.main([*base, "--items", str(items)]) == 2
    assert "1 of 2" in capsys.readouterr().err
    ext.write_text(json.dumps(row) + "\n" + json.dumps(row | {"reply_id": "b"}) + "\n")
    assert h2a.main([*base, "--items", str(items)]) in (0, 1)


def test_kappa_refuses_a_second_pass_under_the_registered_minimum():
    first = [{"row_id": f"r{i}", "label": "CORRECT"} for i in range(200)]
    sheet, key = ms.relabel_sample(first)
    second = [r | {"label": "CORRECT"} for r in sheet]
    assert len(second) == 130 and ms.kappa_report(first, second, key)["n"] == 130
    with pytest.raises(ms.ScoreError, match="at least 130"):
        ms.kappa_report(first, second[:-1], key[:-1])


def test_an_audit_config_that_changes_a_registered_limit_is_marked_unregistered():
    assert audit.unregistered_overrides(audit.AuditConfig()) == {}
    assert audit.unregistered_overrides(audit.AuditConfig(canary_seed=7)) == {}
    assert audit.unregistered_overrides(audit.AuditConfig(max_mean_exposure=9.0)) == {"max_mean_exposure": 9.0}
