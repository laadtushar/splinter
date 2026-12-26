"""Scoring the decision arms on the held-out bank (Amendment 1g items 9 and 10). Synthetic data only."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from splinter.eval import decisions as d
from splinter.eval.decisions import Answer, Bank, Item, Reply
from file_modes import owner_only


def test_mcnemar_is_the_exact_binomial_tail():
    assert d.mcnemar_one_sided(10, 2) == pytest.approx(79 / 4096, abs=1e-12)  # C(12,10)+C(12,11)+C(12,12)
    assert d.mcnemar_one_sided(5, 5) == pytest.approx(638 / 1024, abs=1e-12)
    assert d.mcnemar_one_sided(0, 0) == 1.0 and d.mcnemar_one_sided(0, 7) == 1.0
    with pytest.raises(d.DecisionsError):
        d.mcnemar_one_sided(-1, 2)


def test_holm_is_step_down_and_monotone():
    assert d.holm({"a": 0.01, "b": 0.04, "c": 0.03, "x": 1.0}) == pytest.approx(
        {"a": 0.04, "c": 0.09, "b": 0.09, "x": 1.0})


def test_normalised_accuracy_is_the_mean_agreement_over_the_stable_share():
    na = d.normalised_accuracy([(1.0, 1)] * 130 + [(0.0, 1)] * 30 + [(0.5, 0)] * 40, reps=2000)
    assert na["value"] == pytest.approx(150 / 160)
    assert na["lower_95_one_sided"] < na["value"] and na["p_one_sided"] < 0.05


def test_small_helpers():
    assert d.repeats_a_sentence("I would go home now. Then sleep. I would go home now!")
    assert not d.repeats_a_sentence("Go home. Go home.")  # under four words
    assert d.self_agreement(["A", "A", "A"]) == 1.0 and d.self_agreement(["A", "B"]) == 0.0
    assert d.self_agreement([None, None]) == 0.0 and d.self_agreement(["A"]) is None
    cal = d.calibration([1.0, 0.0, 1.0], [1, 0, 1])
    assert cal["brier"] == 0 and cal["ece_10_bins"] == 0 and cal["log_loss"] == pytest.approx(0, abs=1e-9)
    rng = random.Random(1)
    assert d.sign_flip_p([1.0] * 12, rng, reps=2000) < 0.01
    assert d.sign_flip_p([0.0] * 12, rng, reps=200) == 1.0
    lo, hi = d.bootstrap_interval([1.0] * 5, rng, reps=200)
    assert lo == hi == 1.0


def _bank(n: int = 200, unstable: int = 40) -> Bank:
    """n items; the Owner chose A in wave 1 everywhere and B in wave 2 on the first `unstable` items."""
    items = {f"s{k:03d}": Item(f"s{k:03d}", "value_pair", k % 2 == 0, "A" if k % 3 == 0 else "neither") for k in range(n)}
    answers = {i: Answer("A", "B" if k < unstable else "A") for k, i in enumerate(sorted(items))}
    return Bank(items, answers)


def _arm(bank: Bank, right: int, *, offset: int = 0, p: float | None = None) -> dict[str, Reply]:
    """Right ("A") on `right` consecutive stable items starting `offset` items in, wrong ("B") elsewhere."""
    stable = [i for i in sorted(bank.items) if bank.answers[i].stable]
    good = set(stable[offset:offset + right])
    return {i: Reply("A" if i in good else "B", p_a=p) for i in bank.items}


def test_registered_tests_follow_the_amendment():
    bank = _bank()
    # 160 stable items. E0 right on 100, E3 right on 120 (a superset), Clen right on 115, W1 right on 120 as E3.
    bank.replies = {"E0": _arm(bank, 100), "E3": _arm(bank, 120), "Clen": _arm(bank, 115), "W1": _arm(bank, 120)}
    r = d.score(bank, seed=7)
    assert (r["items"], r["stable_items"], r["owner_retest_agreement"]) == (200, 160, 0.8)
    h9 = r["tests"]["H9"]
    assert (h9["better_only"], h9["other_only"]) == (20, 0) and h9["difference"] == pytest.approx(20 / 160)
    assert h9["p_one_sided"] == pytest.approx(0.5 ** 20)
    assert h9["passed"] is True and h9["p_holm"] == pytest.approx(4 * 0.5 ** 20)
    assert r["tests"]["H9a"]["better_only"] == 5 and r["tests"]["H9a"]["passed"] is False  # .03125 × 3 > .05
    assert r["tests"]["H10"]["difference"] == 0 and r["tests"]["H10"]["falsified"] is False
    assert r["tests"]["H10a"]["scored"] is False and r["tests"]["H10a"]["p_holm"] == 1.0
    assert "no H10a probe report" in r["tests"]["H10a"]["reason"]  # H10a is scored from the probes' own report (test_probes.py)
    assert set(r["tests"]["H9"]) >= {"seen", "unseen", "sensitivity_all_items"}
    assert r["tests"]["H9"]["seen"]["n"] + r["tests"]["H9"]["unseen"]["n"] == 160
    assert r["arms"]["E3"]["accuracy_stable"] == pytest.approx(0.75)
    assert r["arms"]["E3"]["accuracy_wave1"] == pytest.approx(120 / 200)
    assert r["arms"]["E3"]["normalised_accuracy"]["value"] == pytest.approx((120 + 20) / 160)  # (stable agreed + 40 changed x 1/2) / stable


def test_h10_is_falsified_when_w1_beats_e3():
    bank = _bank()
    bank.replies = {"E3": _arm(bank, 80), "W1": _arm(bank, 120), "E0": _arm(bank, 80), "Clen": _arm(bank, 80)}
    assert d.score(bank)["tests"]["H10"]["falsified"] is True


def test_a_missing_arm_leaves_its_hypothesis_unscored_at_p_one():
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100), "E3": _arm(bank, 130)}
    t = d.score(bank)["tests"]
    assert t["H9"]["passed"] is True
    assert t["H9a"]["scored"] is False and "Clen" in t["H9a"]["reason"] and t["H10"]["scored"] is False


def test_unstable_items_count_only_in_the_sensitivity_run():
    bank = _bank()
    e0 = _arm(bank, 100)
    e3 = dict(e0)
    for i in sorted(bank.items)[:40]:  # the unstable items: right in wave 1 only, for E3
        e3[i] = Reply("A")
        e0[i] = Reply(None)  # a format break: agrees with neither wave
    bank.replies = {"E0": e0, "E3": e3}
    t = d.score(bank, seed=3)["tests"]["H9"]
    assert t["difference"] == 0 and t["p_one_sided"] == 1.0
    assert t["sensitivity_all_items"]["mean_difference"] == pytest.approx(40 * 0.5 / 200)
    assert t["sensitivity_all_items"]["p_one_sided_sign_flip"] < 0.001


def test_descriptives_steps_probability_and_diagnostics():
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100, p=0.6), "E1": _arm(bank, 105), "E2": _arm(bank, 110), "E3": _arm(bank, 120, p=0.9),
                    "Cø": _arm(bank, 60), "W2": _arm(bank, 118)}
    bank.replies["E3"]["s100"] = Reply(None, text="Option A. I think so. Option A really fits. I think so here too. Option A really fits.")
    bank.replies["E0"]["s150"] = Reply("A", samples=("A", "A", "B"))
    r = d.score(bank, seed=5)
    assert set(r["paired_steps"]) >= {"E1 - E0", "E2 - E1", "E3 - E2", "W2 - E3", "E0 - Cø", "E3 - Cø"}
    lo, hi = r["paired_steps"]["E1 - E0"]["ci95"]
    assert lo <= r["paired_steps"]["E1 - E0"]["difference"] <= hi
    e3 = r["arms"]["E3"]
    assert e3["format_break_share"] == pytest.approx(1 / 200) and e3["repetition_share"] == 1.0
    assert r["arms"]["E0"]["self_agreement"] == {"items": 1, "mean": pytest.approx(1 / 3)}
    assert e3["probability"]["mean_on_owner_option"] == pytest.approx(0.9)  # the Owner always chose A in wave 1
    assert "riskier_share" in e3 and r["owner_riskier_share"] == 1.0  # riskier option is A where defined
    assert r["arms"]["E0"]["accuracy_stable_seen"]["n"] + r["arms"]["E0"]["accuracy_stable_unseen"]["n"] == 160


def test_refusals():
    bank = _bank()
    del bank.answers["s000"]
    with pytest.raises(d.DecisionsError, match="no answer"):
        d.score(bank)
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 1) | {"stranger": Reply("A")}}
    with pytest.raises(d.DecisionsError, match="outside the held-out bank"):
        d.score(bank)


def _files(tmp: Path, bank: Bank) -> dict[str, Path]:
    items = tmp / "items.jsonl"
    items.write_text("".join(json.dumps({"id": i.id, "probe": {"type": i.probe}, "contrast_seen": i.seen,
                                         "riskier_option": i.riskier, "scenario": "synthetic"}) + "\n"
                             for i in bank.items.values()))
    answers = tmp / "answers.jsonl"
    answers.write_text("".join(json.dumps({"id": i, "w1": a.w1, "w2": a.w2}) + "\n" for i, a in bank.answers.items()))
    out = {"items": items, "answers": answers}
    for arm, rs in bank.replies.items():
        p = tmp / f"{arm}.jsonl"
        p.write_text("".join(json.dumps({"id": i, "choice": r.choice}) + "\n" for i, r in rs.items()))
        out[arm] = p
    return out


def test_cli_seals_then_scores_and_the_report_holds_no_item_id(tmp_path):
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100), "E3": _arm(bank, 120)}
    f = _files(tmp_path, bank)
    reps = ["--replies", f"E0={f['E0']}", "--replies", f"E3={f['E3']}"]
    assert d.main(["seal", *reps, "--out", str(tmp_path / "seal.json")]) == 0
    report = tmp_path / "report.json"
    assert d.main(["score", "--seal", str(tmp_path / "seal.json"), "--items", str(f["items"]), "--answers", str(f["answers"]),
                   *reps, "--report-out", str(report)]) == 0
    text = report.read_text()
    assert '"H9"' in text and "s0" not in text and "synthetic" not in text
    assert owner_only(report)
    assert json.loads(text)["tests"]["H9"]["passed"] is True


def test_cli_refuses_a_reply_file_changed_or_added_after_sealing(tmp_path, capsys):
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100), "E3": _arm(bank, 120)}
    f = _files(tmp_path, bank)
    seal = tmp_path / "seal.json"
    assert d.main(["seal", "--replies", f"E0={f['E0']}", "--out", str(seal)]) == 0
    base = ["score", "--seal", str(seal), "--items", str(f["items"]), "--answers", str(f["answers"]),
            "--report-out", str(tmp_path / "r.json")]
    assert d.main([*base, "--replies", f"E0={f['E0']}", "--replies", f"E3={f['E3']}"]) == 2
    assert "not in the seal" in capsys.readouterr().err
    f["E0"].write_text(f["E0"].read_text().replace('"choice": "B"', '"choice": "A"', 1))
    assert d.main([*base, "--replies", f"E0={f['E0']}"]) == 2
    assert "changed after sealing" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


def test_cli_never_replaces_a_seal_but_may_replace_a_report(tmp_path, capsys):
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100), "E3": _arm(bank, 120)}
    f = _files(tmp_path, bank)
    seal, report = tmp_path / "seal.json", tmp_path / "report.json"
    assert d.main(["seal", "--replies", f"E0={f['E0']}", "--out", str(seal)]) == 0
    first = seal.read_bytes()
    assert d.main(["seal", "--replies", f"E0={f['E0']}", "--replies", f"E3={f['E3']}", "--out", str(seal)]) == 2
    assert "seal.json already exists; outputs are never overwritten" in capsys.readouterr().err
    assert seal.read_bytes() == first
    score = ["score", "--seal", str(seal), "--items", str(f["items"]), "--answers", str(f["answers"]), "--replies", f"E0={f['E0']}",
             "--report-out", str(report)]
    assert d.main(score) == 0 and d.main(score) == 0


def test_cli_refuses_a_report_inside_the_public_repo(tmp_path, capsys):
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100)}
    f = _files(tmp_path, bank)
    inside = Path(d.__file__).resolve().parent / "seal-should-not-exist.json"
    assert d.main(["seal", "--replies", f"E0={f['E0']}", "--out", str(inside)]) == 2
    assert not inside.exists() and "public repo" in capsys.readouterr().err


def test_malformed_reply_files_are_refused_at_seal_time(tmp_path, capsys):
    bad = tmp_path / "E0.jsonl"
    bad.write_text(json.dumps({"id": "s000", "choice": "C"}) + "\n")
    assert d.main(["seal", "--replies", f"E0={bad}", "--out", str(tmp_path / "seal.json")]) == 2
    assert "must be" in capsys.readouterr().err
    assert math.isnan(d.normalised_accuracy([(0.5, 0)] * 10)["value"])
