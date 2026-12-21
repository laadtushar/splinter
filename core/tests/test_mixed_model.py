"""The estimation-only mixed-effects model: the exported data, and (where R with lme4 is installed; skipped elsewhere, CI included) the fit
recovering known parameters from simulated data. Synthetic data only."""

from __future__ import annotations

import csv
import io
import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from splinter.eval import mixed_model as mm
from splinter.eval import rating_score as rs
from splinter.eval import rating_trials as rt
from test_rating_trials import ACC, build, make_world, roster, simulate

SCRIPT = Path(mm.__file__).with_name("mixed_model.R")
HAS_R = bool(shutil.which("Rscript")) and subprocess.run(["Rscript", "-e", "library(lme4); library(jsonlite)"], capture_output=True).returncode == 0
needs_r = pytest.mark.skipif(not HAS_R, reason="needs R with lme4 and jsonlite")


def test_export_is_the_grantee_style_trials_of_the_model_arms(tmp_path, capsys):
    arms, texts, thread_of, answers, _, _ = make_world({"th0": 250, "th1": 250})
    key, files, _ = build(arms, texts, thread_of, answers, roster(2, 1), seed=20261221)
    ratings = simulate(key, ACC, seed=1)
    args = ["export", "--key", str(tmp_path / "k"), "--ratings", str(tmp_path / "r"), "--out", str(tmp_path / "out" / "model.csv")]
    (tmp_path / "k").write_bytes(key)
    (tmp_path / "r").write_bytes(ratings)
    for rid, data in files.items():
        (tmp_path / rid).write_bytes(data)
        args += ["--trials", str(tmp_path / rid)]
    assert mm.main(args) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed)["rows"] == 2 * 190 and "g0" not in printed
    table = list(csv.DictReader(io.StringIO((tmp_path / "out" / "model.csv").read_text())))
    assert {r["arm"] for r in table} == set(mm.ARMS) and {r["rater"] for r in table} == {"g0", "g1"}
    joined = [t for t in rs.join(list(files.values()), key, ratings)["trials"] if t["group"] == "grantee" and t["task"] == "style" and t["arm"] != "A0o"]
    assert [(int(r["correct"]), r["arm"], r["position"], r["rater"], r["item"]) for r in table] == [
        (int(t["correct"]), t["arm"], t["real_side"], t["rater"], t["item"]) for t in joined]
    assert mm.main(args) == 2  # never overwrites


def simulated(*, raters: int, per_cell: int, beta: dict, sd: dict, item_sd: float = 0.0, repeats: int = 1, seed: int = 1) -> list[dict]:
    """Trials from the model itself: logit p = intercept + arm + right + the rater's intercept and slopes + the rater:item intercept."""
    rng, out = random.Random(seed), []
    for r in range(raters):
        u = {k: rng.gauss(0, v) for k, v in sd.items()}
        for arm in ("A3", "A0"):
            for i in range(per_cell):
                v = rng.gauss(0, item_sd)
                for _ in range(repeats):
                    right = i % 2
                    eta = sum((beta[k] + u.get(k, 0.0)) * x for k, x in (("intercept", 1), ("A0", arm == "A0"), ("right", right))) + v
                    out.append({"correct": int(rng.random() < 1 / (1 + math.exp(-eta))), "arm": arm, "position": "right" if right else "left",
                                "rater": f"g{r}", "item": f"{arm}-{i}"})
    return out


def fit(table: list[dict], tmp_path: Path) -> dict:
    data, report = tmp_path / "model.csv", tmp_path / "report.json"
    data.write_bytes(mm.to_csv(table))
    run = subprocess.run(["Rscript", str(SCRIPT), str(data), str(report)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert subprocess.run(["Rscript", str(SCRIPT), str(data), str(report)], capture_output=True).returncode != 0  # never overwrites
    return json.loads(report.read_text())


def estimates(report: dict) -> dict:
    return {k: v["estimate"] for k, v in report["coefficients"].items()}


BETA = {"intercept": 0.4, "A0": 0.7, "right": -0.3}


@needs_r
def test_the_fit_recovers_the_fixed_effects_and_the_rater_sd(tmp_path):
    rep = fit(simulated(raters=80, per_cell=100, beta=BETA, sd={"intercept": 0.6}), tmp_path)
    assert estimates(rep) == pytest.approx({"(Intercept)": 0.4, "armA0": 0.7, "real_right": -0.3}, abs=0.15)
    assert rep["random_sd"]["rater"]["(Intercept)"] == pytest.approx(0.6, abs=0.15)
    assert rep["item_intercept"].startswith("not identified") and rep["H1_wald"]["rejects_at_0.05"] is True
    assert rep["trials"] == 16000 and rep["raters"] == 80 and "Laplace" in rep["method"]


@needs_r
def test_random_slopes_are_fitted_and_recovered_before_any_simplification_drops_them(tmp_path):
    rep = fit(simulated(raters=120, per_cell=100, beta=BETA, sd={"intercept": 0.6, "A0": 0.7, "right": 0.5}), tmp_path)
    assert rep["step"] in ("maximal", "uncorrelated") and rep["tried"][0]["step"] == "maximal"
    sds = {k: v for group in rep["random_sd"].values() for k, v in group.items()}
    assert sds == pytest.approx({"(Intercept)": 0.6, "armA0": 0.7, "real_right": 0.5}, abs=0.17)
    assert estimates(rep)["armA0"] == pytest.approx(0.7, abs=0.2)


@needs_r
def test_the_order_of_simplification_and_its_last_step(tmp_path):
    """No rater variance at all: every step is singular, so the ladder is walked in order and the random intercept is never dropped."""
    rep = fit(simulated(raters=9, per_cell=50, beta=BETA, sd={}, seed=5), tmp_path)
    assert [t["step"] for t in rep["tried"]] == ["maximal", "uncorrelated", "intercepts"][: len(rep["tried"])]
    assert rep["step"] == "intercepts" and "(1 | rater)" in rep["tried"][-1]["formula"]
    assert estimates(rep)["armA0"] == pytest.approx(0.7, abs=0.35)


@needs_r
def test_the_item_intercept_is_fitted_when_a_rater_rates_an_item_twice(tmp_path):
    rep = fit(simulated(raters=60, per_cell=50, repeats=4, item_sd=0.8, beta=BETA, sd={"intercept": 0.6}), tmp_path)
    assert rep["item_intercept"] == "fitted"
    assert rep["random_sd"]["rater:item"]["(Intercept)"] == pytest.approx(0.8, abs=0.15)
    assert estimates(rep)["armA0"] == pytest.approx(0.7, abs=0.15)
