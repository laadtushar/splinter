"""Amendment 2k item 4: the Owner's check of H2a's judge on the replies it scores. Invented data only."""

from __future__ import annotations

import hashlib
import json
import random

import pytest
import test_s9_grader as tg
from file_modes import owner_only
from test_h2a_runner import item, read_jsonl, write_jsonl

from splinter.eval import h2a
from splinter.eval import h2a_check as hc
from splinter.eval import intervals as iv
from splinter.eval import s9_grader as g


def extraction(rid, supported):
    return {"reply_id": rid, "instrument_sha256": "s", "model": "m", "claims": [f"claim {rid}.{i}" for i in range(len(supported))],
            "supported": supported, "usage": {}}


def study(tmp_path, rows, *, seed=5):
    """The extractions and items files of `rows`, and `check-sheet`'s two files made from them."""
    ext, items = tmp_path / "e.jsonl", tmp_path / "items.jsonl"
    write_jsonl(ext, rows)
    write_jsonl(items, [item(r["reply_id"], text=f"reply {r['reply_id']}", evidence=(f"evidence {r['reply_id']}",)) for r in rows])
    sheet, key = tmp_path / "sheet.jsonl", tmp_path / "key.jsonl"
    argv = ["check-sheet", "--extractions", str(ext), "--items", str(items), "--seed", str(seed), "--sheet-out", str(sheet), "--key-out", str(key)]
    return ext, items, sheet, key, argv


def fill(sheet, key, path, mark=lambda judge, k: judge):
    """The Owner's sheet filled: `mark(the judge's verdict, the key row)` per row (default: agrees with the judge)."""
    by_id = {k["row_id"]: k for k in read_jsonl(key)}
    write_jsonl(path, [r | {"verdict": mark(by_id[r["row_id"]]["judge"], by_id[r["row_id"]])} for r in read_jsonl(sheet)])
    return path


def score(ext, items, *check, holm=None):
    argv = ["score", "--hypothesis", "h2a", "--from-extractions", str(ext), "--items", str(items)]
    if check:
        argv += ["--check-sheet", str(check[0]), "--check-key", str(check[1])]
    return h2a.main(argv + ([] if holm is None else ["--holm-alpha", str(holm)]))


ROWS = [extraction(f"r{n:03d}", [True, True, n % 4 != 0]) for n in range(120)]  # 360 claims: 330 supported, 30 not


# --- the sheet -----------------------------------------------------------------------------------------------------

def test_the_sheet_holds_no_hint_of_the_judges_verdict(tmp_path, capsys):
    ext, _, sheet, key, argv = study(tmp_path, ROWS)
    assert h2a.main(argv) == 0
    printed = capsys.readouterr().out
    got, keys = read_jsonl(sheet), read_jsonl(key)
    assert all(set(r) == {"row_id", "prompt_message", "reply_text", "evidence_lines", "claim", "verdict"} and r["verdict"] == "" for r in got)
    assert [r["row_id"] for r in got] == [f"c{n:03d}" for n in range(1, 231)]  # numbered after the shuffle
    judge = [k["judge"] for k in keys]
    assert judge != sorted(judge) and judge != sorted(judge, reverse=True)
    assert "unsupported" in judge[:100] and "supported" in judge[-30:]  # not the flagged claims first or last
    assert [(k["reply_id"], k["claim"]) for k in keys] != sorted((k["reply_id"], k["claim"]) for k in keys)
    assert "judge" not in sheet.read_text() and "supported" not in sheet.read_text()
    by_key = {k["row_id"]: k for k in keys}
    assert all(r["claim"] == f"claim {by_key[r['row_id']]['reply_id']}.{by_key[r['row_id']]['claim']}" for r in got)
    assert owner_only(sheet) and owner_only(key)
    out = json.loads(printed)
    assert "claim r" not in printed and "reply r" not in printed
    assert out["extractions_sha256"] == hashlib.sha256(ext.read_bytes()).hexdigest() == keys[0]["extractions_sha256"]
    assert out["sheet_sha256"] == hashlib.sha256(sheet.read_bytes()).hexdigest() and out["key_sha256"] == hashlib.sha256(key.read_bytes()).hexdigest()


def test_the_draws_counts_the_shortfall_and_the_seed(tmp_path, capsys):
    ext, items, sheet, key, argv = study(tmp_path, ROWS)
    assert h2a.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["claims_judged_supported"], out["claims_audited"], out["shortfall"]) == (330, 200, 0)
    assert (out["claims_judged_unsupported"], out["flagged_checked"], out["rows"]) == (30, 30, 230)
    first = sheet.read_bytes()
    assert h2a.main(argv) == 2 and "must be new and different" in capsys.readouterr().err
    sheet.unlink()
    assert h2a.main(argv) == 2 and not sheet.exists()  # the key is there: neither is written
    key.unlink()
    assert h2a.main(argv) == 0 and sheet.read_bytes() == first  # the same seed, the same draw
    assert hc.pick(ROWS, 5) != hc.pick(ROWS, 6)

    few = hc.pick([extraction("a", [True] * 3 + [False] * 130)], 1)  # fewer than 200 supported: all; over 100 flagged: 100
    assert len(few) == 103 and sum(i < 3 for _, i in few) == 3
    one = tmp_path / "few"
    one.mkdir()
    capsys.readouterr()
    assert h2a.main(study(one, [extraction("a", [True] * 3 + [False] * 130)])[4]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["claims_audited"], out["shortfall"], out["flagged_checked"]) == (3, 197, 100)


def test_check_sheet_from_the_a3_results_takes_the_replies_the_grader_graded(tmp_path, capsys):
    res = tg.write(tmp_path / "res.jsonl", [tg.result(i, step_down=i == "i3") | {"arm": "A3"} for i in ("i1", "i2", "i3")])
    ext = tmp_path / "e.jsonl"
    client = tg.FakeClient
    assert g.main(["h2a", "--results", str(res), "--extractions-out", str(ext), "--include-step-down"], client_factory=client) == 1
    argv = ["check-sheet", "--extractions", str(ext), "--results", str(res), "--seed", "1", "--sheet-out", str(tmp_path / "s"), "--key-out", str(tmp_path / "k")]
    capsys.readouterr()
    assert h2a.main(argv) == 0 and json.loads(capsys.readouterr().out)["rows"] == 4  # i3 was stepped down: left out
    assert {k["reply_id"] for k in read_jsonl(tmp_path / "k")} == {"i1", "i2"}
    check = [fill(tmp_path / "s", tmp_path / "k", tmp_path / "filled"), tmp_path / "k"]
    (tmp_path / "e2.jsonl").write_bytes(ext.read_bytes())
    report = tmp_path / "h2a.json"
    base = ["h2a", "--results", str(res), "--extractions-out", str(ext), "--report-out", str(report)]
    assert g.main([*base, "--check-sheet", str(check[0])], client_factory=client) == 2  # one flag without the other
    # the check was drawn from this extractions file, so the grader that resumes it can use it; a changed file refuses it
    assert g.main([*base, "--check-sheet", str(check[0]), "--check-key", str(check[1]), "--include-step-down"], client_factory=client) == 2
    assert "check key does not hold the whole draw" in capsys.readouterr().err  # other replies than the draw's
    assert g.main([*base, "--check-sheet", str(check[0]), "--check-key", str(check[1])], client_factory=client) == 1
    got = json.loads(report.read_text())["h2a"]
    assert got["primary_family_input"] == {"H2a": got["p_value"]} and got["judge_check"]["claims_audited"] == 2
    write_jsonl(ext, read_jsonl(ext) + [read_jsonl(ext)[0] | {"reply_id": "other"}])  # one byte more is another file
    capsys.readouterr()
    assert g.main([*base[:-1], str(tmp_path / "no.json"), "--check-sheet", str(check[0]), "--check-key", str(check[1])], client_factory=client) == 2
    assert "another extractions file" in capsys.readouterr().err
    assert h2a.main(["check-sheet", "--extractions", str(ext), "--results", str(tg.write(tmp_path / "o.jsonl", [tg.result("i1") | {"arm": "A3o"}])),
                     "--seed", "1", "--sheet-out", str(tmp_path / "s2"), "--key-out", str(tmp_path / "k2")]) == 2


# --- refusals ------------------------------------------------------------------------------------------------------

def test_a_blank_or_other_verdict_another_extractions_file_and_a_changed_file_are_refused(tmp_path, capsys):
    ext, items, sheet, key, argv = study(tmp_path, ROWS)
    assert h2a.main(argv) == 0
    filled = fill(sheet, key, tmp_path / "filled.jsonl")
    good, keys = read_jsonl(filled), read_jsonl(key)
    bad_sheet, bad_key = tmp_path / "bad_sheet.jsonl", tmp_path / "bad_key.jsonl"

    def refused(sheet_rows, why, key_rows=keys):
        write_jsonl(bad_sheet, sheet_rows)
        write_jsonl(bad_key, key_rows)
        capsys.readouterr()
        assert score(ext, items, bad_sheet, bad_key) == 2
        got = capsys.readouterr()
        assert why in got.err and "claim r" not in got.err and got.out == ""

    refused(read_jsonl(sheet), "verdict must be one of")  # nothing filled
    for value in ("", None, "Supported", "unclear", True):
        refused([*good[:3], good[3] | {"verdict": value}, *good[4:]], "check sheet line 4: verdict")
    refused(good[1:], "lacks 1 of")
    refused(good + good[:1], "not a row of the key")
    refused([good[0] | {"claim": "another claim"}, *good[1:]], "its claim was changed")
    refused(good, "does not hold the whole draw", keys[1:])
    refused(good, "not a row of these extractions", [keys[0] | {"judge": "unsupported" if keys[0]["judge"] == "supported" else "supported"}, *keys[1:]])
    other = tmp_path / "other"
    other.mkdir()
    ext2, items2, *_ = study(other, [extraction("r000", [True, True, False])] + ROWS[1:-1])
    capsys.readouterr()
    assert score(ext2, items2, filled, key) == 2 and "another extractions file" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        h2a.main(["score", "--hypothesis", "h2a", "--from-extractions", str(ext), "--items", str(items), "--check-sheet", str(filled)])
    with pytest.raises(SystemExit):
        h2a.main(["score", "--hypothesis", "h2a", "--jsonl", str(ext), "--check-sheet", str(filled), "--check-key", str(key)])
    assert score(ext, items, tmp_path / "absent", key) == 2


# --- the estimate --------------------------------------------------------------------------------------------------

def test_the_estimate_against_a_hand_computed_example():
    rows = [extraction("a", [True, True, False]), extraction("b", [True, True]), extraction("c", [True] * 5), extraction("d", [])]
    # N = 9 judged supported, n = 3 checked, so one checked claim stands for 3
    got = hc.estimate(rows, {("a", 0): "unsupported", ("b", 0): "not a claim", ("c", 0): "supported", ("a", 2): "not a claim"})
    assert got.clusters == [(3, 4), (-1, 0), (5, 0)]  # the judge's own unsupported claim stands, whatever the Owner marked
    s = iv.effective_sample(got.clusters, weighted=True)
    # p = 4/7; residuals y - p m = 16/7, 4/7, -20/7; variance = 3/2 * 672/49 / 49 = 1008/2401; n_eff = p(1-p)/variance = 7/12
    assert (s.clusters, s.n, s.events) == (3, 7.0, 4.0) and s.rate == pytest.approx(4 / 7)
    assert s.variance == pytest.approx(1008 / 2401) and s.n_eff == pytest.approx(7 / 12) and s.x_eff == pytest.approx(1 / 3)
    b = iv.korn_graubard(got.clusters, p0=0.05, weighted=True)
    assert b.upper == iv.cp_upper(s.x_eff, s.n_eff) and b.p_value_ge == iv.binom_cdf(s.x_eff, s.n_eff, 0.05)
    shares = {k: (v["k"], v["n"]) for k, v in got.summary.items() if isinstance(v, dict)}
    assert shares == {"miss_rate": (1, 3), "supported_not_a_claim": (1, 3), "unsupported_confirmed": (0, 1), "unsupported_not_a_claim": (1, 1)}
    assert got.summary["miss_rate"]["wilson95"] == pytest.approx((0.06149, 0.79234), abs=1e-4)
    assert (got.summary["claims_judged_supported"], got.summary["claims_audited"]) == (9, 3)


def test_the_weighted_interval_on_whole_numbers_is_the_registered_one():
    clusters = [(3, 1), (2, 0), (5, 2), (1, 0)]
    assert iv.korn_graubard(clusters, p0=0.05, weighted=True) == iv.korn_graubard(clusters, p0=0.05)
    with pytest.raises(ValueError):
        iv.effective_sample([(2.5, 1)])  # the registered path still takes integers only


def test_with_nothing_to_correct_the_corrected_p_is_the_registered_one(tmp_path, capsys):
    ext, items, sheet, key, argv = study(tmp_path, [extraction(f"r{n}", [True, True, n % 30 != 0]) for n in range(150)])
    assert h2a.main(argv) == 0
    capsys.readouterr()
    # the Owner calls every claim supported: nothing the judge supported is unsupported or no claim
    filled = fill(sheet, key, tmp_path / "filled.jsonl", lambda judge, k: "supported")
    rc = score(ext, items, filled, key, holm=0.0125)
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["p_value"] == out["p_value_registered"] == out["p_value_corrected"]
    assert out["judge_check"]["upper_bound"] == out["upper_bound"] and out["judge_check"]["holm_upper_bound"] == out["holm"]["upper_bound"]
    assert out["primary_family_input"] == {"H2a": out["p_value"]} and out["judge_check"]["unsupported_confirmed"]["k"] == 0


def test_the_larger_p_enters_holm_and_passing_needs_both_bounds(tmp_path, capsys):
    ext, items, sheet, key, argv = study(tmp_path, [extraction(f"r{n}", [True] * 3) for n in range(300)])
    assert h2a.main(argv) == 0
    capsys.readouterr()
    missed = set(sorted(k["row_id"] for k in read_jsonl(key))[:12])  # 12 of 200: 6%, over the limit
    filled = fill(sheet, key, tmp_path / "filled.jsonl", lambda judge, k: "unsupported" if k["row_id"] in missed else judge)
    rc = score(ext, items, filled, key, holm=0.0125)
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["passed"] is False and out["upper_bound"] < 0.05 < out["judge_check"]["upper_bound"]
    assert out["p_value"] == out["p_value_corrected"] > 0.05 > out["p_value_registered"]
    assert out["primary_family_input"] == {"H2a": out["p_value"]} and out["holm"]["p_value"] == out["p_value"] and out["holm"]["passed"] is False
    assert out["judge_check"]["miss_rate"]["share"] == 0.06 and out["sample"]["events"] == 0


def test_without_the_check_files_the_report_says_so_and_gives_no_primary_p(tmp_path, capsys):
    ext, items, *_ = study(tmp_path, [extraction(f"r{n}", [True] * 3) for n in range(300)])
    assert score(ext, items) == 0  # the figures and the exit status are as before
    out = json.loads(capsys.readouterr().out)
    assert out["judge_check"] is None and out["passed"] is True
    assert out["primary_family_input"] == {} and out["primary_family_not_run"] == {"H2a": "the judge's check is missing (Amendment 2k item 4)"}


# --- simulation ----------------------------------------------------------------------------------------------------

def passes(true_rate, *, studies, seed, catches=0.8, replies=200, per_reply=3, icc=0.1):
    """(share the corrected test passes, share the registered one passes): claims clustered in replies (beta-binomial), the judge
    catches `catches` of the unsupported claims and flags nothing else, the Owner marks what is true."""
    rng = random.Random(seed)
    a = true_rate * (1 - icc) / icc
    b = (1 - true_rate) * (1 - icc) / icc
    both, registered = 0, 0
    for n in range(studies):
        truth, rows = {}, []
        for r in range(replies):
            p = rng.betavariate(a, b)
            bad = [rng.random() < p for _ in range(per_reply)]
            truth.update({(str(r), i): v for i, v in enumerate(bad)})
            rows.append({"reply_id": str(r), "claims": [""] * per_reply, "supported": [not (v and rng.random() < catches) for v in bad]})
        check = hc.estimate(rows, {c: "unsupported" if truth[c] else "supported" for c in hc.pick(rows, seed=n)})
        clusters = [(per_reply, sum(not s for s in r["supported"])) for r in rows]
        report = h2a.score_h2a(clusters, check=check)
        both += report["p_value"] <= 0.05
        registered += report["p_value_registered"] <= 0.05
    return both / studies, registered / studies


@pytest.mark.parametrize("true_rate", [0.05, 0.02])
def test_simulated_the_check_holds_the_error_rate_that_the_judge_alone_loses(monkeypatch, true_rate):
    boot = h2a.cluster_bootstrap_upper  # two figures that decide nothing and take most of the time
    monkeypatch.setattr(h2a, "cluster_bootstrap_upper", lambda c, **k: boot(c, reps=1, **k))
    monkeypatch.setattr(h2a, "_achieved_power", lambda b: {})
    corrected, registered = passes(true_rate, studies=1000 if true_rate == 0.05 else 300, seed=20261226)
    print(f"true rate {true_rate}: corrected passes {corrected:.3f}, registered {registered:.3f}")
    if true_rate == 0.05:
        assert corrected <= 0.065 and registered >= 0.15
    else:
        assert 0.7 <= corrected <= registered
