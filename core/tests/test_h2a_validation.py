"""Amendment 1c item 3 (validation report and gate) and item 4 (the CLI). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from splinter.eval import groundedness, h2a
from splinter.eval import h2a_validation as hv
from splinter.eval.krippendorff import krippendorff_alpha_nominal


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def reply(rid, human, inst):
    return {"reply_id": rid, "human_claims": human, "instrument_claims": inst}


def hc(supported, second=None):
    return {"supported": supported} | ({} if second is None else {"second": second})


def ic(matches, supported):
    return {"matches": matches, "supported": supported}


# A sample built by hand: 9 human claims (7 matched), 11 extractor claims (8 matched).
SAMPLE = [
    reply("a", [hc(True, True), hc(False, True), hc(True)], [ic(0, True), ic(1, False), ic(2, True)]),
    reply("b", [hc(True, True), hc(True, True)], [ic(0, True), ic(1, True), ic(None, False)]),
    reply("c", [hc(False, False), hc(True), hc(True)], [ic(0, False), ic(2, True), ic(2, True), ic(None, True)]),
    reply("d", [hc(True)], [ic(None, True)]),
    reply("e", [], []),
]


def test_recall_precision_and_alphas_on_a_hand_computed_sample():
    r = hv.validation_report(SAMPLE)
    # human claims: 3 + 2 + 3 + 1 = 9; matched human claims: a {0,1,2}=3, b {0,1}=2, c {0,2}=2, d none = 7
    assert (r["replies"], r["human_claims"], r["human_claims_matched"]) == (5, 9, 7)
    assert r["recall"] == pytest.approx(7 / 9)
    # extractor claims: 3 + 3 + 4 + 1 = 11; matched: 3 + 2 + 3 + 0 = 8 (c's two claims on human claim 2 both count)
    assert (r["extracted_claims"], r["extracted_claims_matched"]) == (11, 8) and r["precision"] == pytest.approx(8 / 11)
    # judge pairs (judge, first pass): a: (T,T) (F,F) (T,T); b: (T,T) (T,T); c: (F,F) (T,T) (T,T); disagreement-free
    assert r["judge_pairs"] == 8 and r["judge_alpha"] == 1.0
    assert r["recheck"] is None
    assert r["gate"]["recall_ok"] is False and r["gate"]["passed"] is False and r["h2a_scoring_route"] == "owner"


def test_the_facts_the_extractor_did_not_list_are_counted_and_change_no_gate():
    got = hv.unlisted_facts(SAMPLE)
    assert [(got[k]["k"], got[k]["n"]) for k in ("unlisted", "unsupported_among_unlisted", "unsupported_among_listed", "unsupported_among_all")] == [(2, 9), (0, 2), (2, 7), (2, 9)]
    lo, hi = got["unlisted"]["ci95"]
    assert lo < 2 / 9 < hi and got["replies"] == 5
    assert hv.validation_report(SAMPLE)["unlisted_facts"] == got
    worse = [reply("a", [hc(True), hc(False)], [ic(0, True)])]
    assert hv.unlisted_facts(worse)["unsupported_among_unlisted"]["share"] == 1.0
    assert hv.validation_report(worse)["gate"] == hv.validation_report([reply("a", [hc(True), hc(True)], [ic(0, True)])])["gate"]
    none = hv.unlisted_facts([reply("e", [], [])])
    assert none["unlisted"] == {"k": 0, "n": 0, "share": None, "ci95": None}


def test_the_second_pass_is_compared_on_its_own_replies_and_changes_no_gate():
    rows = [SAMPLE[0], SAMPLE[1], SAMPLE[2] | {"second_only": 2}, *SAMPLE[3:]]
    r = hv.validation_report(rows, ["a", "b", "c", "e"])
    # pairs (first, second): a1 (T,T), a2 (F,T), b1 (T,T), b2 (T,T), c1 (F,F). n = 10 values (7 true, 3 false), observed
    # off-diagonal 2, expected 2 * 7 * 3 = 42: alpha = 1 - 9 * 2 / 42
    assert r["recheck"] == {"replies": 4, "claims_in_both": 5, "claims_first_only": 3, "claims_second_only": 2, "alpha": pytest.approx(4 / 7, abs=1e-12)}
    assert {k: v for k, v in r.items() if k != "recheck"} == {k: v for k, v in hv.validation_report(SAMPLE).items() if k != "recheck"}
    for ids, match in ((["a", "b"], "not on the recheck sheet"), (["a", "b", "c", "zz"], "not among"), ):
        with pytest.raises(hv.AnnotationError, match=match):
            hv.validation_report(rows, ids)
    with pytest.raises(hv.AnnotationError, match="enter the second pass"):
        hv.validation_report([SAMPLE[3]], ["d"])


def many(n_matched, n_missed, judge_flips=0):
    """One reply per claim: `n_matched` matched claims (the first `judge_flips` get the opposite verdict), `n_missed` unmatched."""
    rows = []
    for i in range(n_matched):
        adjudicated = i % 2 == 0
        rows.append(reply(f"m{i}", [hc(adjudicated)], [ic(0, (not adjudicated) if i < judge_flips else adjudicated)]))
    rows += [reply(f"x{i}", [hc(True)], []) for i in range(n_missed)]
    return rows


def test_gate_thresholds_are_recall_80_and_alpha_667_and_pass_selects_the_instrument():
    assert (hv.RECALL_MIN, hv.ALPHA_MIN) == (0.80, 0.667)
    ok = hv.validation_report(many(80, 20))  # recall exactly .80, judge agrees everywhere
    assert ok["recall"] == 0.80 and ok["judge_alpha"] == 1.0 and ok["gate"]["passed"] and ok["h2a_scoring_route"] == "instrument"
    low_recall = hv.validation_report(many(79, 21))
    assert low_recall["gate"]["recall_ok"] is False and low_recall["h2a_scoring_route"] == "owner"
    # 80 matched claims, 40 adjudicated supported. Flipping the judge's verdict on k = 10 (5 each way): n = 160 values,
    # n_T = n_F = 80, observed off-diagonal 2k = 20, expected 2 * 80 * 80 = 12800: alpha = 1 - 159 * 20 / 12800 = 0.7516
    ten, sixteen = hv.validation_report(many(80, 20, 10)), hv.validation_report(many(80, 20, 16))
    assert ten["judge_alpha"] == pytest.approx(1 - 159 * 20 / 12800, abs=1e-12) and ten["gate"]["passed"]
    # k = 16: alpha = 1 - 159 * 32 / 12800 = 0.6025 < .667
    assert sixteen["judge_alpha"] == pytest.approx(1 - 159 * 32 / 12800, abs=1e-12)
    assert sixteen["gate"]["recall_ok"] and not sixteen["gate"]["judge_alpha_ok"] and sixteen["h2a_scoring_route"] == "owner"


def test_undefined_alpha_and_empty_samples_fail_the_gate():
    constant = hv.validation_report([reply("a", [hc(True)] * 3, [ic(0, True), ic(1, True), ic(2, True)])])
    assert constant["judge_alpha"] is None and constant["judge_alpha_defined"] is False and not constant["gate"]["passed"] and constant["recall"] == 1.0
    empty = hv.validation_report([])
    assert empty["recall"] is None and empty["precision"] is None and not empty["gate"]["passed"]


def test_load_annotations_validates_without_echoing_content():
    good = json.dumps(reply("a", [hc(True)], [ic(0, True), ic(None, False)]))
    assert len(hv.load_annotations(f"{good}\n\n".encode())) == 1
    bad = [
        ("not json secret-text", "line 1: not JSON"),
        (json.dumps({"reply_id": 1, "human_claims": [], "instrument_claims": []}), "reply_id"),
        (json.dumps(reply("a", [{"supported": "yes"}], [])), "boolean supported"),
        (json.dumps(reply("a", [hc(True)], [ic(1, True)])), "matches"),  # index out of range
        (json.dumps(reply("a", [hc(True)], [ic(True, True)])), "matches"),
        (json.dumps(reply("a", [hc(True)], [{"supported": True}])), "matches"),
        (json.dumps(reply("a", [{"supported": True, "second": 1}], [])), "second"),
        (json.dumps(reply("a", [hc(True)], []) | {"second_only": -1}), "second_only"),
        (json.dumps(reply("a", [hc(True)], []) | {"second_only": True}), "second_only"),
    ]
    for line, where in bad:
        with pytest.raises(hv.AnnotationError, match=where) as e:
            hv.load_annotations(line.encode())
        assert "secret-text" not in str(e.value)
    with pytest.raises(hv.AnnotationError, match="duplicate"):
        hv.load_annotations(f"{good}\n{good}\n".encode())


def test_the_report_has_counts_and_statistics_only():
    rows = [reply("a", [{"supported": True, "text": "VIOLET-CLAIM"}], [{"matches": 0, "supported": True, "text": "VIOLET-CLAIM"}])]
    assert "VIOLET-CLAIM" not in json.dumps(hv.validation_report(rows))


# --- CLI -----------------------------------------------------------------------------------------

def write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(p)


def scored(rid, flags, key="ungrounded"):
    return {"reply_id": rid, "claims": [{key: f, "text": "VIOLET-CLAIM"} for f in flags]}


def test_score_h2a_reports_korn_graubard_bound_pvalue_and_holm(tmp_path, capsys):
    rows = [scored(f"r{i}", [False] * 3) for i in range(60)]  # 180 claims, no ungrounded one
    assert h2a.main(["score", "--hypothesis", "h2a", "--jsonl", write(tmp_path, "a.jsonl", rows), "--holm-alpha", "0.0125"]) == 0
    printed = capsys.readouterr().out
    out = json.loads(printed)
    assert "VIOLET-CLAIM" not in printed
    assert out["sample"]["claims"] == 180 and out["sample"]["events"] == 0 and out["sample"]["n_effective"] == 180.0
    assert out["upper_bound"] == pytest.approx(1 - 0.05 ** (1 / 180), abs=1e-9) and out["passed_unadjusted"] and out["passed"]
    assert out["holm"]["upper_bound"] == pytest.approx(1 - 0.0125 ** (1 / 180), abs=1e-9) and out["holm"]["passed"]
    assert out["p_value"] == pytest.approx(0.95 ** 180, abs=1e-12)


def test_score_h2a_fails_when_the_bound_exceeds_five_percent_and_when_holm_is_stricter(tmp_path, capsys):
    bad = [scored(f"r{i}", [True, False, False, False]) for i in range(20)]  # 25% ungrounded
    assert h2a.main(["score", "--hypothesis", "h2a", "--jsonl", write(tmp_path, "b.jsonl", bad)]) == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False
    # 59 clean claims pass at 95% but not at Holm's 98.75% (needs 4.4 / 0.05 -> more claims)
    rows = [scored(f"r{i}", [False]) for i in range(59)]
    path = write(tmp_path, "c.jsonl", rows)
    assert h2a.main(["score", "--hypothesis", "h2a", "--jsonl", path]) == 0
    capsys.readouterr()
    assert h2a.main(["score", "--hypothesis", "h2a", "--jsonl", path, "--holm-alpha", "0.0125"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed_unadjusted"] is True and out["holm"]["passed"] is False and out["passed"] is False


def test_score_h2b_uses_the_lower_bound(tmp_path, capsys):
    rows = [scored(f"r{i}", [True] * 3, key="confirmed") for i in range(40)]  # 120 flagged, all confirmed
    assert h2a.main(["score", "--hypothesis", "h2b", "--jsonl", write(tmp_path, "d.jsonl", rows)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["lower_bound"] == pytest.approx(0.05 ** (1 / 120), abs=1e-9) and out["threshold"] == 0.9 and out["passed"]
    rows += [scored(f"s{i}", [False] * 3, key="confirmed") for i in range(40)]
    assert h2a.main(["score", "--hypothesis", "h2b", "--jsonl", write(tmp_path, "e.jsonl", rows)]) == 1


def test_score_rejects_bad_input_with_exit_2_and_no_content(tmp_path, capsys):
    for line in ("not json secret-text", json.dumps({"reply_id": "a", "claims": [{"ungrounded": "no", "text": "secret-text"}]}),
                 json.dumps({"claims": []})):
        p = tmp_path / "bad.jsonl"
        p.write_text(line, encoding="utf-8")
        assert h2a.main(["score", "--hypothesis", "h2a", "--jsonl", str(p)]) == 2
        assert "secret-text" not in capsys.readouterr().err
    dup = write(tmp_path, "dup.jsonl", [scored("a", [False]), scored("a", [False])])
    assert h2a.main(["score", "--hypothesis", "h2a", "--jsonl", dup]) == 2
    with pytest.raises(SystemExit):
        h2a.main(["score", "--hypothesis", "h2b", "--jsonl", dup, "--holm-alpha", "0.01"])


def split(tmp_path, name, rows):
    """`validate`'s two files: the annotations without the judge's verdicts, and the verdicts."""
    judged = [{"reply_id": r["reply_id"], "claims": [{"text": f"claim {i}", "supported": c["supported"]} for i, c in enumerate(r["instrument_claims"])]} for r in rows]
    blind = [r | {"instrument_claims": [{"text": f"claim {i}", "matches": c["matches"]} for i, c in enumerate(r["instrument_claims"])]} for r in rows]
    return ["--jsonl", write(tmp_path, name, blind), "--judge-verdicts", write(tmp_path, f"judged_{name}", judged)]


def test_the_judges_verdicts_are_joined_back_and_a_mismatch_is_refused(tmp_path):
    flags = split(tmp_path, "v.jsonl", SAMPLE)
    blind, judged = Path(flags[1]), Path(flags[3])
    assert "supported" not in str([r["instrument_claims"] for r in _rows(blind)])
    assert hv.validation_report(hv.load_annotations(blind, judged)) == hv.validation_report(SAMPLE)
    good = _rows(judged)
    for bad, why in ((good[1:], "same replies"), (good + [{"reply_id": "zz", "claims": []}], "same replies"), (good + good[:1], "new reply_id"),
                     ([good[0] | {"claims": good[0]["claims"][:-1]}, *good[1:]], "not the ones"),
                     ([good[0] | {"claims": good[0]["claims"][::-1]}, *good[1:]], "not the ones"),
                     ([good[0] | {"claims": [{"text": "claim 0"}]}, *good[1:]], "boolean supported")):
        with pytest.raises(hv.AnnotationError, match=why):
            hv.load_annotations(blind, Path(write(tmp_path, "bad.jsonl", bad)))
    old = Path(write(tmp_path, "old.jsonl", [r | {"instrument_claims": [c | {"text": f"claim {i}"} for i, c in enumerate(r["instrument_claims"])]} for r in SAMPLE]))
    with pytest.raises(hv.AnnotationError, match="must not hold the judge's supported"):
        hv.load_annotations(old, judged)
    with pytest.raises(SystemExit):
        h2a.main(["validate", "--jsonl", str(blind)])  # the verdicts file is required


def test_validate_cli_prints_the_gate_and_the_route(tmp_path, capsys):
    assert h2a.main(["validate", *split(tmp_path, "v.jsonl", many(80, 20))]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gate"]["passed"] and out["h2a_scoring_route"] == "instrument"
    assert h2a.main(["validate", *split(tmp_path, "w.jsonl", many(50, 50))]) == 1
    assert json.loads(capsys.readouterr().out)["h2a_scoring_route"] == "owner"


def test_self_tagged_keeps_the_s2_count_and_labels_it_an_engineering_metric(tmp_path, capsys):
    rows = [{"text": "VIOLET-CLAIM", "record_ids": ["a" * 64]}] * 60
    assert h2a.main(["self-tagged", "--jsonl", write(tmp_path, "s.jsonl", rows)]) == 0
    printed = capsys.readouterr().out
    out = json.loads(printed)
    assert "h2a" not in out and out["engineering_metric_self_tagged"]["n"] == 60 and "VIOLET-CLAIM" not in printed
    assert groundedness.SELF_TAGGED_KEY == "engineering_metric_self_tagged"
