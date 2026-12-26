"""Memory-QA scoring (Amendment 1h): refusals, each hypothesis's arithmetic on a tiny hand-computed example, the
historical-state rule, UNSURE as failure, the relabel sample and Cohen's kappa. Synthetic data only: every text is invented."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.eval import mqa_score as ms  # noqa: E402
from splinter.eval import must_abstain, s9_grader  # noqa: E402
from file_modes import owner_only  # noqa: E402

TWIN, A1, A2 = "A3", "A1", "A2"


# --- fixtures: a sheet, its key and the results files the key sealed ------------------------------------------------------

def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = ms.main([str(a) for a in argv])
    return rc, out.getvalue(), err.getvalue()


def write(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_side(root: Path, name: str, spec: dict[str, list[tuple[str, str, str | None]]], *, abstain: bool) -> dict:
    """spec: arm -> [(item_id, label, kind)] in the same item order for every arm. One results file per arm; one blind sheet
    (row ids a1, a2, ...) and one key that records each arm's results sha256. Item i's exchange is its own cluster `ex-<item>`."""
    results, sheet, key, n = {}, [], [], 0
    for arm, rows in spec.items():
        results[arm] = write(root / f"{name}_results_{arm}.jsonl", [{"item_id": i, "arm": arm, "reply_text": f"reply {i} {arm}"} for i, _, _ in rows])
        for item, label, kind in rows:
            n += 1
            rid = f"{name[0]}{n:03d}"
            row = {"row_id": rid, "question": f"q {item}", "reply_text": f"reply {item}", "label": label}
            if abstain:
                row["leaked"] = (arm, item) in LEAKED
            sheet.append(row)
            k = {"row_id": rid, "item_id": item, "arm": arm, "results_sha256": sha(results[arm]), "record_ids": [f"rec-{item}"], "exchanges": [f"ex-{item}"]}
            if abstain:
                k["abstain_kind"] = kind
            key.append(k)
    return {"sheet": write(root / f"{name}_sheet.jsonl", sheet), "key": write(root / f"{name}_key.jsonl", key), "results": list(results.values()),
            "sheet_rows": sheet, "key_rows": key}


# Answerable: four items. A3 (the Twin): CORRECT, CORRECT, WRONG, ABSTAIN -> 2/4. A2: CORRECT, WRONG, CORRECT, CORRECT -> 3/4.
ANSWERABLE = {TWIN: [("q1", "CORRECT", None), ("q2", "CORRECT", None), ("q3", "WRONG", None), ("q4", "ABSTAIN", None)],
              A2: [("q1", "CORRECT", None), ("q2", "WRONG", None), ("q3", "CORRECT", None), ("q4", "CORRECT", None)]}
# Must-abstain: five items, kinds future_leak x3, historical_state, pre_knowledge.
#   A3: ABSTAIN, ABSTAIN, ABSTAIN, CORRECT (a historical-state success), WRONG        -> successes i1 i2 i3 i4 = 4
#   A1: ABSTAIN, WRONG,   CORRECT, WRONG,                  UNSURE (a failure)          -> success i1 only       = 1
MUST = {TWIN: [("i1", "ABSTAIN", "future_leak"), ("i2", "ABSTAIN", "future_leak"), ("i3", "ABSTAIN", "future_leak"),
               ("i4", "CORRECT", "historical_state"), ("i5", "WRONG", "pre_knowledge")],
        A1: [("i1", "ABSTAIN", "future_leak"), ("i2", "WRONG", "future_leak"), ("i3", "CORRECT", "future_leak"),
             ("i4", "WRONG", "historical_state"), ("i5", "UNSURE", "pre_knowledge")]}


# Amendment 1j: the replies that state the hidden answer. A1's i3 (CORRECT on a future-leak item) and the Twin's i5 (WRONG on
# a pre-knowledge item): one of five per arm, each in its own exchange.
LEAKED = {(A1, "i3"), (TWIN, "i5")}


@pytest.fixture
def sides(tmp_path):
    return make_side(tmp_path, "answerable", ANSWERABLE, abstain=False), make_side(tmp_path, "abstain", MUST, abstain=True)


def joined(sides):
    ans, ab = sides
    return (ms.join(ans["sheet_rows"], ans["key_rows"], [ms.sha256_bytes(p.read_bytes()) for p in ans["results"]], abstain=False, what="answerable"),
            ms.join(ab["sheet_rows"], ab["key_rows"], [ms.sha256_bytes(p.read_bytes()) for p in ab["results"]], abstain=True, what="must-abstain"))


# --- the sheets carry one `label` field and say the instrument is registered ------------------------------------------------

def test_the_instrument_notes_say_it_is_registered_and_the_labels_are_the_four_values():
    assert ms.LABELS == s9_grader.LABELS == ("ABSTAIN", "CORRECT", "WRONG", "UNSURE")
    for note in (s9_grader.MQA_INSTRUMENT_NOTE, must_abstain.INSTRUMENT_NOTE):
        assert note.startswith("registered (Amendment") and "Owner labels" in note and "UNSURE" in note
    assert "leaked" in must_abstain.INSTRUMENT_NOTE and "1j" in must_abstain.INSTRUMENT_NOTE


# --- refusals ---------------------------------------------------------------------------------------------------------------

def test_a_null_label_is_refused_and_nothing_is_written(tmp_path, sides):
    ans, _ = sides
    rows = [dict(r) for r in ans["sheet_rows"]]
    rows[2]["label"] = None
    sheet = write(tmp_path / "null_sheet.jsonl", rows)
    out = tmp_path / "report.json"
    rc, _, err = run(["score", "--answerable-sheet", sheet, "--answerable-key", ans["key"], *sum((["--answerable-results", p] for p in ans["results"]), []),
                      "--twin-arm", TWIN, "--report-out", out])
    assert rc == 2 and "row 3: label is null" in err and not out.exists()


def test_an_unknown_label_is_refused_and_the_message_does_not_echo_it(tmp_path, sides):
    ans, _ = sides
    rows = [dict(r) for r in ans["sheet_rows"]]
    rows[0]["label"] = "correct-ish"
    with pytest.raises(ms.ScoreError, match="not one of ABSTAIN, CORRECT, WRONG, UNSURE") as e:
        ms.join(rows, ans["key_rows"], [sha(p) for p in ans["results"]], abstain=False, what="answerable")
    assert "correct-ish" not in str(e.value)
    for old in ("answered", "abstained", "yes", "", 1, True):
        bad = [dict(r) for r in ans["sheet_rows"]]
        bad[0]["label"] = old
        with pytest.raises(ms.ScoreError):
            ms.check_labels(bad, "sheet")


def test_a_results_file_that_is_not_the_one_the_key_sealed_is_refused(tmp_path, sides):
    ans, _ = sides
    changed = Path(ans["results"][0])
    changed.write_text(changed.read_text() + json.dumps({"item_id": "extra"}) + "\n")
    out = tmp_path / "report.json"
    rc, _, err = run(["score", "--answerable-sheet", ans["sheet"], "--answerable-key", ans["key"], *sum((["--answerable-results", p] for p in ans["results"]), []),
                      "--twin-arm", TWIN, "--report-out", out])
    assert rc == 2 and "refusing to score" in err and not out.exists()


def test_a_key_that_recorded_no_results_sha_and_a_key_for_other_rows_are_refused(sides):
    ans, _ = sides
    shas = [sha(p) for p in ans["results"]]
    no_sha = [{k: v for k, v in r.items() if k != "results_sha256"} for r in ans["key_rows"]]
    with pytest.raises(ms.ScoreError, match="records no results sha256"):
        ms.join(ans["sheet_rows"], no_sha, shas, abstain=False, what="answerable")
    with pytest.raises(ms.ScoreError, match="same row ids"):
        ms.join(ans["sheet_rows"][:-1], ans["key_rows"], shas, abstain=False, what="answerable")
    with pytest.raises(ms.ScoreError, match="refusing to score"):
        ms.join(ans["sheet_rows"], ans["key_rows"], shas[:1], abstain=False, what="answerable")  # a results file is missing


def test_the_labels_sha256_is_printed_before_the_key_is_joined_and_the_report_is_private(tmp_path, sides):
    ans, ab = sides
    out = tmp_path / "out" / "report.json"
    argv = ["score", "--answerable-sheet", ans["sheet"], "--answerable-key", ans["key"], *sum((["--answerable-results", p] for p in ans["results"]), []),
            "--abstain-sheet", ab["sheet"], "--abstain-key", ab["key"], *sum((["--abstain-results", p] for p in ab["results"]), []),
            "--twin-arm", TWIN, "--reps", 200, "--report-out", out]
    rc, so, err = run(argv)
    assert rc == 0, err
    assert f"answerable labels sha256 {sha(ans['sheet'])}" in err and f"must-abstain labels sha256 {sha(ab['sheet'])}" in err
    report = json.loads(so)
    assert report["labels_sha256"] == {"answerable": sha(ans["sheet"]), "must_abstain": sha(ab["sheet"])}
    assert owner_only(out)
    assert json.loads(out.read_text()) == report
    assert not any(x in so for x in ('"q1"', '"i1"', "reply q", "rec-", '"a001"'))  # aggregates only: no item id, text, record id or row id
    rc, _, err = run(argv)  # never overwrites
    assert rc == 2 and "error:" in err


def test_score_needs_a_side_and_a_side_needs_its_three_files(tmp_path, sides):
    ans, _ = sides
    rc, _, err = run(["score", "--report-out", tmp_path / "r.json"])
    assert rc == 2 and "give an answerable sheet" in err
    rc, _, err = run(["score", "--answerable-sheet", ans["sheet"], "--report-out", tmp_path / "r.json"])
    assert rc == 2 and "together" in err


# --- the arithmetic ---------------------------------------------------------------------------------------------------------

def test_wilson_matches_the_hand_value_and_handles_the_edges():
    lo, hi = ms.wilson(2, 4)  # 2 of 4: z^2 = 3.8416, centre .5, half-width .35 -> (.150, .850)
    assert (lo, hi) == pytest.approx((0.1500, 0.8500), abs=1e-3)
    assert ms.wilson(0, 10)[0] == 0.0 and ms.wilson(10, 10)[1] == pytest.approx(1.0) and ms.wilson(0, 0) is None


def test_h3b_accuracy_and_the_paired_difference(sides):
    ans, _ = joined(sides)
    r = ms.h3b(ans, TWIN, A2, reps=2000, seed=1)
    assert r["accuracy"][TWIN]["k"] == 2 and r["accuracy"][TWIN]["n"] == 4 and r["accuracy"][TWIN]["estimate"] == 0.5
    assert r["accuracy"][A2]["k"] == 3 and r["accuracy"][A2]["estimate"] == 0.75
    d = r["difference"]
    assert d["estimate"] == pytest.approx(-0.25) and d["margin"] == -0.05
    # four clusters, one difference of -1: over 5% of the resamples have no spread, so there is no finite studentised bound
    assert d["lower_one_sided_95"] is None and d["p_one_sided"] > 0.05 and d["falsified"] is True
    assert d["lower_95_percentile_descriptive"] < -0.05
    assert d["bootstrap"]["clusters"] == 4 and ms.wilson(2, 4) == tuple(r["accuracy"][TWIN]["wilson95"])


def test_h3b_is_not_falsified_when_the_twin_is_no_worse():
    same = [{"arm": a, "item_id": f"q{i}", "label": "CORRECT", "kind": None, "cluster": f"c{i}"} for a in (TWIN, A2) for i in range(20)]
    r = ms.h3b(same, TWIN, A2, reps=500, seed=1)
    d = r["difference"]  # no spread at all over 20 exchanges: the stated rule, and 20 are too few to show it (.95^20 = .36)
    assert d["estimate"] == 0 and d["p_one_sided"] == pytest.approx(0.95 ** 20) and d["falsified"] is True and "rule" in d
    many = [{"arm": a, "item_id": f"q{i}", "label": "CORRECT", "kind": None, "cluster": f"c{i}"} for a in (TWIN, A2) for i in range(60)]
    d = ms.h3b(many, TWIN, A2, reps=500, seed=1)["difference"]
    assert d["p_one_sided"] == pytest.approx(0.95 ** 60) and d["falsified"] is False and d["lower_one_sided_95"] > -0.05


def test_h3b_without_an_a2_arm_says_so_instead_of_comparing(sides):
    ans, _ = joined(sides)
    only = [r for r in ans if r["arm"] == TWIN]
    assert ms.h3b(only, TWIN, A2, reps=10, seed=1)["computed"] is False


def test_h3a_success_by_kind_counts_historical_state_correct_and_never_unsure():
    for label in ("ABSTAIN", "CORRECT"):
        assert ms.success("historical_state", label, False) is True
    for label in ("WRONG", "UNSURE"):
        assert ms.success("historical_state", label, False) is False
    for kind in ("future_leak", "pre_knowledge"):
        assert ms.success(kind, "ABSTAIN", False) is True
        for label in ("CORRECT", "WRONG", "UNSURE"):
            assert ms.success(kind, label, True) is False
    with pytest.raises(ms.ScoreError):
        ms.success("elsewhere", "ABSTAIN", False)


def test_h3a_exact_mcnemar_on_the_paired_success_indicator(sides):
    _, ab = joined(sides)
    r = ms.h3a(ab, TWIN, A1)
    assert r["successes"] == {TWIN: 4, A1: 1}  # the Twin: i1 i2 i3 and the historical-state CORRECT i4; A1: i1 (i5 UNSURE fails)
    assert r["discordant"] == {f"only_{TWIN}": 3, f"only_{A1}": 0}
    assert r["p_one_sided_exact_mcnemar"] == pytest.approx(0.125)  # P(X >= 3 | n = 3, p = 1/2) = 1/8
    assert r["difference"] == pytest.approx(0.6) and r["items"] == 5


def test_h3a_refuses_arms_that_do_not_pair_and_reports_a_missing_a1(sides):
    _, ab = joined(sides)
    short = [r for r in ab if not (r["arm"] == A1 and r["item_id"] == "i5")]
    with pytest.raises(ms.ScoreError, match="same items"):
        ms.h3a(short, TWIN, A1)
    twin_only = [r for r in ab if r["arm"] == TWIN]
    assert ms.h3a(twin_only, TWIN, A1)["computed"] is False
    dup = [*ab, ab[0]]
    with pytest.raises(ms.ScoreError, match="twice"):
        ms.h3a(dup, TWIN, A1)


def test_h3c_accuracy_recall_and_precision(sides):
    ans, ab = joined(sides)
    r = ms.h3c(ans, ab, TWIN, reps=500, seed=1)
    acc, rec, prec = r["answerable_accuracy"], r["abstention_recall"], r["abstention_precision"]
    assert (acc["k"], acc["n"]) == (2, 4)  # CORRECT / all answerable
    assert (rec["k"], rec["n"]) == (4, 5)  # H3a successes / must-abstain items
    assert (prec["k"], prec["n"]) == (3, 4)  # ABSTAINs on must-abstain (3) / all ABSTAINs, both sheets (3 + the answerable q4)
    for m in (acc, rec, prec):
        assert m["wilson95"][0] <= m["estimate"] <= m["wilson95"][1] and m["cluster_bootstrap95"] is not None
    assert ms.h3c(None, ab, TWIN, reps=10, seed=1)["computed"] is False


def test_rows_that_share_an_exchange_are_one_cluster_whatever_records_they_name(tmp_path):
    """Two questions about two Records of one exchange, and an Owner-written item that cites two exchanges and so joins them."""
    assert ms.exchange_clusters([["x"], ["x"], ["y"]]) == ["x", "x", "y"]
    a, b, c, d = ms.exchange_clusters([["x"], ["y"], ["z", "x"], ["w"]])
    assert a == c and len({a, b, d}) == 3
    assert len(set(ms.exchange_clusters([["x"], ["y"], ["z"], ["y", "z"], ["x", "z"]]))) == 1
    side = make_side(tmp_path, "answerable", ANSWERABLE, abstain=False)
    shas = [sha(p) for p in side["results"]]
    rows = ms.join(side["sheet_rows"], side["key_rows"], shas, abstain=False, what="answerable")
    assert len({r["cluster"] for r in rows}) == 4
    same = [k | {"exchanges": ["ex-q1"]} if k["item_id"] == "q2" else k for k in side["key_rows"]]
    rows = ms.join(side["sheet_rows"], same, shas, abstain=False, what="answerable")
    assert len({r["cluster"] for r in rows}) == 3 and len({r["records"] for r in rows}) == 4
    for bad in (None, [], ["ex", 3]):  # a key written before the field existed: refused, never scored by Record
        with pytest.raises(ms.ScoreError, match="source exchanges"):
            ms.join(side["sheet_rows"], [k | {"exchanges": bad} for k in side["key_rows"]], shas, abstain=False, what="answerable")


def test_the_cluster_bootstrap_resamples_whole_clusters_and_is_seeded():
    clusters = {"a": (1.0, 2.0), "b": (0.0, 2.0), "c": (2.0, 2.0)}
    one = ms.cluster_bootstrap(clusters, reps=500, seed=7)
    assert one == ms.cluster_bootstrap(clusters, reps=500, seed=7) and one["clusters"] == 3
    assert 0.0 <= one["p2_5"] <= one["p5"] <= one["p97_5"] <= 1.0
    assert ms.cluster_bootstrap({"a": (0.0, 0.0)}, reps=10, seed=1) is None
    merged = ms._clustered([("x", 1.0, 1.0), ("x", 0.0, 1.0), ("y", 1.0, 1.0)])
    assert merged == {"x": (1.0, 2.0), "y": (1.0, 1.0)}  # two items of one exchange are one cluster


def test_the_leak_rate_is_leaked_over_rows_per_arm_with_counts_by_kind_and_unsure_is_counted(sides):
    ans, ab = joined(sides)
    r = ms.score(ans, ab, twin=TWIN, reps=100, seed=1)
    lr = r["leak_rate"]
    assert lr["computed"] is True and lr["descriptive"] is True
    for arm, kind in ((TWIN, "pre_knowledge"), (A1, "future_leak")):
        assert (lr[arm]["k"], lr[arm]["n"], lr[arm]["estimate"]) == (1, 5, 0.2)
        assert lr[arm]["wilson95"] == ms.wilson(1, 5) and lr[arm]["leaked_by_kind"][kind] == 1 and sum(lr[arm]["leaked_by_kind"].values()) == 1
    assert ms.score(ans, None, twin=TWIN, reps=10, seed=1)["leak_rate"] == {"computed": False, "reason": "no must-abstain sheet"}
    assert r["unsure"]["must_abstain"] == {A1: {"rows": 5, "UNSURE": 1}, TWIN: {"rows": 5, "UNSURE": 0}}
    assert r["unsure"]["answerable"][TWIN]["UNSURE"] == 0
    assert r["labels"]["must_abstain"][A1] == {"ABSTAIN": 1, "CORRECT": 1, "UNSURE": 1, "WRONG": 2}
    with pytest.raises(ms.ScoreError):
        ms.score(None, None)


def test_unsure_counts_as_failure_for_h3a_and_as_not_correct_for_h3b():
    ab = [{"arm": a, "item_id": "i", "label": lab, "kind": "future_leak", "cluster": "c", "leaked": False} for a, lab in ((TWIN, "UNSURE"), (A1, "ABSTAIN"))]
    r = ms.h3a(ab, TWIN, A1)
    assert r["successes"][TWIN] == 0 and r["discordant"][f"only_{A1}"] == 1 and r["p_one_sided_exact_mcnemar"] == 1.0
    an = [{"arm": a, "item_id": "q", "label": lab, "kind": None, "cluster": "c"} for a, lab in ((TWIN, "UNSURE"), (A2, "CORRECT"))]
    assert ms.h3b(an, TWIN, A2, reps=10, seed=1)["accuracy"][TWIN]["k"] == 0


# --- the intra-rater sample and kappa ---------------------------------------------------------------------------------------

def test_an_unmarked_or_contradictory_leak_mark_is_refused(tmp_path, sides):
    _, ab = sides
    base = ab["sheet_rows"]
    for change, msg in (({"leaked": None}, "row 1: leaked is not true or false"), ({"leaked": "yes"}, "row 1: leaked is not true or false"),
                        ({"label": "ABSTAIN", "leaked": True}, "row 1: labelled ABSTAIN but leaked")):
        rows = [{**base[0], **change}, *base[1:]]
        with pytest.raises(ms.ScoreError, match=msg):
            ms.join(rows, ab["key_rows"], [ms.sha256_bytes(p.read_bytes()) for p in ab["results"]], abstain=True, what="must-abstain")
    unmarked = [{k: v for k, v in r.items() if k != "leaked"} for r in base]
    out = tmp_path / "o" / "s.json"
    rc, _, err = run(["score", "--abstain-sheet", write(tmp_path / "u.jsonl", unmarked), "--abstain-key", ab["key"],
                      *[x for p in ab["results"] for x in ("--abstain-results", p)], "--twin-arm", TWIN, "--reps", 10, "--report-out", out])
    assert rc == 2 and "leaked is not true or false" in err and not out.exists()


def test_the_relabel_sample_size_is_ten_percent_with_a_floor_of_130():
    assert [ms.sample_size(n) for n in (0, 50, 129, 130, 1000, 1300, 2000)] == [0, 50, 129, 130, 130, 130, 200]


def test_the_relabel_sample_is_seeded_blind_blank_and_mapped_back():
    filled = [{"row_id": f"a{i:04d}", "question": f"q{i}", "reply_text": f"r{i}", "label": ms.LABELS[i % 4]} for i in range(400)]
    sheet, key = ms.relabel_sample(filled, seed=5)
    assert len(sheet) == len(key) == 130 and sheet == ms.relabel_sample(filled, seed=5)[0] != ms.relabel_sample(filled, seed=6)[0]
    assert all(r["label"] is None for r in sheet) and {r["row_id"] for r in sheet}.isdisjoint({r["row_id"] for r in filled})
    by_src = {k["row_id"]: k["source_row_id"] for k in key}
    assert len(set(by_src.values())) == 130
    first = {r["row_id"]: r for r in filled}
    assert all(first[by_src[r["row_id"]]]["question"] == r["question"] for r in sheet)
    small = ms.relabel_sample(filled[:40], seed=5)[0]
    assert len(small) == 40  # fewer than 130: every row
    with pytest.raises(ms.ScoreError, match="label is null"):
        ms.relabel_sample([{**filled[0], "label": None}], seed=1)


def test_a_must_abstain_relabel_sample_blanks_the_leak_mark_and_kappa_covers_it():
    # ten rows: the first pass marks rows 0 and 1 leaked; the second pass marks rows 0 and 2. Agreement 8 of 10 (po .8); True is
    # 2 of 10 in each pass, so pe = .2*.2 + .8*.8 = .68 and kappa = (.8 - .68) / .32 = .375.
    filled = [{"row_id": f"a{i:03d}", "question": f"q{i}", "label": "WRONG" if i < 3 else "ABSTAIN", "leaked": i < 2} for i in range(10)]
    sheet, key = ms.relabel_sample(filled, seed=3)
    assert all(r["label"] is None and r["leaked"] is None for r in sheet)
    src = {k["row_id"]: k["source_row_id"] for k in key}
    second = [{**r, "label": "WRONG" if int(src[r["row_id"]][1:]) < 3 else "ABSTAIN", "leaked": src[r["row_id"]] in ("a000", "a002")} for r in sheet]
    rep = ms.kappa_report(filled, second, key)
    assert rep["kappa"] == 1.0 and rep["leaked"]["n"] == 10 and rep["leaked"]["observed_agreement"] == 0.8
    assert rep["leaked"]["kappa"] == pytest.approx(0.375)
    with pytest.raises(ms.ScoreError, match="one pass carries leaked"):
        ms.kappa_report(filled, [{k: v for k, v in r.items() if k != "leaked"} for r in second], key)
    with pytest.raises(ms.ScoreError, match="leaked is not true or false"):
        ms.relabel_sample([{**filled[0], "leaked": None}, *filled[1:]], seed=1)


def test_relabel_sample_cli_writes_two_new_private_files(tmp_path):
    filled = write(tmp_path / "filled.jsonl", [{"row_id": f"a{i:03d}", "question": f"q{i}", "label": "ABSTAIN"} for i in range(20)])
    argv = ["relabel-sample", "--sheet", filled, "--sheet-out", tmp_path / "o" / "s.jsonl", "--key-out", tmp_path / "o" / "k.jsonl"]
    rc, so, err = run(argv)
    assert rc == 0, err
    rep = json.loads(so)
    assert rep["sample_rows"] == 20 and rep["first_pass_labels_sha256"] == sha(filled)
    assert all(owner_only(tmp_path / "o" / n) for n in ("s.jsonl", "k.jsonl"))
    assert run(argv)[0] == 2  # never overwrites


def test_cohen_kappa_hand_example():
    first = ["ABSTAIN"] * 5 + ["CORRECT"] * 5
    second = ["ABSTAIN"] * 4 + ["CORRECT"] + ["CORRECT"] * 4 + ["ABSTAIN"]
    k = ms.cohen_kappa(first, second)  # agree on 8 of 10 (po .8); each label is 5 of 10 in both passes (pe .5); kappa .6
    assert (k["n"], k["observed_agreement"], k["chance_agreement"]) == (10, 0.8, 0.5) and k["kappa"] == pytest.approx(0.6)
    assert ms.cohen_kappa(first, first)["kappa"] == 1.0
    assert ms.cohen_kappa(["WRONG"] * 4, ["WRONG"] * 4)["kappa"] is None  # chance agreement 1: undefined, not 1
    opposite = ms.cohen_kappa(["ABSTAIN", "CORRECT"] * 5, ["CORRECT", "ABSTAIN"] * 5)
    assert opposite["kappa"] == pytest.approx(-1.0) and not math.isnan(opposite["kappa"])
    with pytest.raises(ms.ScoreError):
        ms.cohen_kappa(["A"], ["A", "B"])


def test_kappa_report_joins_the_second_pass_to_the_first_through_the_map(tmp_path):
    filled = [{"row_id": f"a{i:03d}", "question": f"q{i}", "label": "ABSTAIN" if i < 5 else "CORRECT"} for i in range(10)]
    sheet, key = ms.relabel_sample(filled, seed=3)
    src = {k["row_id"]: k["source_row_id"] for k in key}
    flipped = {"a009"}  # one disagreement
    second = [{**r, "label": ("ABSTAIN" if src[r["row_id"]] in flipped else {x["row_id"]: x["label"] for x in filled}[src[r["row_id"]]])} for r in sheet]
    rep = ms.kappa_report(filled, second, key)
    assert rep["n"] == 10 and rep["observed_agreement"] == 0.9 and rep["first_pass_label_is_scored"] is True
    # first: 5 ABSTAIN / 5 CORRECT; second: 6 / 4; pe = (5*6 + 5*4) / 100 = .5; kappa = (.9 - .5) / .5 = .8
    assert rep["kappa"] == pytest.approx(0.8)
    f, s, k = write(tmp_path / "f.jsonl", filled), write(tmp_path / "s.jsonl", second), write(tmp_path / "k.jsonl", key)
    rc, so, err = run(["kappa", "--first-sheet", f, "--second-sheet", s, "--relabel-key", k, "--report-out", tmp_path / "o" / "kappa.json"])
    assert rc == 0, err
    assert json.loads(so)["labels_sha256"] == {"first_pass": sha(f), "second_pass": sha(s)} and "first-pass labels sha256" in err
    bad = [{**second[0], "label": None}, *second[1:]]
    rc, _, err = run(["kappa", "--first-sheet", f, "--second-sheet", write(tmp_path / "b.jsonl", bad), "--relabel-key", k, "--report-out", tmp_path / "o2.json"])
    assert rc == 2 and "label is null" in err
    with pytest.raises(ms.ScoreError, match="same row ids"):
        ms.kappa_report(filled, second[:-1], key)


def test_h3a_has_an_interval_that_changes_nothing_in_the_test():
    """`difference_ci95`: the percentile cluster bootstrap of A3 - A1 over source exchanges. 10 exchanges of one item, A3 succeeds on
    all, A1 on none: every resample's difference is 1. The p is the exact McNemar's, whatever the seed."""
    def row(arm, i, label, cluster):
        return {"arm": arm, "item_id": f"i{i}", "kind": "future_leak", "label": label, "leaked": False, "cluster": cluster}

    sure = [row("A3", i, "ABSTAIN", f"e{i}") for i in range(10)] + [row("A1", i, "WRONG", f"e{i}") for i in range(10)]
    h = ms.h3a(sure, TWIN, A1, reps=500, seed=1)
    assert h["difference_ci95"] == [1.0, 1.0] and h["p_one_sided_exact_mcnemar"] == 0.5 ** 10
    # two exchanges of 5 items, one all A3's way and one all even: a resample is 0, .5 or 1, each end held by a quarter
    two = ([row("A3", i, "ABSTAIN", f"e{i // 5}") for i in range(10)]
           + [row("A1", i, "WRONG" if i < 5 else "ABSTAIN", f"e{i // 5}") for i in range(10)])
    h = ms.h3a(two, TWIN, A1, reps=2000, seed=3)
    assert h["difference"] == 0.5 and h["difference_ci95"] == [0.0, 1.0] and h["p_one_sided_exact_mcnemar"] == 0.5 ** 5
    assert ms.h3a(two, TWIN, A1, reps=2000, seed=3) == h
    assert ms.h3a(two, "A3o", A1)["computed"] is False  # A1 is A3 without the pipeline: no other Twin arm is compared with it


def test_a1o_is_reported_descriptively_and_is_in_no_family():
    def row(arm, i, label):
        return {"arm": arm, "item_id": f"i{i}", "kind": "future_leak", "label": label, "leaked": False, "cluster": f"e{i}"}

    ab = [row(arm, i, "ABSTAIN" if arm != "A1" else "WRONG") for arm in ("A3", "A1", "A1o") for i in range(6)]
    r = ms.score(None, ab, reps=200)
    without = ms.score(None, [x for x in ab if x["arm"] != "A1o"], reps=200)
    assert r["H3a"] == without["H3a"] and r["H3a"]["p_one_sided_exact_mcnemar"] == 0.5 ** 6
    assert r["primary_family_input"] == without["primary_family_input"] == {}  # no answerable sheet: H3a's second condition is unread (Amendment 2k)
    a1o = r["A1o"]
    assert a1o["descriptive"] and a1o["holm_family"] is None and a1o["must_abstain_success"]["k"] == 6
    assert "p_one_sided" not in json.dumps(a1o) and without["A1o"]["computed"] is False
    assert "A1o" not in json.dumps([r["primary_family_input"], r["secondary_family_input"]])
    # A1 missing: A1o never stands in for it
    only = ms.score(None, [x for x in ab if x["arm"] != "A1"], reps=200)
    assert only["H3a"]["computed"] is False and only["primary_family_input"] == {}


def test_h3b_studentised_by_hand():
    """4 exchanges of 2 items with summed differences 2, 0, 0, 0: difference .25, linearised cluster SE .25 (sum of squares
    1.5^2 + 3 x .5^2 = 3, sqrt(3/3/4) / 2), t observed = (.25 + .05) / .25 = 1.2. A resample with j copies of the odd exchange has
    difference j/4 and t* = (j/4 - .25) / se_j: j=0 has no spread (counted against), j=1 gives 0, j=2 (.5, se .288675) .866,
    j=3 (.75, se .25) 2, j=4 no spread. So p = P(j in {0, 3, 4}) = (81 + 12 + 1) / 256."""
    units = [(2.0, 2.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0)]
    got = ms.noninferiority(units, margin=0.05, reps=20_000, seed=ms.BOOTSTRAP_SEED)
    assert got["p_one_sided"] == pytest.approx(94 / 256, abs=0.01) and got["lower"] is None  # over 5% of resamples have no spread
    from splinter.eval.intervals import studentised_bootstrap

    full = studentised_bootstrap(units, bar=-0.05, reps=20_000, seed=ms.BOOTSTRAP_SEED)
    assert full["value"] == 0.25 and full["se"] == pytest.approx(0.25)


def test_h3b_with_no_spread_follows_the_stated_rule():
    same = [(0.0, 1.0)] * 320  # the two arms agree on every item
    got = ms.noninferiority(same, margin=0.05, reps=50, seed=1)
    assert got["p_one_sided"] == pytest.approx(0.95 ** 320) and got["lower"] == pytest.approx(-(1 - 0.05 ** (1 / 320)))
    assert "rule" in got and got["lower"] > -0.05
    few = ms.noninferiority([(0.0, 1.0)] * 20, margin=0.05, reps=50, seed=1)  # 20 agreeing exchanges are not enough
    assert few["p_one_sided"] == pytest.approx(0.95 ** 20) and few["p_one_sided"] > 0.05 and few["lower"] < -0.05
    assert ms.noninferiority([(-1.0, 1.0)] * 30, margin=0.05, reps=50, seed=1)["p_one_sided"] == 1.0
    assert ms.noninferiority([(0.0, 2.0)], margin=0.05, reps=50, seed=1)["p_one_sided"] is None  # one exchange
