"""The descriptive breakdowns by relationship class and style pool (`eval.by_class`): hand-computable figures, the small-cell rule, the
registered outputs unchanged, and no id or text in a report. Every text and id is invented."""

from __future__ import annotations

import json
import math

import pytest

from splinter.eval import by_class, mqa_score, rating_score, testset

SECRET = "PLANTED-SECRET-k4"


def trial(rater, arm, correct, stratum, item="i", task="style", group="grantee", **kw):
    return {"rater": rater, "group": group, "task": task, "arm": arm, "correct": correct, "stratum": stratum, "item": item, **kw}


def rated(rater, stratum, a0, a3, item="i"):
    """`a0` and `a3` of 5 trials right in each arm."""
    return [trial(rater, arm, n < k, stratum, item) for arm, k in (("A0", a0), ("A3", a3)) for n in range(5)]


def test_h1_by_class_is_the_mean_of_the_raters_accuracies():
    trials = [*rated("g1", "work", 5, 2), *rated("g2", "work", 4, 3), *rated("g3", "work", 3, 1),
              *rated("g4", "professional", 5, 5), *rated("g5", "professional", 5, 5), *rated("g6", "professional", 5, 5)]
    got = rating_score.h1_cells(trials, lambda t: t["stratum"])
    w = got["cells"]["work"]
    assert got["names"] == ["professional", "work"] and w["raters"] == 3 and got["min_group"] == 3 and got["descriptive"] is True
    assert w["A0"]["estimate"] == pytest.approx(0.8) and w["A3"]["estimate"] == pytest.approx(0.4)
    assert w["A0_minus_A3"]["estimate"] == pytest.approx(0.4)
    # differences .6, .2, .4: sd .2, so the t interval is .4 +- 4.3027 * .2 / sqrt(3)
    half = rating_score.t_ppf(0.975, 2) * 0.2 / math.sqrt(3)
    assert w["A0_minus_A3"]["ci95"] == pytest.approx([0.4 - half, 0.4 + half])
    assert got["cells"]["professional"]["A0"] == {"estimate": 1.0, "ci95": None}  # no spread: no interval
    assert not [k for k in json.dumps(got).split('"') if k.startswith("p_")]


def test_a_class_with_too_few_raters_has_no_figure_and_takes_a_second_with_it():
    trials = [*rated("g1", "partner", 5, 0)]
    for s, raters in (("work", ("g2", "g3", "g4")), ("professional", ("g5", "g6", "g7", "g8"))):
        for r in raters:
            trials += rated(r, s, 4, 2)
    got = rating_score.h1_cells(trials, lambda t: t["stratum"])
    assert got["cells"]["partner"] == {"withheld": "below"} and got["cells"]["work"] == {"withheld": "complement"}
    assert got["cells"]["professional"]["raters"] == 4
    # a rater with fewer than 5 trials in an arm is not one of the cell's people
    short = rating_score.h1_cells([*rated("g1", "work", 1, 1), *rated("g2", "work", 1, 1), *rated("g3", "work", 1, 1)[:-1]], lambda t: t["stratum"])
    assert short["cells"]["work"] == {"withheld": "below"}


def test_withheld_cells():
    people = lambda **kw: {k: set(v) for k, v in kw.items()}  # noqa: E731
    assert by_class.withheld(people(a="123", b="456")) == {}
    assert by_class.withheld(people(a="12", b="34")) == {"a": "below", "b": "below"}  # together 4 people: nothing else to hide
    assert by_class.withheld(people(a="1", b="234", own_writing=""), exempt=("own_writing",)) == {"a": "below", "b": "complement"}
    assert by_class.withheld(people(a="1", own_writing=""), exempt=("own_writing",)) == {"a": "below", "own_writing": "complement"}


def test_h4_by_pool_is_the_share_of_pairs_with_the_wilson_interval():
    trials = [{"task": "h4", "rater": f"g{n % 3}", "pref_a3": n < 8, "item": str(n)} for n in range(10)]
    c = rating_score.h4_cells(trials, lambda t: "casual_chat")["cells"]["casual_chat"]
    assert c == {"pairs": 10, "raters": 3, "share_A3": 0.8, "ci95": list(mqa_score.wilson(8, 10))}


def manifest(tmp_path, items, pooled=()):
    """A frozen manifest of (cell, record id, extra) and its sha256."""
    m = {"version": 1, "pooled": list(pooled), "items": [testset.manifest_item("style_pairwise", cell, [rid], [], **extra) for cell, rid, extra in items]}
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(m))
    return path, testset.manifest_hash(m)


def records(tmp_path, threads):
    """{record id: the thread's Counterparts}: the Owner's Record and one line per other author."""
    lines = []
    for rid, others in threads.items():
        for n, author in enumerate(["owner", *others]):
            lines.append({"content_hash": rid if not n else f"{rid}-{n}", "thread": f"t-{rid}", "author": author, "text": SECRET})
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


def test_the_pool_of_a_pooled_cell_and_the_people_of_a_record(tmp_path):
    path, sha = manifest(tmp_path, [(("work", "call", "no_pool"), "a", {}), (("friend", "*", "*"), "b", {}), (("boss", "gmail_message", "*"), "c", {}),
                                    (("kin", "*", "*"), "d", {"item_id": "named"})],
                         pooled=[{"from": ["friend", "whatsapp", "casual_chat"], "to": ["friend", "*", "*"], "n": 3},
                                 {"from": ["friend", "instagram", "casual_chat"], "to": ["friend", "*", "*"], "n": 2},
                                 {"from": ["boss", "gmail_message", "professional"], "to": ["boss", "gmail_message", "*"], "n": 2},
                                 {"from": ["kin", "whatsapp", "casual_chat"], "to": ["kin", "*", "*"], "n": 2},
                                 {"from": ["kin", "gmail_message", "professional"], "to": ["kin", "*", "*"], "n": 2}])
    items, got = by_class.items_of(path, sha)
    assert got == sha and {i: (v.relationship, v.pool) for i, v in items.items()} == {
        "manifest:0": ("work", "no_pool"), "manifest:1": ("friend", "casual_chat"), "manifest:2": ("boss", "professional"), "named": ("kin", "mixed")}
    who = by_class.counterparts(records(tmp_path, {"a": ["p1", "p2"], "b": []}))
    assert who["a"] == {"p1", "p2"} and who["b"] == frozenset()


def qa_rows(labels):
    """One key row and one sheet row per (item_id, record id, arm, label)."""
    return [{"arm": arm, "item_id": i, "label": label, "kind": None, "cluster": rid, "records": mqa_score.records_id([rid]), "leaked": None}
            for i, rid, arm, label in labels]


def test_memory_accuracy_by_class_and_arm(tmp_path):
    cells = [(("work", "call", "no_pool"), f"w{n}", {"item_id": f"mqa:w{n}"}) for n in range(4)]
    cells += [(("partner", "whatsapp", "casual_chat"), "p0", {"item_id": "mqa:p0"}), (("own_writing", "document", "no_pool"), "o0", {"item_id": "mqa:o0"}),
              (("professional", "gmail_message", "professional"), "f0", {"item_id": "mqa:f0"})]
    path, sha = manifest(tmp_path, cells)
    items, _ = by_class.items_of(path, sha)
    who = by_class.counterparts(records(tmp_path, {**{f"w{n}": [f"c{n}"] for n in range(4)}, "p0": ["x"], "f0": ["y1", "y2", "y3"], "o0": []}))
    right = {"w0": "CORRECT", "w1": "CORRECT", "w2": "CORRECT", "w3": "ABSTAIN", "p0": "CORRECT", "o0": "WRONG", "f0": "CORRECT"}
    rows = qa_rows([(f"mqa:{rid}", rid, arm, label if arm == "A3" else "WRONG") for rid, label in right.items() for arm in ("A3", "A2")])
    got = mqa_score.by_class(rows, items, who, abstain=False, reps=20)
    w = got["cells"]["work"]
    assert w["items"] == 4 and w["arms"]["A3"]["k"] == 3 and w["arms"]["A3"]["n"] == 4 and w["arms"]["A3"]["estimate"] == 0.75
    assert w["arms"]["A3"]["wilson95"] == mqa_score.wilson(3, 4) and w["arms"]["A2"]["k"] == 0
    assert got["cells"]["own_writing"]["arms"]["A3"]["k"] == 0  # the Owner's own writing has no Counterpart and is exempt
    assert got["cells"]["partner"] == {"withheld": "below"} and got["cells"]["professional"] == {"withheld": "complement"}
    assert got["names"] == ["own_writing", "partner", "professional", "work"] and got["unit"] == "Counterparts"
    text = json.dumps(got)
    assert SECRET not in text and "mqa:" not in text and not any(x in text for x in ('"c1"', '"x"', '"w0"'))
    with pytest.raises(mqa_score.ScoreError, match="not an item of the manifest"):
        mqa_score.by_class(qa_rows([("mqa:w0", "w1", "A3", "CORRECT")]), items, who, abstain=False)
    with pytest.raises(by_class.ByClassError, match="not in the Records file"):
        mqa_score.by_class(rows, items, {}, abstain=False)
