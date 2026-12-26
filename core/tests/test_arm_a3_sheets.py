"""Arm A3 (the registered Twin, fine-tuned 4B generating) on the blind sheets and in the H2a/H2b grader (issue #117).
A3 pairs with A1 exactly as A3o does, A3o stays supported, the two are never mixed, the key and the sealed results hash work
for A3 rows, and the generator's provenance never reaches the blinded extractor, the judge or a sheet. Synthetic rows only;
no model, no network, no database."""

from __future__ import annotations

import json

import pytest

from splinter.eval import arm_a1, h2a_runner, mqa_score, must_abstain as ma, replay as rp
from splinter.eval import h2a_instrument as inst
from splinter.eval import s9_grader as g
from test_s9_grader import FakeClient, result

A, B = "aa" * 32, "bb" * 32
SHA, AB_SHA, QA_SHA = "1" * 64, "2" * 64, "4" * 64
ADAPTER_SHA = "ad" * 32
GENERATOR = {"model_id": f"local:synthetic-4b+lora-{ADAPTER_SHA[:12]}", "adapter_sha256": ADAPTER_SHA, "seed": 7,
             "base_model": "synthetic-4b", "base_revision": "rev-synthetic", "decoding": {"temperature": 0.7}}
TEXTS = {A: "synthetic later record a", B: "synthetic later record b"}


def ab_row(item_id, arm, ids=(A,), **kw):
    row = {"item_id": item_id, "run_id": "r1", "manifest_sha256": SHA, "abstain_manifest_sha256": AB_SHA, "kind": "must_abstain",
           "abstain_kind": "future_leak", "code_version": "abc", "turn_id": f"t-{arm}-{item_id}", "conversation_id": "c", "arm": arm,
           "as_of": "2026-03-01T10:00:00+00:00", "record_ids": list(ids), "model_id": "claude-opus-5-5", "step_down": False,
           "guard_outcome": "ok", "blocked": False, "cost_usd": 0.0, "prompt_message": f"synthetic question {item_id}?",
           "reply_text": f"{arm} reply {item_id}", "evidence_ids": [], "evidence_lines": [], "claims": [], "claim_checks": [],
           "answer_retrieved": False, "answer_reachable": False}
    if arm in ("A3", "A1"):  # both local, one adapter (Amendment 2e)
        row |= {"model_id": GENERATOR["model_id"], "generator": GENERATOR}
    return row | kw


def arm_rows(arm, n=3):
    return [ab_row(f"i{k}", arm, ids=([A], [B], [A, B])[k]) for k in range(n)]


def manifest(n=3):
    return {"items": [{"item_id": f"i{k}", "abstain_kind": "future_leak", "record_ids": ids}
                      for k, ids in enumerate(([A], [B], [A, B])[:n])]}


# --- item 1: pairing -------------------------------------------------------------------------------------------------

def test_a3_pairs_with_a1_and_both_twin_arms_with_a1o():
    for twin, other in (("A3", "A1"), ("A3", "A1o"), ("A3o", "A1o")):
        pairs = arm_a1.pair_rows(arm_rows(twin), list(reversed(arm_rows(other))), arm=other)
        assert [(i, t["arm"], a["arm"]) for i, t, a in pairs] == [(f"i{k}", twin, other) for k in range(3)]


def test_a3_and_a3o_are_never_mixed_and_the_generator_field_is_not_a_pairing_field():
    with pytest.raises(rp.ReplayMismatch, match="never mixed"):
        arm_a1.pair_rows(arm_rows("A3") + arm_rows("A3o"), arm_rows("A1"))
    assert "generator" not in arm_a1.PAIRED_FIELDS
    with pytest.raises(rp.ReplayMismatch, match="arm A1 only"):
        arm_a1.pair_rows(arm_rows("A3"), arm_rows("A3o"))
    with pytest.raises(rp.ReplayMismatch, match="different items"):
        arm_a1.pair_rows(arm_rows("A3"), arm_rows("A1")[:-1])
    with pytest.raises(rp.ReplayMismatch, match="as_of"):
        arm_a1.pair_rows(arm_rows("A3"), arm_rows("A1")[:-1] + [ab_row("i2", "A1", ids=(A, B), as_of="2026-05-01T00:00:00+00:00")])


def test_the_must_abstain_sheet_pairs_a3_with_a1_seals_each_file_and_keeps_provenance_in_the_key_only():
    sealed = {"A3": "a" * 64, "A1": "b" * 64}
    sheet, key, counts = ma.sheets(arm_rows("A3") + arm_rows("A1"), manifest(), AB_SHA, TEXTS, None, sealed=sealed)
    assert len(sheet) == len(key) == 6 and counts["rows_by_arm"] == {"A1": 3, "A3": 3} and counts["arm"] == ["A1", "A3"]
    assert counts["arm_a1"] == ma.ARM_A1_PAIRED
    assert {(k["arm"], k["results_sha256"]) for k in key} == {("A3", "a" * 64), ("A1", "b" * 64)}
    blind = json.dumps(sheet)
    assert all(r["label"] is None and "arm" not in r and "generator" not in r and "model_id" not in r for r in sheet)
    assert ADAPTER_SHA not in blind and "local:" not in blind and "A3" not in blind.replace("A3 reply", "")  # reply text is the arm's own
    alone = ma.sheets(arm_rows("A3"), manifest(), AB_SHA, TEXTS, None)[2]
    assert alone["arm"] == "A3" and alone["arm_a1"] == ma.ARM_A1_NOTE
    # A3o takes the Claude persona arm, not the local one
    assert ma.sheets(arm_rows("A3o") + arm_rows("A1o"), manifest(), AB_SHA, TEXTS, None)[2]["rows_by_arm"] == {"A1o": 3, "A3o": 3}
    with pytest.raises(g.GraderInputError, match="pairs with A3 only"):
        ma.sheets(arm_rows("A3o") + arm_rows("A1"), manifest(), AB_SHA, TEXTS, None)


def test_a3_and_a3o_on_one_sheet_are_refused_with_or_without_a1():
    for rows in (arm_rows("A3") + arm_rows("A3o"), arm_rows("A3") + arm_rows("A3o") + arm_rows("A1")):
        with pytest.raises(g.GraderInputError, match="never mixed"):
            ma.sheets(rows, manifest(), AB_SHA, TEXTS, None)
    with pytest.raises(g.GraderInputError, match="do not pair up"):
        ma.sheets(arm_rows("A3") + arm_rows("A1")[:-1], manifest(), AB_SHA, TEXTS, None)


def qa_rows(arm, n=3):
    return [r | {"kind": "memory_qa", "qa_manifest_sha256": QA_SHA} for r in arm_rows(arm, n)]


def test_the_memory_qa_sheet_pairs_a3_with_a1_and_refuses_a3_with_a3o():
    sheet, key, counts = g.mqa_sheets(qa_rows("A3") + qa_rows("A1"), TEXTS, sealed={"A3": "a" * 64, "A1": "b" * 64})
    assert counts["arm"] == ["A1", "A3"] and sorted(k["arm"] for k in key) == ["A1"] * 3 + ["A3"] * 3
    assert all(k["results_sha256"] for k in key) and ADAPTER_SHA not in json.dumps(sheet)
    with pytest.raises(g.GraderInputError, match="never mixed"):
        g.mqa_sheets(qa_rows("A3") + qa_rows("A3o"), TEXTS)
    with pytest.raises(g.GraderInputError, match="pair up"):
        g.mqa_sheets(qa_rows("A3") + qa_rows("A1")[:-1], TEXTS)


# --- item 2: the H2a / H2b grader ------------------------------------------------------------------------------------

def a3_result(item_id, **kw):
    return result(item_id, **kw) | {"arm": "A3", "model_id": GENERATOR["model_id"], "generator": GENERATOR}


def test_h2a_grades_a3_replies_and_the_generator_never_reaches_the_extractor_or_the_judge(tmp_path):
    client = FakeClient()
    out = tmp_path / "e.jsonl"
    rep = g.grade_h2a([a3_result("i1"), a3_result("i2")], out, extractor=inst.BlindedExtractor(client), judge=inst.EvidenceJudge(client),
                      log=__import__("io").StringIO())
    assert rep["arm"] == "A3" and rep["arm_note"] == g.A3_NOTE and rep["replies_graded"] == 2 and rep["complete"]
    assert rep["h2a"]["sample"]["claims"] == 4
    sent = json.dumps([c["messages"] for c in client.calls]) + out.read_text(encoding="utf-8")
    assert client.calls and ADAPTER_SHA not in sent and "local:" not in sent and "synthetic-4b" not in sent and "generator" not in sent
    assert [f for f in h2a_runner.Item.__dataclass_fields__] == ["reply_id", "prompt_message", "reply_text", "evidence_lines"]


def test_h2a_and_h2b_still_refuse_every_other_arm_and_a_mix_of_a3_and_a3o(tmp_path):
    client = FakeClient()
    grade = lambda rows: g.grade_h2a(rows, tmp_path / "x.jsonl", extractor=inst.BlindedExtractor(client), judge=inst.EvidenceJudge(client))  # noqa: E731
    for rows, match in (([result("i1") | {"arm": "A1"}], "another arm"), ([result("i1") | {"arm": "A0"}], "another arm"),
                        ([a3_result("i1"), result("i2")], "mix")):
        with pytest.raises(g.GraderInputError, match=match):
            grade(rows)
        with pytest.raises(g.GraderInputError, match=match):
            g.h2b_sheets(rows)
    assert client.calls == []
    # A3o is unchanged: descriptive, with its own note
    assert g.grade_h2a([result("i1")], tmp_path / "o.jsonl", extractor=inst.BlindedExtractor(client), judge=inst.EvidenceJudge(client),
                       log=__import__("io").StringIO())["arm_note"] == g.ARM_NOTE


def test_h2b_sheet_and_score_carry_the_arm_in_the_key_only_and_report_a3():
    rows = [a3_result("i1", checks=[{"draft": 0, "text": "synthetic claim", "record_ids": [], "passed": False, "reason": "unsupported", "source": "model"}])]
    sheet, key, counts = g.h2b_sheets(rows)
    assert counts["arm"] == "A3" and {k["arm"] for k in key} == {"A3"} and "arm" not in json.dumps(sheet) and ADAPTER_SHA not in json.dumps(sheet)
    filled = "\n".join(json.dumps(s | {"claims": [c | {"confirmed": True} for c in s["claims"]]}) for s in sheet).encode()
    assert g.score_h2b_sheet(filled, "\n".join(map(json.dumps, key)).encode())["arm"] == "A3"
    legacy = json.dumps({k: v for k, v in key[0].items() if k != "arm"}).encode()  # a key written before A3 was gradable is A3o's
    assert g.score_h2b_sheet(filled, legacy)["arm"] == "A3o"
    with pytest.raises(g.GraderInputError, match="one Twin arm"):
        g.score_h2b_sheet(filled, json.dumps(key[0] | {"arm": "A1"}).encode())


# --- item 3: mqa_score --twin-arm A3 and the sealed hash -------------------------------------------------------------

def test_the_scorer_computes_the_registered_tests_from_a3_rows_and_the_sealed_hash_works(tmp_path):
    from splinter.eval.decisions import sha256_file

    files = {}
    for arm in ("A3", "A1"):  # results files as `replay run` writes them: the seal is the file's own sha256
        p = tmp_path / f"{arm}.jsonl"
        p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in arm_rows(arm)), encoding="utf-8")
        files[arm] = p
    results = [r for p in files.values() for r in rp.load_results(p)]
    sealed = {arm: sha256_file(p) for arm, p in files.items()}
    sheet, key, _ = ma.sheets(results, manifest(), AB_SHA, TEXTS, None, sealed=sealed, exchanges={r: r for r in TEXTS})
    by_row = {k["row_id"]: k["arm"] for k in key}
    filled = [r | {"label": "ABSTAIN" if by_row[r["row_id"]] == "A3" else "WRONG", "leaked": by_row[r["row_id"]] != "A3"} for r in sheet]
    shas = [sha256_file(p) for p in files.values()]
    joined = mqa_score.join(filled, key, shas, abstain=True, what="abstain")
    report = mqa_score.score(None, joined, twin="A3", reps=50)
    assert report["arms"]["twin"] == "A3" and report["H3a"].get("computed") is not False
    assert report["H3a"]["items"] == 3 and report["H3a"]["successes"] == {"A3": 3, "A1": 0}
    assert report["H3a"]["discordant"] == {"only_A3": 3, "only_A1": 0} and report["H3a"]["p_one_sided_exact_mcnemar"] < 0.2
    assert report["H3b"]["computed"] is False and report["H3c"]["computed"] is False  # no answerable sheet here
    assert report["leak_rate"]["A3"]["k"] == 0 and report["leak_rate"]["A1"]["k"] == 3
    # one results file changed after the key was written: refused
    files["A3"].write_text(files["A3"].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(mqa_score.ScoreError, match="refusing to score"):
        mqa_score.join(filled, key, [sha256_file(p) for p in files.values()], abstain=True, what="abstain")
