"""Arm A2 (Amendment 1n): A3's pipeline with the base 4B model, no adapter and no style block; H3b's comparator. Replay labelling and
refusals, the sheet pairing with A3, the scorer's H3b. Fake text backend and stub service; synthetic rows only; no model, no network."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from splinter.eval import mqa_score, must_abstain as ma, replay as rp, s9_grader as g
from test_arm_a3_sheets import ADAPTER_SHA, GENERATOR, QA_SHA, SHA, TEXTS, arm_rows
from test_voice_generate import A, AS_OF, FROZEN, OWNER, StubService, adapter, make  # noqa: F401 (adapter is a fixture)


def a2_backend(**kw):
    svc = StubService(make(None, **kw))
    svc.style_layer = False
    return rp.TwinReplayBackend(svc, OWNER, arm=rp.ARM_A2)


def items():
    return rp.load_items(json.dumps({"item_id": "i0", "prompt_message": "synthetic?", "as_of": AS_OF.isoformat(), "record_ids": [A]}).encode(), FROZEN)


def test_a2_rows_are_labelled_a2_carry_the_generator_block_with_no_adapter_and_record_the_style_switch(tmp_path):
    out = tmp_path / "r.jsonl"
    rp.replay_all(items(), out, backend=a2_backend(), manifest_sha256="1" * 64, code_version="v")
    (row,) = rp.load_results(out)
    assert row["arm"] == "A2" and row["style_layer"] is False
    assert row["generator"]["adapter_sha256"] is None and row["generator"]["style_layer"] is False
    assert row["generator"]["model_id"] == "local:Qwen3-4B-Base" and row["generator"]["template_sha256"]


def test_a2_refuses_an_adapter_the_claude_generator_a_service_with_the_style_layer_on_and_a3_refuses_it_off(adapter):
    with pytest.raises(ValueError, match="no adapter"):
        svc = StubService(make(adapter))
        svc.style_layer = False
        rp.TwinReplayBackend(svc, OWNER, arm=rp.ARM_A2)
    with pytest.raises(ValueError, match="style layer"):
        rp.TwinReplayBackend(StubService(make(None)), OWNER, arm=rp.ARM_A2)  # the style block would be in the prompt
    with pytest.raises(ValueError, match="local generator"):
        rp.TwinReplayBackend(StubService(SimpleNamespace()), OWNER, arm=rp.ARM_A2)
    svc = StubService(make(adapter))
    svc.style_layer = False
    with pytest.raises(ValueError, match="style layer"):
        rp.TwinReplayBackend(svc, OWNER, arm=rp.ARM_A3)


def test_an_a2_results_file_is_never_resumed_as_a3(tmp_path, adapter):
    out = tmp_path / "r.jsonl"
    rp.replay_all(items(), out, backend=a2_backend(), manifest_sha256="1" * 64, code_version="v")
    with pytest.raises(rp.ReplayMismatch, match="another arm"):
        rp.replay_all(items(), out, backend=rp.TwinReplayBackend(StubService(make(adapter)), OWNER, arm=rp.ARM_A3),
                      manifest_sha256="1" * 64, code_version="v")


def test_the_cli_runs_a2_with_the_local_generator_and_refuses_it_without_or_with_an_adapter(tmp_path, capsys, adapter):
    from test_replay import FakeBackend, item_line, manifest_file

    m, sha = manifest_file(tmp_path)
    its = tmp_path / "items.jsonl"
    its.write_text(item_line("x", ids=(A,)) + "\n")
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    base = ["run", "--manifest", str(m), "--expect-sha256", sha, "--items", str(its), "--owner-id", "00000000-0000-4000-8000-00000000000a",
            "--claims-json", str(claims), "--out", str(tmp_path / "o.jsonl")]
    built = []
    factory = lambda: built.append(1) or FakeBackend()  # noqa: E731
    for extra in (["--arm", "A2"], ["--arm", "A2", "--generator", "claude"],
                  ["--arm", "A2", "--generator", "local", "--base-model", "x", "--adapter", str(adapter)]):
        assert rp.main([*base, *extra], backend_factory=factory) == 2, extra
        assert "error:" in capsys.readouterr().err
    assert built == [] and not (tmp_path / "o.jsonl").exists()

    class A2Backend(FakeBackend):
        arm = "A2"

    assert rp.main([*base, "--arm", "A2", "--generator", "local", "--base-model", "/m/Qwen3-4B-Base"], backend_factory=lambda: A2Backend()) == 0
    capsys.readouterr()
    assert {rp.arm_of(r) for r in rp.load_results(tmp_path / "o.jsonl")} == {"A2"}


def qa_rows(arm, n=3):
    return [r | {"kind": "memory_qa", "qa_manifest_sha256": QA_SHA} for r in arm_rows(arm, n)]


def a2_rows(rows):
    return [r | {"arm": "A2", "model_id": "local:Qwen3-4B-Base", "style_layer": False,
                 "generator": GENERATOR | {"adapter_sha256": None, "style_layer": False}} for r in rows]


def test_h3b_sheet_pairs_a3_with_a2_blind_and_refuses_a3o_with_a2():
    rows = qa_rows("A3") + a2_rows(qa_rows("A3"))
    sheet, key, counts = g.mqa_sheets(rows, TEXTS, sealed={"A3": "a" * 64, "A2": "b" * 64})
    assert counts["arm"] == ["A2", "A3"] and sorted(k["arm"] for k in key) == ["A2"] * 3 + ["A3"] * 3
    assert "style_layer" not in json.dumps(sheet) and ADAPTER_SHA not in json.dumps(sheet) and all("arm" not in r for r in sheet)
    with pytest.raises(g.GraderInputError, match="A3o"):
        g.mqa_sheets(a2_rows(qa_rows("A3")) + qa_rows("A3o"), TEXTS)
    with pytest.raises(g.GraderInputError, match="pair up"):
        g.mqa_sheets(qa_rows("A3") + a2_rows(qa_rows("A3"))[:-1], TEXTS)


def test_a2_is_not_on_the_must_abstain_sheet_and_h2a_h2b_refuse_it(tmp_path):
    with pytest.raises(g.GraderInputError, match="not on the must-abstain sheet"):
        ma.sheets(arm_rows("A3") + a2_rows(arm_rows("A3")), {"items": [{"item_id": f"i{k}", "abstain_kind": "future_leak", "record_ids": [A]} for k in range(3)]},
                  "2" * 64, TEXTS, None)
    with pytest.raises(g.GraderInputError, match="another arm"):
        g.h2b_sheets(a2_rows([{"item_id": "i"}]))


def test_the_scorer_computes_h3b_from_a3_and_a2_rows(tmp_path):
    from splinter.eval.decisions import sha256_file

    files = {}
    for arm, rows in (("A3", qa_rows("A3")), ("A2", a2_rows(qa_rows("A3")))):
        p = tmp_path / f"{arm}.jsonl"
        p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        files[arm] = p
    results = [r for p in files.values() for r in rp.load_results(p)]
    sealed = {a: sha256_file(p) for a, p in files.items()}
    sheet, key, _ = g.mqa_sheets(results, TEXTS, sealed=sealed, exchanges={r: r for r in TEXTS})
    assert all(k["exchanges"] == sorted(k["record_ids"]) for k in key)  # one item cites both Records, so it would join their exchanges
    key = [k | {"exchanges": [k["item_id"]]} for k in key]  # three items of three exchanges
    by_row = {k["row_id"]: k["arm"] for k in key}
    filled = [r | {"label": "CORRECT" if by_row[r["row_id"]] == "A3" else "WRONG"} for r in sheet]
    joined = mqa_score.join(filled, key, [sealed["A3"], sealed["A2"]], abstain=False, what="answerable")
    h3b = mqa_score.score(joined, None, twin="A3", reps=50)["H3b"]
    assert h3b.get("computed") is not False and h3b["items"] == 3
    assert h3b["accuracy"]["A3"]["k"] == 3 and h3b["accuracy"]["A2"]["k"] == 0
    d = h3b["difference"]  # A2 is never right: a Twin that never answers would be within the margin too, so nothing is shown (Amendment 2k)
    assert d["arms"] == "A3 - A2" and d["p_one_sided"] == 1.0 and d["falsified"] is True and "not interpretable" in d["rule"]
