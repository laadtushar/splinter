"""Amendment 1d, item 3: the extraction runner, `score --from-extractions` and the annotation sheets.
Fake clients (no network), synthetic text only, files under tmp_path."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from splinter.eval import h2a, h2a_runner as rn
from splinter.eval import h2a_instrument as inst
from splinter.eval import h2a_validation as hv

SECRET = "SYNTHETIC-SECRET-WORDS-ZEBRA"


class FakeClient:
    """Answers extraction and judgement by schema. `fail_on` makes calls whose content holds that marker raise."""

    def __init__(self, claims_by_marker=None, fail_on=None):
        self.calls, self.fail_on = [], fail_on
        self.claims_by_marker = claims_by_marker or {}
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        content = kw["messages"][0]["content"]
        if self.fail_on and self.fail_on in content:
            raise RuntimeError(f"boom {SECRET} {content}")
        props = kw["output_config"]["format"]["schema"]["properties"]
        if "claims" in props:
            claims = next((c for m, c in self.claims_by_marker.items() if m in content), ["the zebra picnic is on thursday"])
            text = json.dumps({"claims": claims})
        else:
            n = sum(1 for line in content.splitlines() if line.startswith("Claim "))
            verdicts = [{"claim": i, "verdict": "supported" if i == 0 else "unsupported"} for i in range(n)]
            text = json.dumps({"verdicts": verdicts})
        usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", usage=usage)


def item(rid, text="reply alpha", evidence=("evidence one",)):
    return {"reply_id": rid, "prompt_message": f"prompt {rid}", "reply_text": text, "evidence_lines": list(evidence)}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(items, out, client, log):
    return rn.extract_all(rn.load_items("\n".join(map(json.dumps, items)).encode()), out, extractor=inst.BlindedExtractor(client),
                          judge=inst.EvidenceJudge(client), log=log)


def test_extract_writes_one_line_per_reply_with_claims_verdicts_sha_and_usage(tmp_path, capsys):
    out = tmp_path / "x.jsonl"
    client = FakeClient({"prompt r2": ["claim a", "claim b"]})
    s = run([item("r1"), item("r2")], out, client, log=open(tmp_path / "log", "w"))
    assert (s.items, s.skipped, s.extracted, s.failed) == (2, 0, 2, 0)
    r1, r2 = read_jsonl(out)
    assert r1["reply_id"] == "r1" and r1["claims"] == ["the zebra picnic is on thursday"] and r1["supported"] == [True]
    assert r2["claims"] == ["claim a", "claim b"] and r2["supported"] == [True, False]
    assert r1["instrument_sha256"] == inst.instrument_sha256() and r1["model"] == inst.MODEL
    assert r2["usage"] == {"input_tokens": 20, "cache_read_tokens": 0, "cache_creation_tokens": 0, "output_tokens": 10}


def test_a_reply_already_in_the_output_is_skipped_never_re_extracted(tmp_path):
    out = tmp_path / "x.jsonl"
    run([item("r1")], out, FakeClient(), log=open(tmp_path / "log", "w"))
    before = out.read_text(encoding="utf-8")
    client = FakeClient()
    s = run([item("r1", text="a different reply"), item("r2")], out, client, log=open(tmp_path / "log", "w"))
    assert (s.skipped, s.extracted) == (1, 1)
    assert len(client.calls) == 2  # r2's extraction and judgement only
    assert out.read_text(encoding="utf-8").startswith(before) and len(read_jsonl(out)) == 2


def test_another_instrument_version_in_the_file_refuses_before_any_call(tmp_path):
    out = tmp_path / "x.jsonl"
    write_jsonl(out, [{"reply_id": "r1", "instrument_sha256": "0" * 64, "model": "m", "claims": [], "supported": [], "usage": {}}])
    client = FakeClient()
    with pytest.raises(rn.InstrumentMismatch):
        run([item("r2")], out, client, log=open(tmp_path / "log", "w"))
    assert client.calls == [] and len(read_jsonl(out)) == 1


def test_cli_exit_2_on_sha_mismatch(tmp_path, monkeypatch, capsys):
    out, items = tmp_path / "x.jsonl", tmp_path / "items.jsonl"
    write_jsonl(items, [item("r2")])
    write_jsonl(out, [{"reply_id": "r1", "instrument_sha256": "0" * 64, "claims": [], "supported": []}])
    monkeypatch.setattr(rn, "_make_client", lambda: FakeClient())
    assert h2a.main(["extract", "--items", str(items), "--out", str(out)]) == 2
    assert "different instrument version" in capsys.readouterr().err


def test_a_failed_call_writes_nothing_logs_no_text_and_a_rerun_retries_it(tmp_path, monkeypatch, capsys):
    out, items = tmp_path / "x.jsonl", tmp_path / "items.jsonl"
    write_jsonl(items, [item("r1"), item("r2", text=f"reply {SECRET}"), item("r3")])
    monkeypatch.setattr(rn, "_make_client", lambda: FakeClient(fail_on=SECRET))
    assert h2a.main(["extract", "--items", str(items), "--out", str(out)]) == 1
    cap = capsys.readouterr()
    assert [r["reply_id"] for r in read_jsonl(out)] == ["r1", "r3"]
    assert "reply_id=r2" in cap.err and "UpstreamError" in cap.err
    assert SECRET not in cap.err and SECRET not in cap.out and "boom" not in cap.err
    assert json.loads(cap.out) == {"extracted": 2, "failed": 1, "items": 3, "skipped": 0}
    healthy = FakeClient()
    monkeypatch.setattr(rn, "_make_client", lambda: healthy)
    assert h2a.main(["extract", "--items", str(items), "--out", str(out)]) == 0
    assert [r["reply_id"] for r in read_jsonl(out)] == ["r1", "r3", "r2"]
    assert len(healthy.calls) == 2  # only r2, both calls


def test_out_is_required_and_has_no_default(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    write_jsonl(items, [item("r1")])
    with pytest.raises(SystemExit) as e:
        h2a.main(["extract", "--items", str(items)])
    assert e.value.code == 2 and "--out" in capsys.readouterr().err


def test_bad_items_name_the_line_not_the_content(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item("r1")) + "\n" + json.dumps({"reply_id": "r2", "reply_text": SECRET}) + "\n")
    assert h2a.main(["extract", "--items", str(items), "--out", str(tmp_path / "o.jsonl")]) == 2
    err = capsys.readouterr().err
    assert "items line 2" in err and SECRET not in err


def test_the_client_is_created_only_in_the_cli_entry(tmp_path):
    out = tmp_path / "x.jsonl"
    run([item("r1")], out, FakeClient(), log=open(tmp_path / "log", "w"))  # extract_all takes the injected client; no key needed
    import inspect
    assert "anthropic" not in inspect.getsource(rn.extract_all) and "Anthropic(" in inspect.getsource(rn._make_client)


def extraction(rid, supported):
    return {"reply_id": rid, "instrument_sha256": "s", "claims": [f"c{i}" for i in range(len(supported))], "supported": supported}


def frozen(path, *ids):
    """The items file beside `path`: the frozen items every extraction must cover."""
    items = path.with_name("items.jsonl")
    write_jsonl(items, [item(i) for i in ids])
    return ["--from-extractions", str(path), "--items", str(items)]


def test_score_from_extractions_matches_a_hand_count(tmp_path, capsys):
    # 4 replies: 3 claims (1 ungrounded), 1 claim (0), 0 claims, 2 claims (0)  ->  6 claims, 1 ungrounded
    path = tmp_path / "e.jsonl"
    rows = [extraction("a", [True, False, True]), extraction("b", [True]), extraction("c", []), extraction("d", [True, True])]
    write_jsonl(path, rows)
    assert rn.extraction_clusters(rn.load_extractions(path)) == [(3, 1), (1, 0), (0, 0), (2, 0)]
    code = h2a.main(["score", "--hypothesis", "h2a", *frozen(path, "a", "b", "c", "d")])
    out = json.loads(capsys.readouterr().out)
    assert out["sample"]["claims"] == 6 and out["sample"]["events"] == 1 and out["sample"]["replies_with_claims"] == 3
    assert out["sample"]["rate"] == pytest.approx(1 / 6)
    assert code == 1 and out["passed"] is False  # 1 of 6 cannot bound the rate under 5%


def test_score_from_extractions_passes_on_a_clean_large_set(tmp_path, capsys):
    path = tmp_path / "e.jsonl"
    write_jsonl(path, [extraction(f"r{i}", [True] * 3) for i in range(300)])
    assert h2a.main(["score", "--hypothesis", "h2a", *frozen(path, *(f"r{i}" for i in range(300)))]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_score_input_errors(tmp_path, capsys):
    path = tmp_path / "e.jsonl"
    path.write_text(json.dumps({"reply_id": "a", "instrument_sha256": "s", "claims": ["x"], "supported": []}) + "\n")
    assert h2a.main(["score", "--hypothesis", "h2a", *frozen(path, "a")]) == 2
    assert "extractions line 1" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        h2a.main(["score", "--hypothesis", "h2b", *frozen(path, "a")])
    with pytest.raises(SystemExit):
        h2a.main(["score", "--hypothesis", "h2a", "--jsonl", str(path), *frozen(path, "a")])


def test_annotation_sheets_round_trip_through_load_annotations_and_validation_report(tmp_path, capsys):
    items, ext = tmp_path / "items.jsonl", tmp_path / "e.jsonl"
    write_jsonl(items, [item("r1", text="reply one", evidence=("ev a", "ev b")), item("r2")])
    write_jsonl(ext, [extraction("r1", [True, False]), extraction("r2", [True])])
    human, adj, judged = tmp_path / "human.jsonl", tmp_path / "adj.jsonl", tmp_path / "judged.jsonl"
    args = ["annotation-sheets", "--items", str(items), "--extractions", str(ext), "--human-out", str(human), "--adjudication-out", str(adj),
            "--judge-verdicts-out", str(judged)]
    assert h2a.main(args) == 0
    sheet = read_jsonl(human)
    assert sheet[0] == {"reply_id": "r1", "prompt_message": "prompt r1", "reply_text": "reply one",
                        "evidence_lines": ["ev a", "ev b"], "human_claims": []}
    text = human.read_text()
    assert "c0" not in text and "instrument" not in text and "supported" not in text  # blind: nothing from the instrument
    assert "supported" not in adj.read_text()  # the Owner opens it in guide §3 steps 2 and 3, without the judge's verdict
    assert read_jsonl(judged)[0] == {"reply_id": "r1", "claims": [{"text": "c0", "supported": True}, {"text": "c1", "supported": False}]}
    rows = hv.load_annotations(adj, judged)  # the empty file already loads
    assert [r["instrument_claims"] for r in rows][0] == [{"text": "c0", "matches": None, "supported": True},
                                                          {"text": "c1", "matches": None, "supported": False}]
    assert all(r["human_claims"] == [] for r in rows)
    # fill it in as an adjudicator would, then it passes the loader and the report
    filled = read_jsonl(adj)
    filled[0]["human_claims"] = [{"text": "h0", "supported": True, "second": True},
                                 {"text": "h1", "supported": False, "second": False}]
    filled[0]["instrument_claims"][0]["matches"], filled[0]["instrument_claims"][1]["matches"] = 0, 1
    filled[1]["human_claims"] = [{"text": "h2", "supported": True}]
    filled[1]["instrument_claims"][0]["matches"] = 0
    filled_path = tmp_path / "filled.jsonl"
    write_jsonl(filled_path, filled)
    report = hv.validation_report(hv.load_annotations(filled_path, judged))
    assert report["recall"] == 1.0 and report["precision"] == 1.0 and report["judge_pairs"] == 3
    assert h2a.main(["validate", "--jsonl", str(filled_path), "--judge-verdicts", str(judged)]) in (0, 1)  # the CLI reads it too


def test_annotation_sheets_without_extractions_leave_the_instrument_side_empty(tmp_path):
    items = tmp_path / "items.jsonl"
    write_jsonl(items, [item("r1")])
    assert h2a.main(["annotation-sheets", "--items", str(items), "--human-out", str(tmp_path / "h"), "--adjudication-out", str(tmp_path / "a"),
                     "--judge-verdicts-out", str(tmp_path / "j")]) == 0
    assert read_jsonl(tmp_path / "j") == [{"reply_id": "r1", "claims": []}]
    assert read_jsonl(tmp_path / "a") == [{"reply_id": "r1", "human_claims": [], "instrument_claims": []}]


def test_annotation_sheets_refuse_overwrite_and_a_missing_extraction(tmp_path, capsys):
    items, ext = tmp_path / "items.jsonl", tmp_path / "e.jsonl"
    write_jsonl(items, [item("r1"), item("r2")])
    write_jsonl(ext, [extraction("r1", [True])])
    base = ["annotation-sheets", "--items", str(items), "--human-out", str(tmp_path / "h"), "--adjudication-out", str(tmp_path / "a"),
            "--judge-verdicts-out", str(tmp_path / "j")]
    assert h2a.main(base + ["--extractions", str(ext)]) == 2
    assert "reply_id r2" in capsys.readouterr().err and not (tmp_path / "h").exists()
    assert h2a.main(base) == 0
    assert h2a.main(base) == 2 and "refusing to overwrite" in capsys.readouterr().err
